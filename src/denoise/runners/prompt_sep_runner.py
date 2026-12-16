"""N5: CLAPSep text-conditioned separation with positive and negative queries."""

import json
import sys
from types import SimpleNamespace

import numpy as np

from src.denoise.contract import CANONICAL_SR, resample_audio
from src.denoise.runners.audio_tse_runner import REPOS, WEIGHTS, run, runner_parser
from src.denoise.runners.clearervoice_runner import overlap_add, sha256

MODEL = 'clapsep'
SOURCE = 'niobures/CLAPSep'
NATIVE_SR = 32000
CHUNK_SEC = 10
OVERLAP_SEC = 2
HOP = 320
POSITIVE = 'human speech, talking'
NEGATIVE = 'singing, song, pop music, background vocals'


def branch(state, prefix):
    return {key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)}


def text_query(base, prompts, context):
    import torch
    from torch import nn
    from transformers import RobertaConfig, RobertaModel, RobertaTokenizer

    if not any(prompt.strip() for prompt in prompts):
        raise ValueError('At least one CLAPSep query must be nonempty')
    directory = WEIGHTS / 'roberta'
    config = RobertaConfig.from_pretrained(directory, local_files_only=True)
    tokenizer = RobertaTokenizer.from_pretrained(directory, local_files_only=True)
    text = RobertaModel(config)
    state = branch(base, 'module.text_branch.')
    assert torch.equal(state.pop('embeddings.position_ids'), text.embeddings.position_ids)
    text.load_state_dict(state)
    projection = nn.Sequential(nn.Linear(config.hidden_size, 512), nn.ReLU(), nn.Linear(512, 512))
    projection.load_state_dict(branch(base, 'module.text_projection.'))
    tokens = tokenizer(prompts, padding='max_length', max_length=context, return_tensors='pt')
    assert tokens.input_ids.shape == (2, context), f'Expected two queries of at most {context} tokens: {prompts}'
    pooled = text.eval().cuda()(**tokens.to('cuda:0')).pooler_output
    embeddings = nn.functional.normalize(projection.eval().cuda()(pooled), dim=-1)
    for index, prompt in enumerate(prompts):
        if not prompt.strip():
            embeddings[index].zero_()
    query = nn.functional.normalize(embeddings.reshape(1, -1), dim=-1)
    assert query.shape == (1, 1024) and torch.isfinite(query).all(), (prompts, query.shape)
    return query


def merge_attention(base, tuned, rank):
    """Merge CLAPSep's rank-r attention updates (loralib default alpha=1) for inference."""
    weights = branch(base, 'module.audio_branch.')
    adapter = branch(tuned, 'audio_branch.')
    for key in list(weights):
        if key.endswith(('.attn.qkv.weight', '.attn.proj.weight')):
            prefix = key.removesuffix('weight')
            down, up = adapter.pop(prefix + 'lora_A'), adapter.pop(prefix + 'lora_B')
            assert down.shape[0] == up.shape[1] == rank, (key, down.shape, up.shape, rank)
            weights[key] = weights[key] + (up @ down) / rank
            weights[prefix + 'bias'] = adapter.pop(prefix + 'bias')
    assert not adapter, f'Unconsumed CLAPSep adapters: {list(adapter)}'
    return weights


def separate(args, audio, meta):
    import torch
    from torch.nn import functional

    repo = REPOS / 'CLAPSep'
    htsat = REPOS / 'htsat'
    sys.path[:0] = [str(htsat), str(repo / 'model')]
    from laion_clap.clap_module.htsat import create_htsat_model
    from CLAPSep_decoder import HTSAT_Decoder

    params = json.loads((repo / 'experiments/CLAPSep_base/config.json').read_text())
    clap = json.loads((htsat / 'laion_clap/clap_module/HTSAT-base.json').read_text())
    config = SimpleNamespace(**clap['audio_cfg'])
    assert config.sample_rate == CANONICAL_SR and config.clip_samples == CHUNK_SEC * CANONICAL_SR, config
    assert params['val_data']['sr'] == NATIVE_SR and params['lora'] and not params['model']['phase'], params
    checkpoint, backbone = WEIGHTS / 'clapsep.ckpt', WEIGHTS / 'clap.pt'
    meta.update(checkpoint_path=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                backbone_source='Flysheep128/laion_clap', backbone_sha256=sha256(backbone),
                pos_prompt=args.pos_prompt, neg_prompt=args.neg_prompt, chunk_sec=CHUNK_SEC,
                overlap_sec=OVERLAP_SEC, crossfade='linear', nfft=params['nfft'], hop=HOP, lora_rank=params['lora_rank'])
    with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype, np.dtypes.Float64DType,
                                            np.dtypes.Float32DType]):
        base = torch.load(backbone, map_location='cpu', weights_only=True, mmap=True)['state_dict']
    tuned = torch.load(checkpoint, map_location='cpu', weights_only=True)
    query = text_query(base, [args.pos_prompt, args.neg_prompt], clap['text_cfg']['context_length'])
    encoder = create_htsat_model(config)
    encoder.load_state_dict(merge_attention(base, tuned, params['lora_rank']))
    decoder = HTSAT_Decoder(**params['model'])
    decoder.load_state_dict(branch(tuned, 'decoder_model.'))
    encoder.eval().cuda()
    decoder.eval().cuda()
    window = torch.hann_window(params['nfft'], device='cuda:0')

    def enhance(chunk):
        signal = torch.from_numpy(chunk[None]).cuda()
        spectrum = torch.stft(signal, params['nfft'], HOP, window=window, return_complex=True)
        magnitude = spectrum.abs().transpose(1, 2).unsqueeze(1)
        waveform = torch.from_numpy(resample_audio(chunk, NATIVE_SR, CANONICAL_SR)[None]).cuda()
        spec = encoder.spectrogram_extractor(waveform)
        assert spec.shape[2] == magnitude.shape[2] <= config.audio_length, (spec.shape, magnitude.shape)
        mel = encoder.logmel_extractor(functional.pad(spec, (0, 0, 0, config.audio_length - spec.shape[2])))
        image = encoder.reshape_wav2img(encoder.bn0(mel.transpose(1, 3)).transpose(1, 3))
        features = [magnitude, encoder.patch_embed(image)]
        for layer in encoder.layers:
            features.append(layer(features[-1])[0])
        mask = decoder(features[-1], features[:-1], query)
        assert mask.shape == magnitude.shape and torch.all((mask >= 0) & (mask <= 1)), (mask.shape, magnitude.shape)
        separated = spectrum * mask[:, 0].transpose(1, 2)
        return torch.istft(separated, params['nfft'], HOP, window=window, length=len(chunk))[0].cpu().numpy()

    return overlap_add(audio, CHUNK_SEC * NATIVE_SR, OVERLAP_SEC * NATIVE_SR, enhance)


if __name__ == '__main__':
    parser = runner_parser(MODEL)
    parser.add_argument('--pos-prompt', default=POSITIVE)
    parser.add_argument('--neg-prompt', default=NEGATIVE)
    run(parser.parse_args(), SOURCE, NATIVE_SR, separate)
