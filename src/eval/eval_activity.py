"""4 s / 2 s CED, Audiobox and raw-relative timing on the shared 16 kHz signal."""

import json
import os

import numpy as np

from .audio_metrics import (EVAL_16K_SR, EXTRA, ROOT, SEED, clip, encode, evaluation_inputs,
                            parser, read_audio, rms_dbfs, sync_metrics, write_rows)


LABELS = {'music': 'Music', 'instrument': 'Musical instrument', 'singing': 'Singing',
          'speech': 'Speech', 'laughter': 'Laughter'}
WINDOW, HOP = 4 * EVAL_16K_SR, 2 * EVAL_16K_SR


def load_predictors():
    import torch
    from audiobox_aesthetics.infer import initialize_predictor
    from safetensors.torch import load_file
    from transformers import AutoFeatureExtractor, PretrainedConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    assert torch.cuda.device_count() == 1, os.environ['CUDA_VISIBLE_DEVICES']
    print(f"GPU {os.environ['CUDA_VISIBLE_DEVICES']}:", torch.cuda.get_device_name(0), flush=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    base = EXTRA / 'models/mispeech/ced-base'
    config = PretrainedConfig.from_dict(json.loads((base / 'config.json').read_text()))
    assert config.pooling == 'mean' and config.outputdim == 527, base
    for label in LABELS.values():
        index = config.label2id[label]
        assert 0 <= index < config.outputdim and config.id2label[index] == label, (base, label)
    extractor = AutoFeatureExtractor.from_pretrained(base, trust_remote_code=True, local_files_only=True)
    assert extractor.sampling_rate == EVAL_16K_SR, extractor
    model_class = get_class_from_dynamic_module(config.auto_map['AutoModelForAudioClassification'],
                                               base, local_files_only=True)
    # All parameters come from the checkpoint. Avoid the native CPU erfinv_ crash
    # in CED's throwaway random initialization during parallel launches.
    with torch.device('meta'):
        ced = model_class(config)
    ced.load_state_dict(load_file(base / 'model.safetensors'), strict=True, assign=True)
    ced.eval().cuda()
    checkpoint = EXTRA / 'models/facebook/audiobox-aesthetics/checkpoint.pt'
    assert checkpoint.is_file(), checkpoint
    aesthetic = initialize_predictor(ckpt=str(checkpoint))
    assert next(aesthetic.model.parameters()).is_cuda and next(ced.parameters()).is_cuda

    @torch.inference_mode()
    def predict(audio):
        assert audio.ndim == 1 and audio.dtype == np.float32 and np.isfinite(audio).all(), audio.shape
        windows = np.lib.stride_tricks.sliding_window_view(audio, WINDOW)[::HOP].copy()
        features = extractor(windows, sampling_rate=EVAL_16K_SR, return_tensors='pt')
        scores = ced(features.input_values.cuda()).logits.float().cpu().numpy()
        assert scores.shape == (len(windows), config.outputdim), (audio.shape, scores.shape)
        assert np.all((scores >= 0) & (scores <= 1)), (scores.min(), scores.max())
        result = {}
        for key, label in LABELS.items():
            values = scores[:, config.label2id[label]]
            result[f'ced_{key}_mean'] = float(values.mean())
            result[f'ced_{key}_max'] = float(values.max())
        tensor = torch.from_numpy(audio).unsqueeze(0)
        quality, = aesthetic.forward([{'path': tensor, 'sample_rate': EVAL_16K_SR}])
        for axis in ('PQ', 'PC', 'CE', 'CU'):
            result['ab_' + axis.lower()] = float(quality[axis])
        return result

    return predict


def main():
    options = parser()
    options.add_argument('--smoke', action='store_true')
    args = options.parse_args()
    gpu = os.environ.setdefault('CUDA_VISIBLE_DEVICES', '4')
    os.environ['HF_HUB_OFFLINE'] = '1'
    predict = load_predictors()
    if args.smoke:
        import soundfile as sf
        from src.denoise.contract import CANONICAL_SR, resample_audio
        path = ROOT / 'data/audio' / f'{args.audio_id}_smoke30s.wav'
        audio, rate = sf.read(path, frames=4 * CANONICAL_SR, dtype='float32', always_2d=True)
        assert rate == CANONICAL_SR, (path, rate)
        print(f'GPU {gpu} smoke:', encode(predict(resample_audio(audio.mean(axis=1), rate, EVAL_16K_SR))))
        return
    segments, directory = evaluation_inputs(args)
    raw = read_audio(args.audio_id, 'raw', segments)
    audio = raw if args.model_id == 'raw' else read_audio(args.audio_id, args.model_id, segments)
    rows = []
    for segment in segments:
        before, after = clip(raw, segment), clip(audio, segment)
        level = rms_dbfs(after)
        try:
            rows.append(dict(segment_id=segment['segment_id'], rms_dbfs=level,
                             rms_drop_db_vs_raw=rms_dbfs(before) - level,
                             **sync_metrics(before, after), **predict(after)))
        except Exception as error:
            error.add_note(f"{directory}: {segment['segment_id']}, shape={after.shape}")
            raise
    write_rows(directory / 'activity.jsonl', segments, rows)


if __name__ == '__main__':
    main()
