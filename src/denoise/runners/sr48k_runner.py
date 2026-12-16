"""Restore a 16 kHz denoiser output to 48 kHz, without running a second denoiser."""

import argparse
import json
import sys
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

import numpy as np

from src.denoise.contract import CANONICAL_SR, EVAL_16K_SR, get_git_commit
from .urgent26_runner import CODE, WEIGHTS, WINDOW_SEC, run

MOSS = 'mossformer2_sr_48k'
LAVA = 'lavasr_48k'
MOSS_TRAINING_PEAK = 0.95
LAVA_TRANSITION_BINS = 1024
MODELS = {
    MOSS: ('alibabasglab/MossFormer2_SR_48K', {
        'last_best_checkpoint_m.pt': '6cbadb2b6b839e444bb65223c69eea162c8ad08f36e9d0a64144672c4095ab36',
        'last_best_checkpoint_g.pt': '0bdd13c21466f5963d9d1f86a9d84fc6196868318fe22c6b0a750f041805adda',
    }),
    LAVA: ('hf/YatharthS-LavaSR', {
        'enhancer_v2/config.yaml': '0d970f5cdc1913730c417b49e476bb09bb8b874583d113f71a7f10c8bb3a4b7d',
        'enhancer_v2/pytorch_model.bin': 'd100db961b2c125d77a52a12215c689e44cd9926a72f117513395b7e25e6de12',
    }),
}
CASCADES = {'zipenhancer_mossformer_sr48k': MOSS, 'zipenhancer_lavasr48k': LAVA}


def load_moss(meta):
    import torch
    import yaml
    from clearvoice.models.mossformer2_sr.mossformer2_sr_wrapper import MossFormer2_SR_48K
    from clearvoice.utils.decode import decode_one_audio_mossformer2_sr_48k

    config = files('clearvoice').joinpath('config/inference')
    params = yaml.safe_load(config.joinpath('MossFormer2_SR_48K.yaml').read_text())
    params.update(json.loads(config.joinpath('MossFormer2_SR_48K.json').read_text()))
    args = argparse.Namespace(**params)
    assert args.sampling_rate == CANONICAL_SR and WINDOW_SEC <= args.one_time_decode_length, args
    assert WINDOW_SEC * CANONICAL_SR % args.hop_size == 0, args.hop_size
    network = MossFormer2_SR_48K(args)
    for module, name, key in ((network.model_m, 'last_best_checkpoint_m.pt', 'mossformer'),
                              (network.model_g, 'last_best_checkpoint_g.pt', 'generator')):
        state = torch.load(WEIGHTS / name, map_location='cpu', weights_only=True)
        module.load_state_dict(state[key], strict=True)
    network.eval().cuda()
    network.model_g.remove_weight_norm()
    peak_abs = float(meta['input_peak_abs'])
    if peak_abs < 1e-4:
        meta.update(clearvoice_version=version('clearvoice'), bandwidth_merge='bypass_silent',
                    normalization='silent_clip_bypass', target_peak=MOSS_TRAINING_PEAK,
                    input_scale=1.0, sr_bypass_silent=True)
        return lambda chunk: chunk.astype(np.float32, copy=True)
    scale = MOSS_TRAINING_PEAK / peak_abs
    meta.update(clearvoice_version=version('clearvoice'), bandwidth_merge='clearvoice.bandwidth_sub',
                normalization='ClearVoice MelDataset peak, one reversible gain per recording',
                target_peak=MOSS_TRAINING_PEAK, input_scale=scale)

    def enhance(chunk):
        output = decode_one_audio_mossformer2_sr_48k(
            (network.model_m, network.model_g), 'cuda:0', chunk[None] * scale, args)
        return (output / scale).astype(np.float32, copy=False)

    return enhance


def load_lava(meta):
    import torch

    repo = CODE / 'LavaSR'
    vocos = CODE / 'vocos'
    sys.path[:0] = [str(repo), str(vocos)]
    from LavaSR.enhancer.enhancer import LavaBWE
    from LavaSR.enhancer.linkwitz_merge import FastLRMerge

    network = LavaBWE(WEIGHTS / 'enhancer_v2', device='cuda')
    merge = FastLRMerge(device='cpu', cutoff=EVAL_16K_SR // 2, transition_bins=LAVA_TRANSITION_BINS)
    network.lr_refiner = lambda generated, dry: merge(generated.cpu(), dry.cpu())
    meta.update(code_revision=get_git_commit(repo), vocos_revision=get_git_commit(vocos),
                bandwidth_cutoff_hz=merge.cutoff, transition_bins=merge.transition_bins,
                bandwidth_merge='FastLRMerge on CPU (long-window PPU FFT stall)',
                variant='enhancer_v2', denoise=False)

    def enhance(chunk):
        wave = torch.from_numpy(chunk[None]).cuda()
        output = network.infer(wave)
        assert output.shape == wave.shape and output.dtype == wave.dtype, (output.shape, output.dtype)
        return output[0].cpu().numpy()

    return enhance


def load_sr(meta):
    model = meta['model_id']
    if model in CASCADES:
        path = Path(meta['input_path'])
        upstream = json.loads(path.with_name('run_meta.json').read_text())
        assert upstream['model_id'] == 'zipenhancer_16k' and upstream['status'] == 'ok', (path, upstream)
        assert Path(upstream['full_16k_mono_wav']).resolve() == path.resolve(), path
        assert upstream['output_duration_sec'] == round(meta['input_duration_sec'], 6), path
        meta.update(upstream_model=upstream['model_id'], upstream_input_sha256=upstream['input_sha256'],
                    rtf_scope='SR only, precomputed ZipEnhancer input')
        model = CASCADES[model]
    meta['sr_model'] = model
    return {MOSS: load_moss, LAVA: load_lava}[model](meta)


if __name__ == '__main__':
    run(MODELS | {name: MODELS[base] for name, base in CASCADES.items()}, load_sr, EVAL_16K_SR)
