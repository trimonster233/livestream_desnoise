"""URGENT 2026 Track 1 and the shared, sample-locked Lane A execution path."""

import argparse
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

from src.denoise.contract import (
    CANONICAL_SR, get_git_commit, resample_audio, save_denoised_outputs, write_run_meta,
)
from .clearervoice_runner import envelope_lag, overlap_add, sha256

ROOT = Path(__file__).resolve().parents[3]
WEIGHTS = ROOT / 'weights/r2_audio'
CODE = ROOT / 'third_party/r2_audio'
WINDOW_SEC = 8
OVERLAP_SEC = 2
MAX_LAG_MS = 15
SEED = 0
FLOW_STEPS = 15
URGENT_REPO = 'lichenda/icassp_2026_urgent_baseline'
BSRNN = 'urgent26_bsrnn_48k'
FLOW = 'urgent26_bsrnn_flow_48k'
MODELS = {
    BSRNN: (URGENT_REPO, {'bsrnn.ckpt': '5d6b24eb0ba387428f3490a36238d17902cdc96da534fd2707a8e44f0d2431c8'}),
    FLOW: (URGENT_REPO, {'flow_bsrnn.ckpt': 'f9201821243797fd5f9b852779040057b6f204267935712f96ccf0353cd9d438'}),
}


def read_input(path, expected_sr):
    audio, rate = sf.read(path, dtype='float32', always_2d=True)
    assert rate == expected_sr and audio.shape[1] in (1, 2), (path, rate, audio.shape)
    assert len(audio) and np.isfinite(audio).all(), (path, audio.shape)
    mono = audio.mean(axis=1, dtype=np.float32)
    assert mono.any(), f'{path}: silent mono mix, shape={audio.shape}'
    reference = resample_audio(mono, rate, CANONICAL_SR)
    assert len(reference) * rate == len(mono) * CANONICAL_SR, (path, mono.shape, reference.shape)
    return reference


def verify_assets(assets):
    total = 0
    for name, expected in assets.items():
        path = WEIGHTS / name
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f'{path}: SHA256 {actual}, expected {expected}')
        total += path.stat().st_size
    return total


def run(models, load, input_sr=CANONICAL_SR):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=models, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--gpu', type=int, choices=tuple(range(8)), required=True)
    args = parser.parse_args()
    if any(args.input.resolve() == (args.output_dir / name).resolve()
           for name in ('full.wav', 'full_16k_mono.wav')):
        parser.error('output directory would overwrite the input waveform')
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE='1',
                      XDG_CACHE_HOME=str(WEIGHTS / 'cache'), MPLCONFIGDIR=str(WEIGHTS / 'cache/mpl'),
                      NUMBA_CACHE_DIR=str(WEIGHTS / 'cache/numba'))
    source, assets = models[args.model]
    started = time.perf_counter()
    meta = dict(audio_id=args.output_dir.parent.name, model_id=args.model, model_source=source,
                source_hub='HuggingFace' if source == URGENT_REPO else 'ModelScope',
                fallback_used=None, native_sr=CANONICAL_SR, input_sr=input_sr,
                input_path=str(args.input), gpu=args.gpu, device='cuda:0', seed=SEED,
                chunk_sec=WINDOW_SEC, overlap_sec=OVERLAP_SEC, crossfade='linear',
                git_commit=get_git_commit(ROOT), command=sys.orig_argv, checkpoint_sha256=assets)
    try:
        import torch

        assert torch.cuda.device_count() == 1, (args.gpu, torch.cuda.device_count())
        meta.update(ppu=torch.cuda.get_device_name(0), torch_version=torch.__version__)
        assert 'ZW-M890P' in meta['ppu'], meta['ppu']
        torch.cuda.reset_peak_memory_stats()
        torch.set_num_threads(4)
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        reference = read_input(args.input, input_sr)
        duration = len(reference) / CANONICAL_SR
        meta.update(input_duration_sec=duration, input_sha256=sha256(args.input),
                    input_peak_abs=float(np.abs(reference).max()),
                    checkpoint_bytes=verify_assets(assets))
        enhance = load(meta)

        def predict(chunk):
            if not chunk.any():
                return chunk.copy()
            return enhance(chunk)

        with torch.inference_mode():
            output = overlap_add(reference, WINDOW_SEC * CANONICAL_SR, OVERLAP_SEC * CANONICAL_SR, predict)
        torch.cuda.synchronize()
        meta['peak_vram_gb'] = round(torch.cuda.max_memory_allocated() / 2**30, 5)
        assert meta['peak_vram_gb'] > 0 and output.shape == reference.shape, (meta, output.shape)
        meta.update(save_denoised_outputs(output, CANONICAL_SR, args.output_dir, duration, allow_near_zero=True))
        full = Path(meta['full_wav'])
        saved, rate = sf.read(full, dtype='float32')
        assert rate == CANONICAL_SR and saved.shape == reference.shape, (full, rate, saved.shape)
        assert meta['duration_diff_ms'] == 0.0 and np.isfinite(saved).all(), full
        lag, score = envelope_lag(reference, saved)
        meta.update(sync_lag_ms=lag, sync_corr_peak=score, output_sha256=sha256(full))
        assert score < 0.50 or abs(lag) <= MAX_LAG_MS, (full, lag, score)
        elapsed = time.perf_counter() - started
        meta.update(status='ok', elapsed_sec=round(elapsed, 6), rtf=round(elapsed / duration, 6))
    except Exception as error:
        meta.update(status='failed', error=str(error), traceback=traceback.format_exc(),
                    elapsed_sec=round(time.perf_counter() - started, 6))
        write_run_meta(args.output_dir, meta)
        raise
    write_run_meta(args.output_dir, meta)
    print(json.dumps(meta, allow_nan=False), flush=True)


def load_urgent(meta):
    import torch

    repo = CODE / 'urgent2026_challenge_track1'
    sys.path.insert(0, str(repo))
    from baseline_code.config import Config
    from src.denoise.contract import is_zw_ppu

    if is_zw_ppu():
        torch.backends.cudnn.enabled = False
    model_id = meta['model_id']
    path = WEIGHTS / next(iter(MODELS[model_id][1]))
    with torch.serialization.safe_globals([Config]):
        checkpoint = torch.load(path, weights_only=True, map_location='cpu')
    config = checkpoint['hyper_parameters']['cfg']
    meta.update(code_revision=get_git_commit(repo),
                lstm_backend='native PyTorch' if is_zw_ppu() else 'cuDNN',
                gain_policy='no peak normalization')
    if model_id == FLOW:
        from baseline_code.flow_model import FlowSEModel

        network = FlowSEModel(config)
        network.load_state_dict(checkpoint['state_dict'], strict=True)
        assert checkpoint['ema']['shadow_params'], path
        network.on_load_checkpoint(checkpoint)
        meta.update(ema=True, solver='euler', flow_steps=FLOW_STEPS)
    else:
        from baseline_code.models import BSRNN_SE

        assert config.se_model == 'bsrnn', (path, config.se_model)
        network = BSRNN_SE(**config.model_configs)
        state = {key.removeprefix('se_model.'): value for key, value in checkpoint['state_dict'].items()
                 if key.startswith('se_model.')}
        network.load_state_dict(state, strict=True)
    network.eval().to('cuda:0')

    def enhance(chunk):
        wave = torch.from_numpy(chunk[None]).cuda()
        lengths = torch.tensor([len(chunk)], device=wave.device)
        if model_id == FLOW:
            estimate = network.enhance(wave, CANONICAL_SR, lengths, N=FLOW_STEPS)
        else:
            estimate, _ = network(wave, lengths, CANONICAL_SR)
        assert estimate.shape == wave.shape and estimate.dtype == wave.dtype, (path, estimate.shape, estimate.dtype)
        return estimate[0].cpu().numpy()

    return enhance


if __name__ == '__main__':
    run(MODELS, load_urgent)
