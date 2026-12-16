"""N6: standalone 16 kHz USEF-Laura TF-GridNet front end and Lane B run contract."""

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
    CANONICAL_SR, EVAL_16K_SR, get_git_commit, resample_audio, save_denoised_outputs, write_run_meta,
)
from src.denoise.runners.clearervoice_runner import MAX_LAG_MS, ROOT, envelope_lag, overlap_add, sha256

WEIGHTS = ROOT / 'weights/r2_av'
REPOS = ROOT / 'third_party/r2_av'
MODEL = 'usef_tfgridnet'
SOURCE = 'ZBang/USEF-Laura-TSE'
SEED = 0
CHUNK_SEC = 8
OVERLAP_SEC = 2
ANCHOR_SEC = (5, 15)


def runner_parser(model, *, video=False):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=[model], default=model)
    parser.add_argument('--video' if video else '--input', dest='input', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--gpu', type=int, choices=(2, 3), required=True)
    return parser


def activate_gpu(gpu):
    if gpu not in (2, 3):
        raise ValueError(f'Lane B requires physical GPU 2 or 3, got {gpu}')
    if 'torch' in sys.modules and sys.modules['torch'].cuda.is_initialized():
        if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
            raise RuntimeError(f'GPU already initialized with a different mask, requested {gpu}')
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      XDG_CACHE_HOME=str(WEIGHTS / 'cache'), NUMBA_CACHE_DIR=str(WEIGHTS / 'cache/numba'),
                      MPLCONFIGDIR=str(WEIGHTS / 'cache/matplotlib'))
    import torch

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1, gpu
    assert 'ZW-M890P' in torch.cuda.get_device_name(0), torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(4)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    return torch


def read_wav(path, rate=CANONICAL_SR):
    audio, source_rate = sf.read(path, always_2d=True, dtype='float32')
    assert source_rate > 0 and audio.shape[1] in (1, 2) and len(audio), (path, source_rate, audio.shape)
    assert np.isfinite(audio).all(), f'Non-finite audio: {path} {audio.shape}'
    mono = resample_audio(audio.mean(axis=1), source_rate, rate)
    assert np.isfinite(mono).all() and np.max(np.abs(mono)) > 1e-5, f'Silent or invalid input: {path}'
    return mono


def run(args, source, native_sr, infer, read_source=read_wav):
    start = time.perf_counter()
    meta = dict(audio_id=args.output_dir.parent.name, model_id=args.model, model_source=source,
                fallback_used=None, native_sr=native_sr, device='cuda:0', gpu=args.gpu, seed=SEED,
                git_commit=get_git_commit(ROOT), input_path=str(args.input), command=sys.orig_argv)
    try:
        torch = activate_gpu(args.gpu)
        raw = read_source(args.input)
        duration = len(raw) / CANONICAL_SR
        meta.update(ppu=torch.cuda.get_device_name(0), input_sha256=sha256(args.input), input_duration_sec=duration)
        audio = resample_audio(raw, CANONICAL_SR, native_sr)
        with torch.inference_mode():
            result = infer(args, audio, meta)
        torch.cuda.synchronize()
        torch.backends.cuda.cufft_plan_cache.clear()
        assert result.shape == audio.shape and result.dtype == np.float32, (args.input, audio.shape, result.shape)
        assert np.isfinite(result).all(), f'{args.input}: non-finite {args.model} output {result.shape}'
        meta.update(save_denoised_outputs(result, native_sr, args.output_dir, duration, allow_near_zero=True))
        full = Path(meta['full_wav'])
        saved, rate = sf.read(full, dtype='float32')
        assert rate == CANONICAL_SR and saved.shape == raw.shape, (full, rate, saved.shape)
        lag, correlation = envelope_lag(raw, saved)
        meta.update(sync_lag_ms=lag, sync_corr_peak=correlation, output_sha256=sha256(full),
                    peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 4))
        assert correlation < 0.50 or abs(lag) <= MAX_LAG_MS, (full, lag, correlation)
        elapsed = time.perf_counter() - start
        meta.update(status='ok', elapsed_sec=round(elapsed, 4), rtf=round(elapsed / duration, 6))
    except Exception as error:
        meta.update(status='failed', error=str(error), traceback=traceback.format_exc(),
                    elapsed_sec=round(time.perf_counter() - start, 4))
        write_run_meta(args.output_dir, meta)
        raise
    write_run_meta(args.output_dir, meta)
    print(json.dumps(meta, ensure_ascii=False, allow_nan=False))


def extract(args, audio, meta):
    import torch
    import yaml

    repo = REPOS / 'USEF-Laura-TSE'
    sys.path.insert(0, str(repo))
    from usef_laura_tse.front_end.build import build_front_end

    anchor = read_wav(args.anchor, EVAL_16K_SR)
    seconds = len(anchor) / EVAL_16K_SR
    if not ANCHOR_SEC[0] <= seconds <= ANCHOR_SEC[1]:
        raise ValueError(f'{args.anchor}: expected 5–10 s enrollment, got {seconds} s')
    config = yaml.safe_load((repo / 'configs/front_end.yaml').read_text())
    assert config['sample_rate'] == EVAL_16K_SR, config
    checkpoint = WEIGHTS / 'usef_front_end.pth'
    meta.update(anchor_path=str(args.anchor), anchor_sha256=sha256(args.anchor), anchor_duration_sec=seconds,
                checkpoint_sha256=sha256(checkpoint), checkpoint_path=str(checkpoint),
                chunk_sec=CHUNK_SEC, overlap_sec=OVERLAP_SEC, crossfade='linear', recurrent_backend='torch_native')

    def optimizer_dict(factory):
        """The unused Adam state is a defaultdict(dict); safe loading permits SETITEMS only on plain dicts."""
        assert factory is dict, (checkpoint, factory)
        return {}

    allowed = [torch.optim.lr_scheduler.ReduceLROnPlateau, torch.optim.Adam, dict,
               (optimizer_dict, 'collections.defaultdict')]
    with torch.serialization.safe_globals(allowed):
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)['model_state_dict']
    model = build_front_end(config)
    model.load_state_dict(state)
    model.eval().cuda()
    reference = torch.from_numpy(anchor[None]).cuda()

    def enhance(chunk):
        mixture = torch.from_numpy(chunk[None]).cuda()
        with torch.backends.cudnn.flags(enabled=False):
            output = model(mixture, reference)
        assert output.shape == mixture.shape, (args.input, output.shape, mixture.shape)
        return output[0].cpu().numpy()

    return overlap_add(audio, CHUNK_SEC * EVAL_16K_SR, OVERLAP_SEC * EVAL_16K_SR, enhance)


if __name__ == '__main__':
    parser = runner_parser(MODEL)
    parser.add_argument('--anchor', type=Path, required=True)
    run(parser.parse_args(), SOURCE, EVAL_16K_SR, extract)
