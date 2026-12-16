"""MossFormer2 and the shared sample clock for the Lane 2 mono runners."""

import argparse
import hashlib
import json
import os
import random
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

from src.denoise.contract import (
    CANONICAL_SR, get_git_commit, resample_audio, save_denoised_outputs, write_run_meta,
)

ROOT = Path(__file__).resolve().parents[3]
WEIGHTS = ROOT / 'weights/lane2'
CHUNK_SEC = 16
OVERLAP_SEC = 2
SEED = 0
MAX_LAG_MS = 15
MODEL = 'mossformer2_se_48k'
SOURCE = 'alibabasglab/MossFormer2_SE_48K'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_mono(path):
    audio, rate = sf.read(path, dtype='float32', always_2d=True)
    assert rate == CANONICAL_SR and audio.shape[1] in (1, 2), (path, rate, audio.shape)
    assert len(audio) and np.isfinite(audio).all(), (path, audio.shape)
    return audio.mean(axis=1, dtype=np.float32)


def overlap_add(audio, window, overlap, enhance):
    """Use absolute sample offsets; right-pad only the final inference window."""
    assert audio.ndim == 1 and audio.dtype == np.float32 and audio.size, (audio.shape, audio.dtype)
    assert 0 < 2 * overlap <= window, (window, overlap)
    fade = np.linspace(0, 1, overlap, dtype=np.float32)
    result = np.empty_like(audio)
    for start in range(0, len(audio), window - overlap):
        end = min(start + window, len(audio))
        chunk = audio[start:end]
        if len(chunk) < window:
            chunk = np.pad(chunk, (0, window - len(chunk)))
        try:
            output = enhance(chunk)
            assert output.shape == (window,) and output.dtype == np.float32, (output.shape, output.dtype)
            assert np.isfinite(output).all(), 'non-finite output'
        except Exception as error:
            raise RuntimeError(f'Inference failed at samples [{start}, {end}) of {len(audio)}: {error}') from error
        if start:
            result[start:start + overlap] *= 1 - fade
            result[start:start + overlap] += output[:overlap] * fade
        offset = overlap if start else 0
        result[start + offset:end] = output[offset:end - start]
        if end == len(audio):
            break
    return result


def envelope_lag(reference, candidate, rate=CANONICAL_SR):
    """Peak cross-correlation of 1 ms RMS envelopes within ±200 ms."""
    from scipy.signal import correlate

    assert reference.shape == candidate.shape and reference.ndim == 1, (reference.shape, candidate.shape)
    assert rate % 1000 == 0, rate
    step = rate // 1000
    frames = len(reference) // step
    assert frames > 1, reference.shape

    def centered(wave):
        blocks = wave[:frames * step].reshape(frames, step)
        rms = np.sqrt(np.mean(np.square(blocks), axis=1, dtype=np.float64))
        return rms - rms.mean()

    raw, output = centered(reference), centered(candidate)
    norm = np.linalg.norm(raw) * np.linalg.norm(output)
    assert norm > 0, f'Flat envelope, cannot measure lag: {reference.shape}'
    radius = min(200, frames - 1)
    scores = correlate(output, raw, method='fft')[frames - 1 - radius:frames + radius] / norm
    return int(np.argmax(scores)) - radius, float(scores.max())


def run(model, source, native_sr, load, fallback=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=[model], required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--gpu', type=int, choices=(2, 3), required=True)
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['XDG_CACHE_HOME'] = str(WEIGHTS / 'cache')
    os.environ['MPLCONFIGDIR'] = str(WEIGHTS / 'cache/matplotlib')
    os.environ['NUMBA_CACHE_DIR'] = str(WEIGHTS / 'cache/numba')
    start = time.perf_counter()
    meta = dict(audio_id=args.output_dir.parent.name, model_id=model, model_source=source,
                fallback_used=fallback, native_sr=native_sr, device='cuda:0', gpu=args.gpu,
                git_commit=get_git_commit(ROOT), input_path=str(args.input), seed=SEED,
                chunk_sec=CHUNK_SEC, overlap_sec=OVERLAP_SEC, crossfade='linear')
    try:
        import torch

        assert torch.cuda.is_available() and torch.cuda.device_count() == 1, args.gpu
        meta['ppu'] = torch.cuda.get_device_name(0)
        assert 'ZW-M890P' in meta['ppu'], meta['ppu']
        torch.cuda.reset_peak_memory_stats()
        torch.set_num_threads(4)
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        raw = read_mono(args.input)
        duration = len(raw) / CANONICAL_SR
        meta.update(input_duration_sec=duration, input_sha256=sha256(args.input))
        audio = resample_audio(raw, CANONICAL_SR, native_sr)
        assert len(audio) == (len(raw) * native_sr + CANONICAL_SR - 1) // CANONICAL_SR
        enhance = load(meta)
        with torch.inference_mode():
            cleaned = overlap_add(audio, CHUNK_SEC * native_sr, OVERLAP_SEC * native_sr, enhance)
        torch.cuda.synchronize()
        meta['peak_vram_gb'] = round(torch.cuda.max_memory_allocated() / 2**30, 4)
        meta.update(save_denoised_outputs(cleaned, native_sr, args.output_dir, duration))
        full = Path(meta['full_wav'])
        saved, rate = sf.read(full, dtype='float32')
        assert rate == CANONICAL_SR and saved.shape == raw.shape and np.any(saved), (full, rate, saved.shape)
        lag, corr = envelope_lag(raw, saved)
        meta.update(sync_lag_ms=lag, sync_corr_peak=corr, output_sha256=sha256(full))
        assert abs(lag) <= MAX_LAG_MS, (full, lag, corr)
        elapsed = time.perf_counter() - start
        meta.update(status='ok', elapsed_sec=round(elapsed, 4), rtf=round(elapsed / duration, 6))
    except Exception as error:
        meta.update(status='failed', error=str(error), traceback=traceback.format_exc(),
                    elapsed_sec=round(time.perf_counter() - start, 4))
        write_run_meta(args.output_dir, meta)
        raise
    write_run_meta(args.output_dir, meta)
    print(json.dumps(meta, ensure_ascii=False, allow_nan=False), flush=True)


def load_mossformer(meta):
    import torch
    import yaml
    from importlib.resources import files
    from clearvoice.models.mossformer2_se.mossformer2_se_wrapper import MossFormer2_SE_48K
    from clearvoice.utils.decode import decode_one_audio_mossformer2_se_48k

    config = files('clearvoice').joinpath('config/inference/MossFormer2_SE_48K.yaml')
    params = argparse.Namespace(**yaml.safe_load(config.read_text()))
    assert params.sampling_rate == CANONICAL_SR and CHUNK_SEC <= params.one_time_decode_length
    path = WEIGHTS / 'mossformer2.pt'
    meta['checkpoint_sha256'] = sha256(path)
    network = MossFormer2_SE_48K(params).model
    network.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    network.eval().cuda()

    def enhance(chunk):
        return decode_one_audio_mossformer2_se_48k(network, 'cuda:0', chunk[None], params)

    return enhance


if __name__ == '__main__':
    run(MODEL, SOURCE, CANONICAL_SR, load_mossformer)
