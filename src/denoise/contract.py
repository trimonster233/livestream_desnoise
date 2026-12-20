"""Shared contract helpers for denoising runners and evaluators.

All denoising runners MUST use `save_denoised_outputs` and `write_run_meta`
so every model produces bit-compatible 48 kHz + 16 kHz mono WAVs and
uniform `run_meta.json` records with strict runtime assertions.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

CANONICAL_SR = 48000
EVAL_16K_SR = 16000
MAX_DURATION_DIFF_MS = 50.0


def is_zw_ppu(device: int = 0) -> bool:
    """Return True only when running on ZW-M890P (which requires cuDNN LSTM workarounds)."""
    import torch

    return torch.cuda.is_available() and "ZW-M890P" in torch.cuda.get_device_name(device)


def get_git_commit(cwd: Path | str | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """High-quality resampling on shape [samples] or [samples, channels]."""
    if orig_sr == target_sr:
        return audio.astype(np.float32, copy=False)
    import scipy.signal as sps

    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    if audio.ndim == 1:
        return sps.resample_poly(audio, up, down).astype(np.float32)
    return sps.resample_poly(audio, up, down, axis=0).astype(np.float32)


def validate_waveform(
    wav: np.ndarray,
    sr: int,
    expected_duration_sec: float,
    allow_near_zero: bool = False,
) -> float:
    """Assert finite values, valid range, non-zero energy, and length alignment."""
    assert wav.ndim in (1, 2), f"Expected 1D or 2D waveform, got shape {wav.shape}"
    assert wav.shape[0] > 0, "Output waveform is empty"
    assert np.isfinite(wav).all(), "Output waveform contains NaN or Inf"
    peak = float(np.max(np.abs(wav)))
    if not allow_near_zero:
        assert peak > 1e-5, f"Output waveform is near-silent (peak={peak})"
    out_dur = wav.shape[0] / float(sr)
    diff_ms = abs(out_dur - expected_duration_sec) * 1000.0
    assert diff_ms <= MAX_DURATION_DIFF_MS, (
        f"Duration mismatch: out={out_dur:.4f}s vs expected={expected_duration_sec:.4f}s "
        f"(diff={diff_ms:.1f}ms > {MAX_DURATION_DIFF_MS}ms)"
    )
    return diff_ms


def save_denoised_outputs(
    wav: np.ndarray,
    sr: int,
    output_dir: Path | str,
    expected_duration_sec: float,
    allow_near_zero: bool = False,
) -> dict[str, Any]:
    """Normalize shape/sr, assert integrity, and save full.wav (48k) + full_16k_mono.wav."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim == 2 and wav.shape[0] in (1, 2) and wav.shape[1] > wav.shape[0] * 10:
        # Convert channels-first [C, T] -> [T, C]
        wav = wav.T

    # Resample to canonical 48kHz
    wav_48k = resample_audio(wav, sr, CANONICAL_SR)
    # Trim/pad by at most a few samples if resampling rounded by <= 5ms; validate strict bound
    target_samples = int(round(expected_duration_sec * CANONICAL_SR))
    if abs(wav_48k.shape[0] - target_samples) <= int(0.05 * CANONICAL_SR):
        if wav_48k.shape[0] > target_samples:
            wav_48k = wav_48k[:target_samples]
        elif wav_48k.shape[0] < target_samples:
            pad_len = target_samples - wav_48k.shape[0]
            pad_shape = (pad_len,) if wav_48k.ndim == 1 else (pad_len, wav_48k.shape[1])
            wav_48k = np.concatenate([wav_48k, np.zeros(pad_shape, dtype=np.float32)], axis=0)

    wav_48k = np.clip(wav_48k, -1.0, 1.0)
    diff_ms = validate_waveform(
        wav_48k, CANONICAL_SR, expected_duration_sec, allow_near_zero=allow_near_zero
    )

    full_path = out_dir / "full.wav"
    sf.write(str(full_path), wav_48k, CANONICAL_SR, subtype="PCM_16")

    mono_48k = wav_48k.mean(axis=1) if wav_48k.ndim == 2 else wav_48k
    wav_16k = np.clip(resample_audio(mono_48k, CANONICAL_SR, EVAL_16K_SR), -1.0, 1.0)
    full_16k_path = out_dir / "full_16k_mono.wav"
    sf.write(str(full_16k_path), wav_16k, EVAL_16K_SR, subtype="PCM_16")

    channels = 1 if wav_48k.ndim == 1 else int(wav_48k.shape[1])
    return {
        "full_wav": str(full_path),
        "full_16k_mono_wav": str(full_16k_path),
        "output_sr": CANONICAL_SR,
        "output_channels": channels,
        "output_duration_sec": round(wav_48k.shape[0] / float(CANONICAL_SR), 6),
        "duration_diff_ms": round(diff_ms, 3),
        "peak_abs": round(float(np.max(np.abs(wav_48k))), 6),
        "rms_dbfs": round(float(20.0 * math.log10(max(float(np.sqrt(np.mean(mono_48k**2))), 1e-12))), 3),
    }


def write_run_meta(output_dir: Path | str, meta: dict[str, Any]) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "run_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta_path
