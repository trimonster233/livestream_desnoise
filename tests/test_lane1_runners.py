"""Lane 1 acceptance checks on both real runs plus isolated alignment tests."""

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.signal import correlate
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.denoise.contract import CANONICAL_SR, EVAL_16K_SR, MAX_DURATION_DIFF_MS, resample_audio
from src.denoise.runners import roformer_runner
from src.denoise.runners.roformer_runner import NATIVE_SR, overlap_add

MODELS = ("mel_roformer_big_beta6", "bs_roformer_sw", "bs_mamba2", "uvr_mdx_inst_hq3")
INPUTS = {"live_smoke30s": "live_smoke30s.wav", "live": "live_48k_stereo.wav"}
FIELDS = set(
    "audio_id model_id model_source status fallback_used native_sr output_sr output_channels "
    "input_duration_sec output_duration_sec duration_diff_ms elapsed_sec rtf peak_vram_gb "
    "device git_commit rms_dbfs peak_abs".split()
)


def check_pcm(path, frames, rate, channels):
    info = sf.info(path)
    assert (info.format, info.subtype, info.samplerate, info.channels) == ("WAV", "PCM_16", rate, channels), info
    assert info.frames == frames, (path, info.frames, frames)
    peak, energy, seen = 0.0, 0.0, 0
    for block in sf.blocks(path, blocksize=rate * 10, dtype="float32", always_2d=True):
        assert block.shape[1] == channels and block.dtype == np.float32, (path, block.shape, block.dtype)
        assert np.isfinite(block).all(), (path, seen)
        peak = max(peak, float(np.abs(block).max()))
        energy += float(np.sum(block.mean(axis=1) ** 2, dtype=np.float64))
        seen += len(block)
    assert seen == frames and 0 < peak <= 1 and energy > 0, (path, seen, peak, energy)
    return peak, 10 * math.log10(energy / frames)


@pytest.mark.parametrize("audio_id", INPUTS)
@pytest.mark.parametrize("model_id", MODELS)
def test_lane1_outputs(audio_id, model_id):
    source = sf.info(ROOT / "data/audio" / INPUTS[audio_id])
    assert (source.samplerate, source.channels, source.subtype) == (CANONICAL_SR, 2, "PCM_16"), source
    directory = ROOT / "outputs/denoised" / audio_id / model_id
    meta = json.loads((directory / "run_meta.json").read_text())
    assert meta["status"] == "ok", meta
    assert set(meta) == FIELDS
    assert (meta["audio_id"], meta["model_id"]) == (audio_id, model_id)
    assert meta["model_source"] and meta["git_commit"] not in ("", "unknown")
    assert (meta["native_sr"], meta["output_sr"], meta["output_channels"]) == (NATIVE_SR, CANONICAL_SR, 2)
    assert meta["input_duration_sec"] == pytest.approx(source.duration, abs=1e-6)
    assert meta["output_duration_sec"] == pytest.approx(source.duration, abs=1e-6)
    assert 0 <= meta["duration_diff_ms"] <= MAX_DURATION_DIFF_MS
    assert math.isfinite(meta["elapsed_sec"]) and meta["elapsed_sec"] > 0
    assert meta["rtf"] == pytest.approx(meta["elapsed_sec"] / source.duration, abs=1e-6)
    assert math.isfinite(meta["peak_vram_gb"])
    if model_id == "uvr_mdx_inst_hq3":
        assert meta["device"] == "cpu" and meta["peak_vram_gb"] == 0
    else:
        assert meta["device"] in ("cuda:0", "cuda:1") and meta["peak_vram_gb"] > 0
    fallback = meta["fallback_used"]
    if model_id == "bs_mamba2" and fallback is not None:
        assert fallback.startswith("scnet_xl (reason: ") and "SCNet XL IHF" in meta["model_source"]
    elif model_id == "mel_roformer_big_beta6" and fallback is not None:
        assert fallback.startswith("big_beta5e (reason: ") and "big_beta5e" in meta["model_source"]
    else:
        assert fallback is None
    peak, rms = check_pcm(directory / "full.wav", source.frames, CANONICAL_SR, 2)
    assert meta["duration_diff_ms"] == 0, "Lane 1 output must be sample-exact"
    assert meta["peak_abs"] == pytest.approx(peak, abs=1 / 32768 + 1e-6)
    assert meta["rms_dbfs"] == pytest.approx(rms, abs=0.05)
    mono_frames = math.ceil(source.frames * EVAL_16K_SR / CANONICAL_SR)
    check_pcm(directory / "full_16k_mono.wav", mono_frames, EVAL_16K_SR, 1)


@pytest.mark.parametrize("audio_id", INPUTS)
@pytest.mark.parametrize("model_id", MODELS)
def test_sync_at_start_middle_end(audio_id, model_id):
    source = ROOT / "data/audio" / INPUTS[audio_id]
    output = ROOT / "outputs/denoised" / audio_id / model_id / "full.wav"
    frames = 8 * CANONICAL_SR
    last_start = sf.info(source).frames - frames
    for offset in (0, last_start // 2, last_start):
        raw, rate = sf.read(source, start=offset, frames=frames, dtype="float32")
        vocals, out_rate = sf.read(output, start=offset, frames=frames, dtype="float32")
        assert rate == out_rate == CANONICAL_SR and raw.shape == vocals.shape == (frames, 2)
        correlation = correlate(vocals.mean(axis=1), raw.mean(axis=1), method="fft")
        lag_samples = int(np.argmax(correlation)) - (frames - 1)
        assert abs(lag_samples) * 1000 / rate <= 15, (output, offset, lag_samples)


@pytest.mark.parametrize("length", [23, 128, 2049])
def test_overlap_add_keeps_boundaries_and_partial_batch(length):
    mix = np.random.default_rng(0).standard_normal((2, length), dtype=np.float32)
    result = overlap_add(mix, lambda batch: batch, chunk_size=128, step=48, hop=16, batch_size=3)
    np.testing.assert_allclose(result, mix, atol=5e-7, rtol=0)


def test_round_trip_impulses_do_not_drift():
    samples = np.zeros((CANONICAL_SR + 17, 2), dtype=np.float32)
    indices = [97, 11041, 31999, len(samples) - 101]
    samples[indices] = 1
    native = resample_audio(samples, CANONICAL_SR, NATIVE_SR)
    result = overlap_add(native.T, lambda batch: batch, chunk_size=4410, step=2205, hop=441, batch_size=2)
    restored = resample_audio(result.T, NATIVE_SR, CANONICAL_SR)
    for channel in restored.T:
        np.testing.assert_array_equal(np.flatnonzero(channel > 0.5), indices)


def test_invalid_predictions_are_not_trimmed_or_silenced():
    mix = np.ones((2, 200), dtype=np.float32)
    with pytest.raises(AssertionError):
        overlap_add(mix, lambda batch: batch[..., 1:], 128, 64, 16, 1)
    with pytest.raises(AssertionError, match="non-finite"):
        overlap_add(mix, lambda batch: batch * np.nan, 128, 64, 16, 1)


def test_failed_run_reports_traceback_and_reraises(monkeypatch):
    model = "uvr_mdx_inst_hq3"
    output = ROOT / "outputs/denoised/live_smoke30s" / model
    captured = {}
    monkeypatch.setattr(sys, "argv", [
        "runner", "--model", model, "--input", str(ROOT / "data/audio/live_smoke30s.wav"),
        "--output-dir", str(output), "--gpu", "0",
    ])
    monkeypatch.setattr(roformer_runner, "write_run_meta", lambda directory, meta: captured.update(meta))

    def fail(mix, meta):
        raise RuntimeError(f"test failure for {meta['audio_id']} {mix.shape}")

    with pytest.raises(RuntimeError, match="test failure for live_smoke30s"):
        roformer_runner.run_cli({model: "test"}, fail, cpu=True)
    assert captured["status"] == "failed" and captured["model_id"] == model
    assert "Traceback (most recent call last)" in captured["traceback"]
    assert "RuntimeError: test failure for live_smoke30s (2, 1323000)" in captured["traceback"]
