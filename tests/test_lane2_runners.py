"""Validate the four Lane 2 smoke and canonical artifacts, without running inference."""

import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.denoise.contract import CANONICAL_SR, EVAL_16K_SR, MAX_DURATION_DIFF_MS
from src.denoise.runners.clearervoice_runner import (
    MAX_LAG_MS, envelope_lag, overlap_add, read_mono, sha256,
)

OUTPUTS = ROOT / 'outputs/denoised'
MODELS = {
    'mossformer2_se_48k': ('alibabasglab/MossFormer2_SE_48K', 48000, None),
    'zipenhancer_16k': ('iic/speech_zipenhancer_ans_multiloss_16k_base', 16000, None),
    'anyenhance_v1_45m': ('viewfinder-annn/AnyEnhance-v1', 44100, 'missing_official_inference_code'),
    'tfgridnet_urgent25': ('kohei0209/tfgridnet_urgent25', 48000, 'external_size_gt_3gb'),
}


@pytest.fixture(scope='module', params=['live_smoke30s', 'live'])
def recording(request):
    audio_id = request.param
    filename = 'live_smoke30s.wav' if audio_id == 'live_smoke30s' else 'live_48k_stereo.wav'
    path = ROOT / 'data/audio' / filename
    info = sf.info(path)
    assert (info.samplerate, info.channels, info.subtype) == (CANONICAL_SR, 2, 'PCM_16')
    audio, _ = sf.read(path, dtype='float32', always_2d=True)
    assert np.isfinite(audio).all() and audio.shape == (info.frames, 2)
    mono = (audio[:, 0] + audio[:, 1]) * 0.5
    return audio_id, mono, sha256(path)


@pytest.mark.parametrize('model', MODELS)
def test_outputs(recording, model):
    audio_id, raw, input_hash = recording
    source, native_sr, reason = MODELS[model]
    folder = OUTPUTS / audio_id / model
    meta = json.loads((folder / 'run_meta.json').read_text())
    assert meta['status'] == 'ok', meta
    assert (meta['audio_id'], meta['model_id'], meta['model_source']) == (audio_id, model, source)
    assert meta['native_sr'] == native_sr and meta['input_sha256'] == input_hash
    assert meta['output_sr'] == CANONICAL_SR and meta['output_channels'] == 1
    assert meta['gpu'] in (2, 3) and meta['device'] == 'cuda:0' and 'ZW-M890P' in meta['ppu']
    assert meta['git_commit'] and len(meta['checkpoint_sha256']) == 64
    if reason:
        assert meta['fallback_used'].startswith(model) and reason in meta['fallback_used']
    else:
        assert meta['fallback_used'] is None
    assert meta['chunk_sec'] == 16 and meta['overlap_sec'] == 2 and meta['seed'] == 0
    duration = len(raw) / CANONICAL_SR
    assert meta['input_duration_sec'] == duration and meta['output_duration_sec'] == round(duration, 6)
    assert meta['duration_diff_ms'] == 0 <= MAX_DURATION_DIFF_MS
    for key in ('elapsed_sec', 'peak_vram_gb', 'rtf', 'peak_abs', 'sync_corr_peak'):
        assert math.isfinite(meta[key]) and meta[key] > 0, (folder, key, meta[key])
    assert meta['rtf'] == pytest.approx(meta['elapsed_sec'] / duration, abs=3e-6)
    for filename, rate in [('full.wav', CANONICAL_SR), ('full_16k_mono.wav', EVAL_16K_SR)]:
        path = folder / filename
        info = sf.info(path)
        assert (info.format, info.subtype, info.channels, info.samplerate) == ('WAV', 'PCM_16', 1, rate)
        assert info.frames == math.ceil(len(raw) * rate / CANONICAL_SR), path
        audio, _ = sf.read(path, dtype='float32')
        assert audio.shape == (info.frames,) and audio.dtype == np.float32, path
        assert np.isfinite(audio).all() and 0 < np.max(np.abs(audio)) <= 1, path
        if rate == CANONICAL_SR:
            assert meta['output_sha256'] == sha256(path)
            rms = np.sqrt(np.mean(audio ** 2, dtype=np.float64))
            assert abs(rms - 10 ** (meta['rms_dbfs'] / 20)) <= 1 / 32768 + rms * 1e-4
            lag, peak = envelope_lag(raw, audio)
            assert lag == meta['sync_lag_ms'] and abs(lag) <= MAX_LAG_MS, (path, lag, peak)
            assert peak == pytest.approx(meta['sync_corr_peak'], abs=1e-6)


@pytest.mark.parametrize('length', [1, 15, 16, 17, 30, 31, 60, 105])
def test_sample_clock(length):
    audio = np.random.default_rng(0).normal(size=length).astype('float32')
    actual = overlap_add(audio, 16, 3, lambda chunk: chunk.copy())
    np.testing.assert_allclose(actual, audio, rtol=1e-6, atol=1e-7)


def test_both_channels_and_lag_sign():
    stream = io.BytesIO()
    stereo = np.zeros((CANONICAL_SR, 2), dtype='float32')
    stereo[4800, 0] = 0.5
    stereo[9600, 1] = 0.25
    sf.write(stream, stereo, CANONICAL_SR, format='WAV', subtype='PCM_16')
    stream.seek(0)
    mono = read_mono(stream)
    np.testing.assert_array_equal(mono, (stereo[:, 0] + stereo[:, 1]) * 0.5)
    assert envelope_lag(mono, np.roll(mono, 17 * 48))[0] == 17
    assert envelope_lag(mono, np.roll(mono, -17 * 48))[0] == -17


def test_bad_chunk_reports_position():
    audio = np.zeros(30, dtype='float32')
    audio[18] = np.nan
    with pytest.raises(RuntimeError, match=r'\[14, 30\).*non-finite'):
        overlap_add(audio, 16, 2, lambda chunk: chunk)


def test_deferred_models():
    path = OUTPUTS / 'live/skipped_models_lane2.jsonl'
    records = [json.loads(line) for line in path.read_text().splitlines()]
    by_id = {row['model_id']: row for row in records}
    assert len(records) == len(by_id)
    assert by_id['sam_audio_base']['reason'] == 'gated_access_required'
    assert by_id['anyenhance_360m_selfcritic']['reason'] == 'missing_official_inference_code'
    assert by_id['flowsep']['reason'] == 'external_size_gt_3gb' and by_id['flowsep']['size_gb'] == 3.84
    assert by_id.keys().isdisjoint(MODELS)
