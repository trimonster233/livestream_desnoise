"""Lane B signal/metric invariants and the real, isolated bench_v2 smoke artifacts."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.denoise.runners import audio_tse_runner as audio_tse
from src.denoise.runners import av_tse_runner as av_tse
from src.denoise.runners import prompt_sep_runner as prompt_sep
from src.denoise.runners.clearervoice_runner import envelope_lag, sha256
from src.eval.eval_video_asd import frame_dbfs, metrics

BENCH = ROOT / 'outputs/denoised/bench_v2'
VIDEO = ROOT / 'data/video_smoke15s.mp4'
SMOKE = ROOT / 'data/audio/live_smoke30s.wav'
ANCHOR = BENCH / 'live_0055_anchor.wav'


@pytest.mark.parametrize('gpu', [-1, 0, 1, 4, 5, 6, 7])
def test_gpu_guard(gpu):
    with pytest.raises(ValueError, match='physical GPU'):
        audio_tse.activate_gpu(gpu)


def test_failed_run_is_visible(monkeypatch, tmp_path):
    args = audio_tse.runner_parser(audio_tse.MODEL).parse_args(
        ['--input', str(SMOKE), '--output-dir', str(tmp_path), '--gpu', '2'])

    def fail(gpu):
        raise RuntimeError(f'Unavailable PPU {gpu}')

    monkeypatch.setattr(audio_tse, 'activate_gpu', fail)
    with pytest.raises(RuntimeError, match='Unavailable PPU 2'):
        audio_tse.run(args, audio_tse.SOURCE, 16000, audio_tse.extract)
    meta = json.loads((tmp_path / 'run_meta.json').read_text())
    assert meta['status'] == 'failed' and 'RuntimeError: Unavailable PPU 2' in meta['traceback']
    assert not (tmp_path / 'full.wav').exists()


def test_anchor_matches_frozen_clean_span():
    segments = (ROOT / 'outputs/manifest/live/segments.jsonl').read_text().splitlines()
    segment, = [row for row in map(json.loads, segments) if row['segment_id'] == 'live_0055']
    assert segment['bucket'] == 'B4_clean_speech' and segment['end_sec'] - segment['start_sec'] >= 8
    start = round(segment['start_sec'] * 48000)
    enrollment, rate = sf.read(ANCHOR, dtype='int16')
    assert rate == 48000 and enrollment.shape == (8 * rate,)
    reference = ROOT / 'outputs/denoised/live/tfgridnet_urgent25/full.wav'
    expected, _ = sf.read(reference, start=start, frames=len(enrollment), dtype='int16')
    np.testing.assert_array_equal(enrollment, expected)
    mixture, rate = sf.read(SMOKE, dtype='int16')
    offset = 60 * rate
    assert offset + len(mixture) <= start
    original, _ = sf.read(ROOT / 'data/audio/live_48k_stereo.wav', start=offset, frames=len(mixture), dtype='int16')
    np.testing.assert_array_equal(original, mixture)


def test_reject_silent_enrollment(tmp_path):
    path = tmp_path / 'silence.wav'
    sf.write(path, np.zeros(80000, dtype=np.float32), 16000)
    with pytest.raises(AssertionError, match='silence.wav'):
        audio_tse.read_wav(path, 16000)


def test_attention_merges_rank_scaled_update_and_finetuned_bias():
    base = {'module.audio_branch.block.attn.qkv.weight': np.eye(2)}
    tuned = {'audio_branch.block.attn.qkv.lora_A': np.eye(2),
             'audio_branch.block.attn.qkv.lora_B': np.full((2, 2), 4.0),
             'audio_branch.block.attn.qkv.bias': np.ones(2)}
    merged = prompt_sep.merge_attention(base, tuned, rank=2)
    np.testing.assert_array_equal(merged['block.attn.qkv.weight'], np.eye(2) + 2)
    np.testing.assert_array_equal(merged['block.attn.qkv.bias'], np.ones(2))


def test_crop_interpolation_does_not_invent_face_visibility():
    frames = np.full((3, 100, 100), 80, dtype=np.uint8)
    crops, seen = av_tse.crop_faces(frames, [(50, 50, 25), None, (52, 50, 25)])
    assert crops.shape == (3, 112, 112) and crops.dtype == np.uint8 and (crops == 80).all()
    assert seen.tolist() == [True, False, True]
    blank, missing = av_tse.crop_faces(frames, [None] * 3)
    assert not blank.any() and not missing.any()


@pytest.mark.parametrize('rate', [16000, 48000])
def test_energy_frame_clock_and_stereo_power(tmp_path, rate):
    step = rate // 25
    path = tmp_path / 'candidate.wav'
    wave = np.repeat([0.1, 0.001, 0.01], [step, step, 1]).astype(np.float32)
    sf.write(path, np.stack([wave, -wave], axis=1), rate, subtype='FLOAT')
    samples = len(wave) * (48000 // rate)
    np.testing.assert_allclose(frame_dbfs(path, samples), [-20, -60, -40], atol=1e-5)
    with pytest.raises(ValueError, match='candidate.wav'):
        frame_dbfs(path, samples + 1920)


def test_asd_strict_thresholds_visibility_and_all_frame_denominator():
    seen = np.array([True, True, True, True, True, True, False, False])
    scores = np.array([-1.0, -1.0, 0.0, 0.5, 1.0, 1.0, -1.0, 1.0])
    energy = np.array([-41.0, -42.0, -25.0, -60.0, -55.0, -56.0, -20.0, -70.0])
    result = metrics('test', seen, scores, energy)
    assert result['video_lip_usable'] is True
    assert result['face_present_ratio'] == 6 / 8 and result['lip_active_ratio'] == 2 / 8
    assert result['non_lip_audio_leak_ratio'] == result['lip_active_audio_drop_ratio'] == 1 / 8
    assert result['asd_score_on_voiced'] == -0.5
    assert result['asd_score_mean'] == pytest.approx(scores[:6].mean())
    empty = metrics('empty', ~np.ones_like(seen), scores, energy)
    assert not empty['video_lip_usable'] and empty['non_lip_audio_leak_ratio'] == 0
    assert empty['asd_score_mean'] == empty['asd_score_on_voiced'] == empty['lip_active_audio_drop_ratio'] == 0
    with pytest.raises(AssertionError, match='test'):
        metrics('test', seen, scores[:-1], energy)
    with pytest.raises(AssertionError, match='non-finite'):
        metrics('test', seen, scores, np.full_like(energy, np.nan))


def smoke_meta(folder):
    meta = json.loads((folder / 'run_meta.json').read_text())
    assert meta['status'] == 'ok' and meta['duration_diff_ms'] == 0.0, meta
    assert meta['gpu'] in (2, 3) and meta['device'] == 'cuda:0' and 'ZW-M890P' in meta['ppu']
    assert meta['seed'] == 0 and meta['git_commit'] and meta['command']
    assert meta['checkpoint_sha256'] == sha256(Path(meta['checkpoint_path']))
    assert all(math.isfinite(meta[key]) and meta[key] > 0 for key in ('elapsed_sec', 'rtf', 'peak_vram_gb'))
    assert meta['rtf'] == pytest.approx(meta['elapsed_sec'] / meta['input_duration_sec'], abs=5e-6)
    return meta


@pytest.mark.parametrize('runner, native', [(prompt_sep, 32000), (audio_tse, 16000), (av_tse, 16000)])
def test_reloaded_smoke_outputs(runner, native):
    folder = BENCH / runner.MODEL
    meta = smoke_meta(folder)
    assert (meta['model_id'], meta['model_source'], meta['native_sr']) == (runner.MODEL, runner.SOURCE, native)
    source = VIDEO if runner is av_tse else SMOKE
    assert meta['input_sha256'] == sha256(source)
    if runner is prompt_sep:
        assert (meta['pos_prompt'], meta['neg_prompt']) == (prompt_sep.POSITIVE, prompt_sep.NEGATIVE)
    if runner is audio_tse:
        assert meta['anchor_duration_sec'] == 8 and meta['anchor_sha256'] == sha256(ANCHOR)
    raw = av_tse.read_video_audio(source) if runner is av_tse else audio_tse.read_wav(source)
    assert meta['input_duration_sec'] == meta['output_duration_sec'] == len(raw) / 48000
    for name, rate in [('full.wav', 48000), ('full_16k_mono.wav', 16000)]:
        path = folder / name
        info = sf.info(path)
        assert (info.samplerate, info.subtype, info.channels) == (rate, 'PCM_16', 1)
        wave, _ = sf.read(path, dtype='float32')
        assert wave.shape == (math.ceil(len(raw) * rate / 48000),) and wave.dtype == np.float32
        assert np.isfinite(wave).all() and 0 < np.max(np.abs(wave)) <= 1, path
        if rate == 48000:
            assert meta['output_sha256'] == sha256(path)
            lag, correlation = envelope_lag(raw, wave)
            assert lag == meta['sync_lag_ms'] and abs(lag) <= 15
            assert correlation == pytest.approx(meta['sync_corr_peak'])


def test_video_asd_artifact():
    folder = BENCH / 'light_asd'
    meta = smoke_meta(folder)
    assert meta['asd_audio_source'] == 'original_video' and meta['video_sha256'] == sha256(VIDEO)
    assert meta['audio_sha256'] == sha256(BENCH / av_tse.MODEL / 'full.wav')
    assert meta['frame_count'] == meta['input_duration_sec'] * 25
    path = folder / 'video_asd.jsonl'
    assert sha256(path) == meta['output_sha256']
    record, = map(json.loads, path.read_text().splitlines())
    assert record['segment_id'] == VIDEO.stem and record['video_lip_usable'] is True
    assert math.isfinite(record['asd_score_mean']) and math.isfinite(record['asd_score_on_voiced'])
    assert 0 < record['lip_active_ratio'] <= record['face_present_ratio'] <= 1
    assert 0 <= record['non_lip_audio_leak_ratio'] <= record['face_present_ratio']
    assert 0 <= record['lip_active_audio_drop_ratio'] <= record['lip_active_ratio']
