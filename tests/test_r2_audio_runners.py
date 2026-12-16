"""Check Lane A's real smoke artifacts and the runner sample clock."""

import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.denoise.contract import CANONICAL_SR, EVAL_16K_SR
from src.denoise.runners import dnr_v3_runner, sr48k_runner, urgent26_runner
from src.denoise.runners.clearervoice_runner import envelope_lag, overlap_add, sha256
from src.denoise.runners.urgent26_runner import read_input, verify_assets

SMOKE = ROOT / 'outputs/denoised/live_smoke30s'
RAW = ROOT / 'data/audio/live_smoke30s.wav'
ZIP = SMOKE / 'zipenhancer_16k/full_16k_mono.wav'
MODELS = urgent26_runner.MODELS | dnr_v3_runner.MODELS | sr48k_runner.MODELS
CASCADE = sr48k_runner.CASCADES


@pytest.fixture(scope='module')
def inputs():
    assert sf.info(RAW).channels == 2 and sf.info(ZIP).channels == 1
    return {RAW: read_input(RAW, CANONICAL_SR), ZIP: read_input(ZIP, EVAL_16K_SR)}


@pytest.mark.parametrize('model', [*MODELS, *CASCADE])
def test_smoke_artifacts(model, inputs):
    base = CASCADE.get(model, model)
    source, assets = MODELS[base]
    folder = SMOKE / model
    meta = json.loads((folder / 'run_meta.json').read_text())
    path = ZIP if base in sr48k_runner.MODELS else RAW
    assert meta['status'] == 'ok' and meta['fallback_used'] is None, meta
    assert (meta['model_id'], meta['model_source'], meta['audio_id']) == (model, source, SMOKE.name)
    assert meta['source_hub'] == ('HuggingFace' if base in urgent26_runner.MODELS else 'ModelScope')
    assert meta['checkpoint_sha256'] == assets
    assert meta['checkpoint_bytes'] == verify_assets(assets) <= 3_000_000_000
    assert meta['gpu'] in (0, 1) and meta['device'] == 'cuda:0' and 'ZW-M890P' in meta['ppu']
    assert meta['torch_version'].split('+')[0] == '2.11.0'
    assert meta['git_commit'] and meta['seed'] == 0 and meta['command']
    assert meta['chunk_sec'] == 8 and meta['overlap_sec'] == 2
    assert meta['input_sha256'] == sha256(path) and meta['input_sr'] == sf.info(path).samplerate
    assert meta['output_sr'] == meta['native_sr'] == CANONICAL_SR and meta['output_channels'] == 1
    assert meta['input_duration_sec'] == meta['output_duration_sec'] == 30
    assert meta['duration_diff_ms'] == 0.0
    for key in ('rtf', 'elapsed_sec', 'peak_vram_gb', 'peak_abs', 'sync_corr_peak'):
        assert math.isfinite(meta[key]) and meta[key] > 0, (model, key, meta[key])
    assert meta['rtf'] == pytest.approx(meta['elapsed_sec'] / 30, abs=1e-6)
    for name, rate in [('full.wav', CANONICAL_SR), ('full_16k_mono.wav', EVAL_16K_SR)]:
        output = folder / name
        info = sf.info(output)
        assert (info.format, info.channels, info.subtype) == ('WAV', 1, 'PCM_16')
        audio, saved_rate = sf.read(output, dtype='float32')
        assert saved_rate == rate and audio.dtype == np.float32 and audio.shape == (30 * rate,)
        assert np.isfinite(audio).all() and 0 < np.max(np.abs(audio)) <= 1, output
        if rate == CANONICAL_SR:
            assert sha256(output) == meta['output_sha256']
            rms = np.sqrt(np.mean(audio**2, dtype=np.float64))
            assert rms == pytest.approx(10 ** (meta['rms_dbfs'] / 20), abs=1 / 32768, rel=1e-4)
            lag, score = envelope_lag(inputs[path], audio)
            assert lag == meta['sync_lag_ms'] and abs(lag) <= 5, (output, lag, score)
            assert score == pytest.approx(meta['sync_corr_peak'], abs=1e-6)
            assert abs(envelope_lag(inputs[RAW], audio)[0]) <= 10, output
    if model == urgent26_runner.FLOW:
        assert meta['ema'] and meta['solver'] == 'euler' and meta['flow_steps'] == 15
    if model == 'dnr_v3_bandit2':
        assert meta['stem'] == 'speech' and meta['background_singing'] == 'zero-shot'


@pytest.mark.parametrize('model,base', CASCADE.items())
def test_restoration_and_cascade(model, base, inputs):
    folder = SMOKE / model
    meta = json.loads((folder / 'run_meta.json').read_text())
    assert meta['upstream_model'] == 'zipenhancer_16k' and meta['upstream_input_sha256'] == sha256(RAW)
    assert meta['sr_model'] == base
    assert sha256(folder / 'full.wav') == sha256(SMOKE / base / 'full.wav')
    restored = sf.read(folder / 'full.wav', dtype='float32')[0]
    assert meta['sync_corr_peak'] > 0.95
    freq, power = welch(np.stack([inputs[ZIP], restored]), CANONICAL_SR, nperseg=4800)
    high_band = power[:, (freq >= 9000) & (freq < 20000)].sum(axis=1)
    assert high_band[1] > high_band[0] > 0, (model, high_band)


@pytest.mark.parametrize('samples', [15999, 16001, 8 * 16000, 8 * 16000 + 1, 14 * 16000 + 7])
def test_fractional_sr_and_tail(samples):
    stream = io.BytesIO()
    audio = np.random.default_rng(0).uniform(-0.1, 0.1, (samples, 2)).astype('float32')
    sf.write(stream, audio, EVAL_16K_SR, format='WAV', subtype='FLOAT')
    stream.seek(0)
    raw = read_input(stream, EVAL_16K_SR)
    assert raw.shape == (3 * samples,) and raw.dtype == np.float32
    output = overlap_add(raw, 8 * CANONICAL_SR, 2 * CANONICAL_SR, np.copy)
    np.testing.assert_allclose(raw, output, rtol=1e-6, atol=1e-7)


def test_bad_input_and_chunk():
    with pytest.raises(AssertionError, match='48000'):
        read_input(RAW, EVAL_16K_SR)
    with pytest.raises(RuntimeError, match=r'\[0, 16\).*non-finite'):
        overlap_add(np.ones(30, dtype=np.float32), 16, 4, lambda chunk: chunk * np.nan)


@pytest.mark.parametrize('base,loader', [(sr48k_runner.MOSS, 'load_moss'), (sr48k_runner.LAVA, 'load_lava')])
def test_standalone_does_not_require_upstream_metadata(monkeypatch, base, loader):
    monkeypatch.setattr(sr48k_runner, loader, lambda meta: np.copy)
    meta = {'model_id': base, 'input_path': 'denoiser.wav'}
    assert sr48k_runner.load_sr(meta) is np.copy
    assert meta['sr_model'] == base and 'upstream_model' not in meta


def test_cascade_rejects_other_denoisers():
    path = SMOKE / 'tfgridnet_urgent25/full_16k_mono.wav'
    with pytest.raises(AssertionError, match='tfgridnet_urgent25'):
        sr48k_runner.load_sr({'model_id': 'zipenhancer_lavasr48k', 'input_path': str(path)})


@pytest.mark.parametrize('gpu', ['-1', '2', '7'])
def test_reject_other_gpus_before_loading(monkeypatch, gpu):
    monkeypatch.setattr(sys, 'argv', ['runner', '--input', str(RAW), '--output-dir', str(SMOKE),
                                     '--gpu', gpu, '--model', urgent26_runner.BSRNN])
    with pytest.raises(SystemExit) as error:
        urgent26_runner.run(urgent26_runner.MODELS, pytest.fail)
    assert error.value.code == 2
