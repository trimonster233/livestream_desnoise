"""Phase 1 contracts, exact gates and read-only checks of the measured deliverables."""

import argparse
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.cigai77 import bench_phase1 as bench
from src.denoise.asd_gate import build_hysteresis_mask
from src.eval.eval_video_asd import frame_dbfs
from src.pipeline import osd


@pytest.mark.parametrize('value', ['', '4', '0,1,4', '3,7', '-1', '0,0', '0,', '01', '0, 1', 'cuda:0'])
def test_reject_unsafe_gpus(value):
    with pytest.raises(argparse.ArgumentTypeError):
        bench.parse_gpus(value)


def test_device_isolation_before_model_loading(monkeypatch):
    assert bench.parse_gpus('0,1,2,3') == (0, 1, 2, 3)
    assert bench.parse_gpus('3,1') == (3, 1)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    for gpu in (True, 1, 4, 5, 6, 7, '0'):
        with pytest.raises(ValueError, match='GPU'):
            osd._device(gpu)
    with pytest.raises(ValueError, match='Invalid GPUs'):
        bench.launch(bench.OUT / 'invalid', 'flow', [0, 4], 1, 'scale')
    with pytest.raises(RuntimeError, match='Unsafe worker'):
        bench.worker({'gpu': 1})


def test_bad_audio_segments_and_sample_clock():
    with TemporaryDirectory(dir=bench.OUT) as directory:
        path = Path(directory) / 'test.wav'
        sf.write(path, np.ones((48_000, 2), dtype=np.float32) / 8, 48_000)
        row = dict(segment_id='clip', start_sec=0.1, end_sec=0.9)
        (cid, wave), = osd._clips(path, [row])
        assert cid == 'clip' and wave.shape == (12_800,) and wave.dtype == np.float32
        for rows in ([row, row], [dict(row, start_sec=-1)], [dict(row, end_sec=2)], [dict(row, end_sec=0.1)]):
            with pytest.raises(ValueError, match='clip'):
                osd._clips(path, rows)


def test_speaker_proxy_and_powerset():
    assert osd.POWERSET[0] == () and osd.POWERSET[5] == (0, 1) and len(osd.POWERSET) == 11
    single, other, pair = np.eye(11)[[1, 2, 5]]
    assert osd._powerset_scores(np.tile(single, (20, 1))) == (0, 0, 1)
    assert osd._powerset_scores(np.tile(pair, (20, 1))) == (1, 1, 2)
    turns = np.repeat([single, other], 30, axis=0)
    assert osd._powerset_scores(turns) == (0, 0.5, 2)
    same = osd._speaker_changes('same', np.tile([1., 0.], (8, 1)))
    different = osd._speaker_changes('turns', np.tile(np.eye(2), (4, 1)))
    assert same['est_speakers'] == 1 and not same['is_multi_speaker']
    assert different['est_speakers'] == 2 and different['is_multi_speaker'] and different['overlap_ratio'] == 1
    assert set(different) == {'segment_id', 'osd_backend', 'overlap_ratio', 'multi_spk_score',
                              'est_speakers', 'is_multi_speaker'}
    with pytest.raises(AssertionError, match='broken'):
        osd._speaker_changes('broken', np.zeros((2, 3)))
    with pytest.raises(AssertionError):
        osd._powerset_scores(np.full((3, 11), np.nan))


def test_sweep_ties_endpoints_and_fpr():
    result = bench.threshold_scan(np.array([False, True, True, False]), np.array([0.1, 0.7, 0.8, 0.7]))
    assert len(result['sweep']) == 4 and result['roc_auc'] == pytest.approx(0.875)
    assert result['best']['threshold'] == 0.7 and result['best']['f1'] == pytest.approx(0.8)
    assert result['best']['fpr'] == 0.5 and result['sweep'][0]['tp'] == result['sweep'][0]['fp'] == 0
    assert result['sweep'][-1]['recall'] == result['sweep'][-1]['fpr'] == 1
    with pytest.raises(AssertionError):
        bench.threshold_scan(np.array([False, True]), np.array([0.1, np.inf]))


def test_calibration_pools_frames_and_respects_strict_bounds():
    frames = {'one': (np.array([True, True, True, True, False]), np.array([1., 1., 1., -1., 1.]),
                      np.array([-34., -34., -65., -52., 0.])),
              'two': (np.array([True, True, True]), np.array([1., -1., 0.5]), np.array([-10., -50., -90.]))}
    meta, rows = bench.calibrated(frames)
    assert meta == dict(act_med=-34, gain_db=10, active_frames=4)
    assert rows['one']['cal_non_lip_leak'] == rows['one']['cal_lip_drop'] == 0
    assert rows['one']['lip_active_audio_drop_ratio'] == 0.2
    assert rows['two']['cal_non_lip_leak'] == pytest.approx(1 / 3) and rows['two']['cal_lip_drop'] == 0
    with pytest.raises(AssertionError, match='No active'):
        bench.calibrated({'empty': (np.array([False]), np.ones(1), np.zeros(1))})


@pytest.mark.parametrize('group,key,gate', [
    ('h2', 'ab_pq', 'pq'), ('clean', 'ab_pq', 'pq'), ('h2', 'ced_music_mean', 'music'),
    ('h2', 'cal_non_lip_leak', 'leak'), ('h2', 'cal_lip_drop', 'drop'), ('clean', 'cal_lip_drop', 'drop'),
    (None, 'mean_cos_sim', 'cosine'),
])
def test_noninferiority_boundaries(group, key, gate):
    baseline = dict(h2=dict(ab_pq=7., ced_music_mean=0., cal_non_lip_leak=0., cal_lip_drop=0.),
                    clean=dict(ab_pq=7., cal_lip_drop=0.))
    candidate = dict(h2=dict(ab_pq=6.85, ced_music_mean=0.015, cal_non_lip_leak=0.02, cal_lip_drop=0.03),
                     clean=dict(ab_pq=6.85, cal_lip_drop=0.03), mean_cos_sim=0.92)
    assert all(bench.quality_gates(candidate, baseline).values())
    values = candidate[group] if group else candidate
    values[key] += -1e-6 if gate in ('pq', 'cosine') else 1e-6
    assert [name for name, passed in bench.quality_gates(candidate, baseline).items() if not passed] == [gate]


def test_mask_direction_and_interpolation():
    boxes = bench.interpolate_boxes(6, np.array([0, 2, 4]), [(0, 0, 2), (2, 4, 4), None])
    assert boxes[1] == (1, 2, 3) and boxes[-1] is boxes[-2] is None
    assert bench.interpolate_boxes(2, np.array([0]), [None]) == [None, None]
    clips = [dict(segment_id=row['segment_id'], mask='00', frames=8, open_ratio=0.)
             for row in bench.manifest('bench_v2')]
    row = dict(records=[dict(clips=clips)])
    reference = bench.masks(row)
    clips[0].update(mask='80', open_ratio=1 / 8)
    bench.visual_gate(row, reference)
    assert row['agreement'] > 0.99 and not row['closed_all'] and not row['passed']


def test_comparison_and_fail_closed_output():
    audio = np.arange(100, dtype=np.float32)
    result = bench.compare(audio, audio)
    assert result['max_abs_diff'] == 0 and result['cos_sim'] == pytest.approx(1)
    assert math.isfinite(result['si_sdr_db'])
    with pytest.raises(AssertionError):
        bench.compare(audio, np.zeros_like(audio))
    with TemporaryDirectory(dir=bench.OUT) as directory:
        path = Path(directory) / 'report.json'
        bench.save(path, result)
        with pytest.raises(ValueError):
            bench.save(path, dict(rtf=np.nan))
        assert bench.read(path) == result
    assert bench.fastest([dict(status='ok', throughput=2, passed=False), dict(status='oom_or_error')]) is None


def test_worker_exit_is_logged_and_sweep_continues(monkeypatch):
    class FailedWorker:
        def __init__(self, command, **kwargs):
            assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == '0'
            kwargs['stdout'].write('synthetic PPU error')

        def poll(self):
            return -11

        def wait(self, timeout):
            return -11

    monkeypatch.setattr(bench.subprocess, 'Popen', FailedWorker)
    with TemporaryDirectory(dir=bench.OUT) as directory:
        rows = bench.audio_sweep(Path(directory), 'tfgridnet')
        assert [row['batch'] for row in rows] == [1, 2, 4, 8]
        for row in rows:
            assert row['status'] == 'oom_or_error' and 'synthetic PPU error' in row['error']
            assert 'exit=[-11]' in row['traceback']


@pytest.fixture(scope='module')
def measured():
    data = bench.read(bench.OUT / 'phase1_bench.json')
    json.dumps(data, allow_nan=False)
    assert data['metadata']['stage'] == 'all' and set(data['metadata']['gpus']) == set(bench.GPUS)
    assert data['recommendations'] == bench.recommendations(data)
    assert (bench.OUT / 'phase1_bench.md').read_text() == bench.markdown(data)
    return data


def test_measured_coverage_and_wall_clock(measured):
    for name, workers in [('tfgridnet', [1, 2, 4, 6]), ('flow', [1, 2, 3, 4]), ('visual', [1, 2, 4])]:
        rows = measured[name]
        assert [row['workers_per_gpu'] for row in rows if row['trial'] == 'workers'] == workers
        assert [len(row['gpus']) for row in rows if row['trial'] == 'scale'] == ([4] if name == 'visual' else [1, 2, 4])
        if name != 'visual':
            batches = [row for row in rows if row['trial'] == 'batch']
            assert [row['batch'] for row in batches] == [1, 2, 4, 8]
            for row in batches:
                if row['status'] == 'ok':
                    assert row['gpus'] == ([0] if name == 'tfgridnet' else [1])
                    assert len(row['comparisons']) == 8 and row['max_abs_diff'] < 1e-4 and row['cos_sim'] > 0.999
    for key in ('tfgridnet', 'flow', 'visual', 'listeners', 'osd'):
        for row in measured[key]:
            assert set(row['gpus']) <= set(bench.GPUS)
            if row['status'] == 'oom_or_error':
                assert row['error'] and row['traceback']
                continue
            assert row['status'] == 'ok' and row['cold_sec'] > 0 and row['peak_vram_gb'] > 0
            records = row['records']
            assert len(records) == len(row['gpus']) * row['workers_per_gpu']
            assert {record['gpu'] for record in records} == set(row['gpus'])
            assert row['wall_sec'] == max(record['end'] for record in records) - min(record['start'] for record in records)
            assert min(record['end'] for record in records) > max(record['start'] for record in records)
            assert row['audio_sec'] == sum(record['audio_sec'] for record in records)
            assert row['throughput'] * row['rtf'] == pytest.approx(1)
            if key == 'tfgridnet' or key == 'flow' and row['trial'] != 'batch':
                assert row['audio_sec'] >= 240
            if key in ('tfgridnet', 'flow'):
                assert not any(record['cudnn_enabled'] for record in records)


def test_measured_visual_and_listeners(measured):
    grid = [row for row in measured['visual'] if row['trial'] == 'grid']
    assert {(row['stride'], row['batch']) for row in grid} == {(stride, batch) for stride in (1, 3, 5, 8)
                                                               for batch in (8, 32, 64)}
    references = {}
    for row in measured['visual']:
        if row['status'] != 'ok':
            assert row['error']
            continue
        assert row['audio_sec'] == pytest.approx(237.56)
        if row['stride'] == 1 and row['trial'] == 'grid':
            references[row['batch']] = bench.masks(row)
            for cid, mask in references[row['batch']].items():
                with np.load(bench.CACHE / f'{cid}.npz', allow_pickle=False) as cache:
                    np.testing.assert_array_equal(mask, build_hysteresis_mask(cache['visible'], cache['scores']))
        recomputed = dict(row)
        bench.visual_gate(recomputed, references[row['batch']])
        assert recomputed['agreement'] == row['agreement'] and recomputed['passed'] == row['passed']
        if row['trial'] != 'grid':
            assert row['passed'] and row['closed_all'] and row['agreement'] >= 0.99
    assert [row['batch'] for row in measured['listeners'] if row['kind'] == 'ced'] == [1, 8, 16, 32]
    for row in measured['listeners']:
        assert row['audio_sec'] == pytest.approx(949.504)
        if row['kind'] == 'sense':
            assert row['records'][0]['segments'] == 83 and row['records'][0]['characters'] > 0
        else:
            assert 0 <= row['records'][0]['ced_music_mean'] <= 1


def test_measured_euler_waveforms_and_calibration(measured):
    root = Path(measured['metadata']['run']) / 'euler'
    steps = measured['quality']['steps']
    assert [row['steps'] for row in steps] == [15, 10, 8, 6]
    for row in steps:
        assert len(row['clips']) == 6 and row['rtf'] == pytest.approx(row['wall_sec'] / row['audio_sec'])
        active = []
        for clip, baseline in zip(row['clips'], steps[0]['clips'], strict=True):
            cid = clip['segment_id']
            assert clip['seeds'] == baseline['seeds'] and cid == baseline['segment_id']
            path = root / str(row['steps']) / cid / 'full.wav'
            assert bench.digest(path) == clip['sha256']
            with np.load(bench.CACHE / f'{cid}.npz', allow_pickle=False) as cache:
                energy = frame_dbfs(path, int(cache['reference_samples'].item()))
                visible, scores = cache['visible'], cache['scores']
            active.append(energy[visible & (scores > 0.5)])
            adjusted = energy + row['gain_db']
            assert clip['cal_non_lip_leak'] == float((visible & (adjusted > -42) & (scores < 0)).mean())
            assert clip['cal_lip_drop'] == float((visible & (scores > 0.5) & (adjusted < -55)).mean())
            assert 0 <= clip['ced_music_mean'] <= 1 and clip['ab_pq'] > 0 and clip['ab_pc'] > 0
        assert row['act_med'] == float(np.median(np.concatenate(active)))
        assert row['gain_db'] == -24 - row['act_med']
        assert row['gates'] == bench.quality_gates(row, steps[0])
    assert measured['recommendations']['euler_steps'] == min(row['steps'] for row in steps if all(row['gates'].values()))


def test_measured_osd_pairing_and_roc(measured):
    assert [row['kind'] for row in measured['osd']] == ['diarizen', 'campplus']
    for index, (count, positives) in enumerate(((108, 6), (20, 5))):
        labels = []
        for model in measured['osd']:
            data = model['records'][0]['datasets'][index]
            predictions = data['predictions']
            assert len(predictions) == count and sum(item['label'] for item in predictions) == positives
            labels.append({item['segment_id']: item['label'] for item in predictions})
            assert len(labels[-1]) == count and data['rtf'] > 0 and data['peak_vram_gb'] > 0
            for item in predictions:
                assert 0 <= item['multi_spk_score'] <= 1 and 0 <= item['overlap_ratio'] <= 1
                assert type(item['est_speakers']) is int and item['est_speakers'] >= 0
                assert type(item['is_multi_speaker']) is bool and item['osd_backend'] == model['kind']
            if index == 0:
                assert data['live_fp'] == sum(item['is_multi_speaker'] for item in predictions[25:])
            assert len(data['sweep']) == 1 + len({item['multi_spk_score'] for item in predictions})
            assert data['best']['f1'] == max(point['f1'] for point in data['sweep'])
            for point in data['sweep']:
                assert point['tp'] + point['fn'] == positives and point['tn'] + point['fp'] == count - positives
                assert point['fpr'] == point['fp'] / (count - positives)
        assert labels[0] == labels[1]
