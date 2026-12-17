"""Routing boundaries, sample clocks and independent readback of the five-video run."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.denoise.asd_gate import apply_asd_soft_gate
from src.eval.audio_metrics import read_rows
from src.pipeline import stage0_scan as scan, stage2_denoise_pool as pool, run_all5 as run
from src.pipeline.router import KEEP, NO_LIP, R0, R1, R2, R3, ROUTES, SINGING, route_segment
from src.pipeline.segmenter import FRAME, SR, VIDEOS, read_span, segment_video, split_timeline, wav_path

OUT = ROOT / 'outputs/pipeline/all5'


def features(**changes):
    return dict(dict(segment_id='case', valid_seed_ratio=0.02, ced_speech=0.55, ced_music=0.,
                     ced_singing=0., sv_has_bgm=False, room_face_count=1, face_present_ratio=0.5,
                     visual_overlap_ratio=0., diarizen_overlap_ratio=0.), **changes)


@pytest.mark.parametrize('changes,expected', [
    ({}, R0),
    (dict(valid_seed_ratio=0.01999, ced_speech=0., ced_music=1., room_face_count=3, visual_overlap_ratio=1.), NO_LIP),
    (dict(ced_speech=0.299, ced_music=0.20, room_face_count=2, visual_overlap_ratio=1.), SINGING),
    (dict(ced_speech=0.299, ced_singing=0.015), SINGING),
    (dict(ced_speech=0.30, ced_singing=0.015), R0),
    (dict(room_face_count=2, visual_overlap_ratio=0.05, ced_music=0.9), R3),
    (dict(room_face_count=3, diarizen_overlap_ratio=0.08), R3),
    (dict(room_face_count=2, visual_overlap_ratio=0.04999, diarizen_overlap_ratio=0.07999), R0),
    (dict(visual_overlap_ratio=1., diarizen_overlap_ratio=0.14999), R0),
    (dict(ced_music=0.09999, diarizen_overlap_ratio=0.15), R3),
    (dict(ced_music=0.10, diarizen_overlap_ratio=0.9), R1),
    (dict(ced_music=0.08), R1), (dict(ced_singing=0.02), R1),
    (dict(ced_music=0.35), R2), (dict(ced_singing=0.08), R2),
    (dict(sv_has_bgm=True, ced_music=0.25, diarizen_overlap_ratio=0.10), R2),
    (dict(sv_has_bgm=True, ced_music=0.25, diarizen_overlap_ratio=0.09999), R1),
    (dict(sv_has_bgm=True, ced_music=0.24999, diarizen_overlap_ratio=0.10), R1),
    (dict(ced_music=0.34, diarizen_overlap_ratio=0.5), R1),
    (dict(sv_has_bgm=True), R1),
])
def test_priority_and_boundaries(changes, expected):
    original = features(**changes)
    result = route_segment(original)
    assert result['route'] == expected and result['keep_for_training'] == (expected in KEEP)
    assert all(result[k] == v for k, v in original.items())
    flags = {NO_LIP: ['no_target_lip_activity'], SINGING: ['singing_or_bgm_only'], R3: ['multi_speaker_separated']}
    assert result['flags'] == flags.get(expected, [])


def test_secondary_flags_and_invalid_diagnostics():
    result = route_segment(features(ced_speech=0.30, ced_music=0.25, face_present_ratio=0.499))
    assert result['route'] == R1 and not result['keep_for_training']
    assert result['flags'] == ['borderline_singing', 'low_face_coverage']
    assert not route_segment(features(ced_speech=0.42, ced_music=0.25))['borderline_singing']
    for kwargs in (dict(room_face_count=0), dict(sv_has_bgm='false'), dict(ced_music=float('nan')),
                   dict(valid_seed_ratio=-1), dict(diarizen_overlap_ratio=1.001)):
        with pytest.raises(ValueError, match='case'):
            route_segment(features(**kwargs))


@pytest.mark.parametrize('length', [8 * SR, 14 * SR, 16 * SR, 16 * SR + 1, 28 * SR + 1, 49 * SR + 13])
def test_sample_partition(length):
    audio = np.zeros(length, dtype=np.float32)
    rows = split_timeline(audio, 'synthetic')
    assert rows[0]['start_sample'] == 0 and rows[-1]['end_sample'] == length
    assert all(a['end_sample'] == b['start_sample'] for a, b in zip(rows, rows[1:]))
    assert all(8 <= r['duration_sec'] <= 14 and r['start_sample'] % FRAME == 0 for r in rows)
    assert sum(r['end_sample'] - r['start_sample'] for r in rows) == length


def test_rms_valley_and_impossible_durations():
    wave = np.ones((22 * SR, 2), dtype=np.float32)
    wave[10 * SR - 2 * FRAME:10 * SR + 2 * FRAME] = 0.
    assert split_timeline(wave, 'pause')[0]['end_sample'] == 10 * SR
    for n in (0, 7 * SR, 15 * SR):
        with pytest.raises(ValueError, match='cannot partition'):
            split_timeline(wave[:n], 'short')
    with pytest.raises(ValueError, match='48 kHz'):
        split_timeline(wave, 'wrong', 44100)
    wave[-1, 1] = np.inf
    with pytest.raises(ValueError, match='broken'):
        split_timeline(wave, 'broken')


def test_no_fabricated_face_and_pane_overlap():
    assert scan.main_face([], 'empty') is None
    boxes = np.array([[1, 1, 11, 11, .99], [0, 0, 40, 30, .91]])
    assert scan.main_face(boxes, 'sticker') == (20., 15., 20.)
    n = 100
    row = dict(video_id='s1_xiaoyu', segment_id='tiny', start_sample=0, end_sample=n * FRAME)
    cache = dict(visible=np.ones(n, bool), scores=np.ones(n), multi=np.arange(n) == 0,
                 upper_visible=np.arange(n) < 5, upper_scores=np.ones(n),
                 lower_visible=np.arange(n) < 4, lower_scores=np.ones(n))
    result = scan.visual_features(row, cache)
    assert result['room_face_count'] == 2 and result['visual_overlap_ratio'] == 0.05
    assert result['multi_face_frames'] == 1 and result['valid_seed_frame_count'] == 100
    cache['visible'][:] = False
    result = scan.visual_features(row, cache)
    assert result['face_present_ratio'] == result['valid_seed_ratio'] == result['visual_overlap_ratio'] == 0
    cache['visible'][:4] = True
    assert scan.visual_features(row, cache)['valid_seed_ratio'] == 0


def test_cards_and_process_isolation(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    run.validate_gpu(0)
    for gpu in (False, -1, 1, 4, 5, 6, 7, '0'):
        with pytest.raises(RuntimeError, match='Unsafe GPU'):
            run.validate_gpu(gpu)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,4')
    with pytest.raises(RuntimeError, match='Unsafe GPU'):
        run.validate_gpu(0)
    for heavy in (R1, R2):
        rows = [dict(duration_sec=pool.SPEED[k] * (100 if k == heavy else 1), route=k) for k in (R1, R2, R3)]
        loads, cards = pool.allocation(rows)
        assert loads[heavy] == pytest.approx(100) and len(cards[heavy]) == 2
        assert sorted(sum(cards.values(), [])) == list(range(4))
        rows4 = [dict(duration_sec=pool.SPEED[k] * (100 if k == heavy else 1), route=k) for k in pool.SPEED]
        loads8, cards8 = pool.allocation(rows4, gpus=tuple(range(8)))
        assert loads8[heavy] == pytest.approx(100) and len(cards8[heavy]) >= 2
        assert sorted(sum(cards8.values(), [])) == list(range(8))
    assert pool.allocation([dict(route=R0)])[1] == {k: [] for k in pool.SPEED}


def test_context_crop_and_ola():
    timeline = segment_video('live')
    rows = [dict(r, ordinal=i) for i, r in enumerate([*timeline[:5], timeline[-1]], 1)]
    sizes = []

    def identity(batch, seeds, steps):
        sizes.append(len(batch))
        assert batch.shape == (len(seeds), 8 * SR) and batch.dtype == np.float32 and steps == 15
        return batch

    assert pool.context_bounds(rows[0])[0] == 0
    assert pool.context_bounds(rows[-1])[1] == rows[-1]['total_samples']
    outputs = list(pool.batch_enhance(identity, rows))
    assert sizes[0] == 8 and max(sizes) == 8
    for row, (wave, seeds) in zip(rows, outputs, strict=True):
        lo, hi = pool.context_bounds(row)
        assert lo == max(0, row['start_sample'] - SR // 2)
        assert hi == min(row['total_samples'], row['end_sample'] + SR // 2)
        assert len(seeds) == len(set(seeds)) == len(pool.offsets(hi - lo))
        expected = read_span(wav_path('live'), lo, hi, 2).mean(axis=1)
        np.testing.assert_allclose(wave, expected, atol=1e-7, rtol=0)
    assert list(pool.offsets(14 * SR)) == [0, 6 * SR]
    assert list(pool.offsets(14 * SR + 1)) == [0, 6 * SR, 12 * SR]


def test_wall_clock_union():
    assert run.union_seconds([(1, 4), (3, 6), (2, 3), (8, 9)]) == 6.
    assert run.union_seconds([]) == 0.


def test_all5_routing_and_frame_caches():
    rows = read_rows(OUT / 'stage0_routed.jsonl')
    assert len(rows) == len({r['segment_id'] for r in rows})
    assert set(r['route'] for r in rows) == set(ROUTES)
    assert sum(r['end_sample'] - r['start_sample'] for r in rows) == round(1893.312 * SR)
    for vid in VIDEOS:
        subset = [r for r in rows if r['video_id'] == vid]
        timeline = segment_video(vid)
        frames = math.ceil(sf.info(wav_path(vid)).frames / FRAME)
        cache = scan.load_cache(OUT, vid)
        for prefix in ('', 'upper_', 'lower_') if vid == 's1_xiaoyu' else ('',):
            seen, scores = cache[prefix + 'visible'], cache[prefix + 'scores']
            assert seen.shape == scores.shape == (frames,) and seen.dtype == np.bool_
            assert np.isfinite(scores).all() and scores.dtype.kind == 'f'
        for row, original in zip(subset, timeline, strict=True):
            assert all(row[k] == v for k, v in original.items())
            assert route_segment(row) == row
            assert all(row[k] == v for k, v in scan.visual_features(row, cache).items())
            assert row['sv_has_bgm'] == ('BGM' in row['sv_events'])
        if vid == 's1_xiaoyu':
            assert any(r['room_face_count'] >= 2 and r['visual_overlap_ratio'] > 0 for r in subset)


@pytest.mark.parametrize('vid', VIDEOS)
def test_all5_exact_pcm_and_dropped_silence(vid):
    rows = [r for r in read_rows(OUT / 'stage0_routed.jsonl') if r['video_id'] == vid]
    full = OUT / 'stitched' / f'{vid}_clean.wav'
    info = sf.info(full)
    assert info.frames == sf.info(wav_path(vid)).frames
    assert (info.samplerate, info.channels, info.subtype) == (SR, 2, 'PCM_16')
    cache = scan.load_cache(OUT, vid)
    for row in rows:
        start, end = row['start_sample'], row['end_sample']
        path = pool.clean_path(OUT, row)
        actual = read_span(full, start, end, 2)
        if row['route'] not in KEEP:
            assert not path.exists() and np.count_nonzero(actual) == 0, row['segment_id']
            continue
        part = sf.info(path)
        assert (part.frames, part.samplerate, part.subtype) == (end - start, SR, 'PCM_16')
        signal = read_span(path, 0, end - start, 2 if row['route'] == R0 else 1)
        assert signal.dtype == np.float32 and signal.any() and np.all(actual == signal), row['segment_id']
        span = scan.frame_slice(row)
        # A constant input recovers the exact gain, including collar and raised-cosine fades.
        gain, diag = apply_asd_soft_gate(np.ones(end - start, np.float32), SR, cache['visible'][span],
                                         cache['scores'][span], **scan.GATE)
        assert not signal[gain == 0].any(), row['segment_id']
        assert diag['valid_seed_frame_count'] == row['valid_seed_frame_count']
        if row['route'] == R0:
            raw = read_span(wav_path(vid), start, end, 2)
            np.testing.assert_allclose(signal, raw * gain[:, None], rtol=0, atol=1 / 32768)


def test_quality_and_history_coverage():
    report = json.loads((OUT / 'pipeline_report.json').read_text())
    json.dumps(report, allow_nan=False)
    rows = read_rows(OUT / 'stage0_routed.jsonl')
    kept = [r for r in rows if r['route'] in KEEP]
    checks = read_rows(OUT / 'work/clean_checks.jsonl')
    assert len(kept) == report['kept'] == len(checks) == len(list((OUT / 'clean_segments').glob('*/*.wav')))
    assert {r['segment_id'] for r in checks} == {r['segment_id'] for r in kept}
    assert all(r['duration_diff_ms'] == 0. for r in checks)
    audit = read_rows(OUT / 'quality_audit.jsonl', kept)
    for row, quality in zip(kept, audit, strict=True):
        assert quality['raw']['ced_music'] == row['ced_music']
        assert quality['ced_music_reduction'] == quality['raw']['ced_music'] - quality['clean']['ced_music']
        for mode in ('raw', 'clean'):
            assert all(math.isfinite(quality[mode][key]) for key in run.METRICS)
            for key in ('ced_music', 'cal_non_lip_leak', 'cal_lip_drop'):
                assert 0 <= quality[mode][key] <= 1
    assert run.summarize_audit(audit) == report['quality']
    historical = run.history_rows()
    replay = read_rows(OUT / 'work/history_routed.jsonl', historical)
    for source, result in zip(historical, replay, strict=True):
        assert all(result[k] == v for k, v in source.items()) and route_segment(result) == result
    assert len(replay) == 165 and report['history'] == run.history_metrics(replay)
    assert report['routes'] == run.distribution(rows)
    assert set(report['physical_gpus']) == set(range(4))
    assert all(r['gpu'] in (*range(4), None) for r in report['workers'])
    for kind, count in [('visual', 4), *pool.WORKERS.items()]:
        mapping = Counter(r['gpu'] for r in report['workers'] if r['kind'] == kind)
        devices = range(4) if kind == 'visual' else report['cards'][kind]
        assert mapping == {gpu: count for gpu in devices}
    times = report['seconds']
    assert 0 < times['steady_compute'] <= times['through_stitch'] <= times['end_to_end']
    assert (OUT / 'pipeline_report.md').read_text() == run.markdown(report)


def test_pack_matches_source_and_stitched():
    folder = OUT / 'spotcheck_pack'
    rows = read_rows(OUT / 'stage0_routed.jsonl')
    selected = read_rows(folder / 'manifest.jsonl')
    assert 18 <= len(selected) <= 20 and len(selected) == len({r['segment_id'] for r in selected})
    counts = Counter(r['route'] for r in rows)
    packed = Counter(r['route'] for r in selected)
    assert all(min(counts[k], 3) <= packed[k] <= 4 for k in ROUTES)
    for row in selected:
        vid = row['video_id']
        start, end = row['start_sample'], row['end_sample']
        for key, path in [('raw', wav_path(vid)), ('routed_clean', OUT / 'stitched' / f'{vid}_clean.wav')]:
            wave, sr = sf.read(folder / row[key], dtype='float32')
            assert sr == SR and np.array_equal(wave, read_span(path, start, end, 2))
        assert scan.video_info(folder / row['video'])[2] == math.ceil((end - start) / FRAME)
