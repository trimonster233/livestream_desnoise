"""Run the fixed four-card pipeline from the project root with python -m src.pipeline.run_all5."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import shlex
import socket
import subprocess
import sys
from time import monotonic, sleep

PROCESS_START = monotonic()

import numpy as np
import soundfile as sf

from scripts.cigai77 import bench_phase1 as phase1
from src.denoise.contract import get_git_commit
from src.eval.audio_metrics import BUCKETS, EXTRA, MODELS, identifier, read_rows
from . import bg_vocal_sep as bgsep, speaker_verify as verify, stage0_scan as scan, stage2_denoise_pool as pool
from .router import KEEP, NO_LIP, R0, R1, R2, R3, R4, ROUTES, SINGING, route_segment
from .segmenter import (
    ROOT, SR, FPS, FRAME, VIDEOS, cohost_panes, read_span, segment_video,
    split_ced_scene_transitions, split_timeline_from_asd, split_timeline_from_multiface_asd,
    wav_path, video_path,
)

GPUS = (0, 1, 2, 3)
ALL_GPUS = (0, 1, 2, 3, 4, 5, 6, 7)
MASK = ','.join(map(str, GPUS))
ENVS = dict(phase1.ENVS, **{R1: phase1.ENVS['tfgridnet'], R2: phase1.ENVS['flow'],
                            R3: phase1.ENVS['flow'], R4: ROOT / '.venv-sep',
                            'refine_asd': phase1.ENVS['visual'],
                            'bg_vocal_usef': phase1.ENVS['visual'],
                            'bg_vocal_sr': phase1.ENVS['flow'],
                            'bg_vocal_gate': phase1.ENVS['visual']})
SEED = phase1.SEED
METRICS = ('ced_music', 'ab_pq', 'ab_pc', 'cal_non_lip_leak', 'cal_lip_drop')
REGRESSION_IDS = ('live_0024', 'live_0032', 'live_0039', 's3_xinyi_0037', 'live_0027', 'live_0029', 's3_xinyi_0002')
REGRESSION_POINTS = (
    ('live', 150.0), ('live', 272.0), ('live', 358.0), ('live', 435.0),
    ('s1_xiaoyu', 74.0), ('s1_xiaoyu', 178.0), ('s1_xiaoyu', 235.0), ('s1_xiaoyu', 267.0),
    ('s3_xinyi', 28.0), ('s3_xinyi', 422.0),
    ('s5_sing', 142.0), ('s5_sing', 210.0), ('s5_sing', 255.0), ('s5_sing', 388.4), ('s5_sing', 392.0), ('s5_sing', 403.0), ('s5_sing', 548.0),
)
STITCH_CROSSFADE_HALF = round(0.0075 * SR)  # 7.5 ms each side = 15 ms equal-sum raised-cosine seam crossfade
INACTIVE_AUDIO_DEFAULTS = dict(
    ced_music=0., ced_music_max=0., ced_instrument=0., ced_instrument_max=0.,
    ced_singing=0., ced_singing_max=0., ced_speech=0., ced_speech_max=0.,
    ced_laughter=0., ced_laughter_max=0., sv_events=[], sv_has_bgm=False,
    sv_text='', sv_emotion='', diarizen_osd_backend='skipped_no_lip',
    diarizen_overlap_ratio=0., diarizen_multi_spk_score=0.,
    diarizen_est_speakers=0, diarizen_is_multi_speaker=False,
)


def write_rows(path, rows):
    with path.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def parse_gpus(spec: str) -> tuple[int, ...]:
    vals = tuple(int(tok.strip()) for tok in spec.split(',') if tok.strip())
    if not vals or len(vals) != len(set(vals)) or any(g not in ALL_GPUS for g in vals):
        raise ValueError(f'Invalid --gpus specification: {spec!r}')
    return vals


def parse_videos(spec: str) -> tuple[str, ...]:
    vals = tuple(identifier(tok.strip()) for tok in spec.split(',') if tok.strip())
    if not vals or len(vals) != len(set(vals)):
        raise ValueError(f'Invalid --videos specification: {spec!r}')
    return vals


def validate_gpu(gpu, allowed=None):
    valid = GPUS if allowed is None else tuple(allowed)
    if type(gpu) is not int or gpu not in valid or os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise RuntimeError(f'Unsafe GPU assignment {gpu!r}, mask={os.environ.get("CUDA_VISIBLE_DEVICES")!r}')


def load_worker(kind, gpu, rows, work):
    """Warm one example per resident model. No throughput sweep or repeated model construction."""
    if kind == 'visual':
        model = scan.load_visual()
        task = dict(rows[0], start=0, end=FPS * 2)
        crops, _, _ = scan.decode_crops(task, model[0])
        raw = read_span(wav_path(task['video_id']), 0, task['end'] * FRAME, 2)
        phase1.visual_scores(model[1], raw.mean(axis=1), scan.stabilize_crops(crops), overlap=True)
    elif kind == 'refine_asd':
        model = scan.load_light_asd()
        dummy_crops = np.full((FPS, 112, 112), 128, dtype=np.uint8)
        phase1.visual_scores(model, np.zeros(SR, dtype=np.float32), dummy_crops, overlap=True)
    elif kind == 'diarizen':
        scan.diar_scan(gpu, rows[:scan.DIAR_BATCH])  # osd._diarizen is process-cached
        model = gpu
    elif kind == 'sense':
        from .osd import _campplus
        sv_model = scan.load_sense()
        scan.sense_scan(sv_model, rows[:1])
        campp_model = _campplus(gpu)
        verify._embed_waves(campp_model, [np.zeros(verify.MIN_CAMP_SAMPLES, dtype=np.float32)])
        model = (sv_model, campp_model)
    elif kind == 'ced':
        import torch
        model = scan.load_listeners()
        wave = scan.clip16(rows[0])
        scan.ced_scan(model, [wave])
        model['aesthetic'].forward([{'path': torch.from_numpy(wave)[None], 'sample_rate': 16000}])
    elif kind in ('bg_vocal_usef', 'bg_vocal_sr', 'bg_vocal_gate'):
        model = None
    elif kind == R4:
        model = pool.load_singing_vocal()
        start, _ = pool.context_bounds(rows[0])
        warm_len = min(SR * 2, rows[0]['total_samples'] - start)
        raw = read_span(wav_path(rows[0]['video_id']), start, start + warm_len, 2)
        pool.separate_singing_vocal(model, raw)
    else:
        assert kind in pool.SPEED, kind
        infer = phase1.load_enhancer('flow' if kind == R2 else 'tfgridnet')
        cascade = pool.load_cascade() if kind == R3 else None
        model = infer, cascade
        start, _ = pool.context_bounds(rows[0])
        start = min(start, max(0, rows[0]['total_samples'] - pool.WINDOW))
        raw = read_span(wav_path(rows[0]['video_id']), start, start + pool.WINDOW, 2)
        warm = infer(raw.mean(axis=1)[None], [0], steps=pool.FLOW_STEPS)
        if kind == R3:
            example = dict(rows[0], start_sample=start + pool.CONTEXT, end_sample=start + pool.WINDOW - pool.CONTEXT)
            pool.separate(cascade, warm[0], example, work)
    return model


def execute(kind, model, rows, out):
    if kind == 'visual':
        return scan.scan_visual(model, rows, out / 'work')
    if kind == 'refine_asd':
        return scan.refine_visual_and_gate(model, rows, out)
    if kind == 'ced':
        features = scan.ced_scan(model, [scan.clip16(r) for r in rows])
        return {r['segment_id']: f for r, f in zip(rows, features, strict=True)}
    if kind == 'sense':
        return scan.sense_scan(model[0], rows)
    if kind == 'verify_speaker':
        return verify.verify_all_speakers(model[1], rows, out)
    if kind == 'plan_bg_vocal_sep':
        return verify.plan_bg_vocal_sep(model[1], rows, out)
    if kind == 'commit_bg_vocal_sep':
        return verify.verify_and_commit_bg_vocal_sep(model[0], model[1], rows, out)
    if kind == 'bg_vocal_usef':
        return bgsep.run_usef_worker(rows, out)
    if kind == 'bg_vocal_sr':
        return bgsep.run_sr_worker(rows, out)
    if kind == 'bg_vocal_gate':
        return bgsep.run_gate_worker(rows, out)
    if kind == 'audit_asr':
        return verify.audit_asr_truncation(model[0], rows, out)
    if kind == 'audit_repair_asr':
        return verify.audit_and_repair_asr_truncation(model[0], model[1], rows, out)
    if kind in ('diarizen', 'history'):
        return scan.diar_scan(model, rows)
    if kind == 'audit':
        return scan.audit_listeners(model, rows, out)
    batch_size = int(os.environ.get('ALL5_BATCH_SIZE', pool.BATCH))
    import torch
    if torch.backends.cudnn.enabled and torch.cuda.is_available():
        total_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
        if total_gib < 30.0:
            # cuDNN fused RNN allocates large workspace on B*T batches; cap per-route batch on <=24 GiB GPUs.
            cap = {R1: 2, R2: 6, R3: 1}.get(kind)
            if cap is not None:
                batch_size = min(batch_size, cap)
    return pool.denoise(kind, model, rows, out, batch_size=batch_size)


def worker(path):
    job = phase1.read(path)
    kind, gpu, rows = job['kind'], job['gpu'], job['rows']
    validate_gpu(gpu, allowed=job.get('gpus', GPUS))
    import torch

    from src.denoise.contract import is_zw_ppu

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1, gpu
    torch.backends.cudnn.enabled = (not is_zw_ppu()) or (kind in ('visual', 'diarizen', 'refine_asd'))
    torch.set_num_threads(2)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    out = path.parent.parent
    with torch.inference_mode():
        model = load_worker(kind, gpu, rows, path.parent)
        torch.cuda.synchronize()
        ready = monotonic()
        path.with_suffix('.ready').touch()
        for line in sys.stdin:
            command = line.strip()
            exec_kind = command
            if command == 'history' and kind == 'diarizen':
                rows = phase1.read(path.parent / 'history_rows.json')
            elif command == 'rescan_split' and kind in ('ced', 'sense', 'diarizen'):
                rows = phase1.read(path.parent / 'split_rows.json')
                exec_kind = kind
            elif command == 'verify_speaker' and kind == 'sense':
                rows = phase1.read(path.parent / 'verify_rows.json')
            elif command == 'plan_bg_vocal_sep' and kind == 'sense':
                rows = phase1.read(path.parent / 'bg_sep_plan_input.json')
            elif command == 'commit_bg_vocal_sep' and kind == 'sense':
                rows = phase1.read(path.parent / 'bg_sep_commit_input.json')
            elif command in ('audit', 'audit_asr', 'audit_repair_asr') and kind in ('ced', 'sense'):
                rows = phase1.read(path.parent / 'audit_rows.json')
            elif command != kind:
                raise ValueError((path, command))
            torch.cuda.reset_peak_memory_stats()
            start = monotonic()
            result = execute(exec_kind, model, rows, out)
            torch.cuda.synchronize()
            end = monotonic()
            record = dict(kind=command, gpu=gpu, ready=ready, start=start, end=end, count=len(rows),
                          device=torch.cuda.get_device_name(0), torch=torch.__version__,
                          peak_gib=torch.cuda.max_memory_allocated() / 2**30, result=result)
            phase1.save(path.with_suffix(f'.{command}.json'), record)


class Resident:
    """One pinned process with an explicit ready barrier and a pipe for subsequent phases."""
    def __init__(self, stack, out, index, kind, gpu, rows, gpus=GPUS):
        mask = ','.join(map(str, gpus))
        if type(gpu) is not int or gpu not in gpus or os.environ['CUDA_VISIBLE_DEVICES'] != mask:
            raise ValueError(f'Invalid plan for GPU {gpu!r}')
        self.kind = kind
        self.path = out / 'work' / f'{kind}-{index}.json'
        self.log = self.path.with_suffix('.log')
        phase1.save(self.path, dict(kind=kind, gpu=gpu, rows=rows, gpus=list(gpus)))
        cache = str(self.path.with_suffix('.cache'))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONDONTWRITEBYTECODE='1',
                   PYTHONHASHSEED=str(SEED), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
                   HF_HUB_OFFLINE='1', MODELSCOPE_OFFLINE='1', XDG_CACHE_HOME=cache, NUMBA_CACHE_DIR=cache,
                   MPLCONFIGDIR=cache, TMPDIR=str(self.path.parent), ALL5_JOB=str(self.path))
        self.launch = monotonic()
        with self.log.open('x') as log:
            self.process = subprocess.Popen([str(ENVS[kind] / 'bin/python'), '-Bu', '-m', 'src.pipeline.run_all5'],
                                            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=log,
                                            stderr=subprocess.STDOUT, text=True)
        stack.callback(self.close)

    def wait_for(self, suffix):
        path = self.path.with_suffix(suffix)
        start = monotonic()
        while not path.exists():
            if self.process.poll() is not None:
                raise RuntimeError(f'{self.log}: exit {self.process.returncode}\n{self.log.read_text()[-2500:]}')
            if monotonic() - start > phase1.TIMEOUT:
                raise TimeoutError(self.log)
            sleep(0.02)
        return path

    def send(self, command):
        self.process.stdin.write(command + '\n')
        self.process.stdin.flush()

    def receive(self, command):
        record = phase1.read(self.wait_for(f'.{command}.json'))
        record.update(launch=self.launch, log=str(self.log))
        return record

    def close(self):
        if not self.process.stdin.closed:
            self.process.stdin.close()
            code = self.process.wait()
            if code:
                raise RuntimeError(f'{self.log}: exit {code}\n{self.log.read_text()[-2500:]}')


def run_phase(stack, out, jobs, passthrough=None, *, gpus=GPUS):
    started = monotonic()
    workers = [Resident(stack, out, i, *job, gpus=gpus) for i, job in enumerate(jobs)]
    for proc in workers:
        proc.wait_for('.ready')
    print(f'{len(workers)} workers ready after {monotonic() - started:.3f} s', flush=True)
    for proc in workers:
        proc.send(proc.kind)
    records, resident = [], {}
    if passthrough:
        begin = monotonic()
        result = pool.denoise(R0, None, passthrough, out)
        records.append(dict(kind=R0, gpu=None, start=begin, end=monotonic(), count=len(result), result=result))
    for proc in workers:
        records.append(proc.receive(proc.kind))
        if proc.kind in ('ced', 'diarizen', 'sense'):
            resident[proc.kind] = proc
        else:
            proc.process.stdin.close()
    for proc in workers:
        if proc.kind not in resident and proc.process.wait():
            raise RuntimeError(f'{proc.log}: exit {proc.process.returncode}')
    return records, resident, monotonic() - started


def combine(rows, out, features, videos=None):
    vids = tuple(dict.fromkeys(r['video_id'] for r in rows)) if videos is None else tuple(videos)
    caches = {vid: scan.load_cache(out, vid) for vid in vids}
    result = []
    active_ids = {r['segment_id'] for r in rows if r.get('is_visual_active', True)}
    all_ids = {r['segment_id'] for r in rows}
    assert len(all_ids) == len(rows), (len(all_ids), len(rows))
    for mapping in features:
        assert set(mapping) == active_ids, (len(mapping), len(active_ids))
    for row in rows:
        record = dict(row, **scan.visual_features(row, caches[row['video_id']]))
        if row.get('is_visual_active', True):
            for mapping in features:
                record.update(mapping[row['segment_id']])
        else:
            record.update(INACTIVE_AUDIO_DEFAULTS)
        routed = route_segment(record)
        if not row.get('is_visual_active', True):
            assert routed['route'] == NO_LIP, (row['segment_id'], routed['route'], routed['valid_seed_ratio'])
        result.append(routed)
    return result


def _crossfade_seam(track: np.ndarray, prev_row: dict, curr_row: dict, out: Path, half: int = STITCH_CROSSFADE_HALF) -> bool:
    """Blend a 15 ms KEEP-to-KEEP seam using denoised ungated overlap context (zero energy dip, zero drop leak)."""
    if prev_row['route'] not in KEEP or curr_row['route'] not in KEEP:
        return False
    cut = curr_row['start_sample']
    assert prev_row['end_sample'] == cut, (prev_row['segment_id'], curr_row['segment_id'])
    h = min(half, cut - prev_row['start_sample'], curr_row['end_sample'] - cut)
    if h < 16 or not track[cut - h:cut].any() or not track[cut:cut + h].any():
        return False
    if prev_row['route'] == R0 or curr_row['route'] == R0:
        return False
    prev_ug, curr_ug = pool.ungated_path(out, prev_row), pool.ungated_path(out, curr_row)
    if not (prev_ug.is_file() and curr_ug.is_file()):
        return False
    p_lo, p_hi = pool.context_bounds(prev_row)
    c_lo, c_hi = pool.context_bounds(curr_row)
    if cut + h > p_hi or cut - h < c_lo:
        return False
    prev_ext = read_span(prev_ug, cut - p_lo, cut + h - p_lo, 1)
    curr_ext = read_span(curr_ug, cut - h - c_lo, cut - c_lo, 1)
    w = (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, 2 * h, dtype=np.float32))))[:, None]
    left = w[:h] * track[cut - h:cut] + (1.0 - w[:h]) * curr_ext
    right = w[h:] * prev_ext + (1.0 - w[h:]) * track[cut:cut + h]
    assert np.isfinite(left).all() and np.isfinite(right).all()
    track[cut - h:cut] = np.clip(left, -1.0, 1.0)
    track[cut:cut + h] = np.clip(right, -1.0, 1.0)
    return True


def stitch(out, rows, videos=None):
    folder = out / 'stitched'
    folder.mkdir()
    vids = tuple(dict.fromkeys(r['video_id'] for r in rows)) if videos is None else tuple(videos)
    results = {}
    for vid in vids:
        subset = [r for r in rows if r['video_id'] == vid]
        total = sf.info(wav_path(vid)).frames
        track = np.zeros((total, 2), dtype=np.float32)
        pos = 0
        for row in subset:
            start, end = row['start_sample'], row['end_sample']
            assert start == pos < end <= total and row['total_samples'] == total, row
            pos = end
            if row['route'] in KEEP:
                path = pool.clean_path(out, row)
                audio, rate = sf.read(path, dtype='float32', always_2d=True)
                assert rate == SR and audio.shape == (end - start, 2 if row['route'] == R0 else 1), (path, audio.shape)
                track[start:end] = audio
        assert pos == total, (vid, pos, total)
        crossfaded = 0
        for prev_row, curr_row in zip(subset, subset[1:]):
            if _crossfade_seam(track, prev_row, curr_row, out):
                crossfaded += 1
        path = folder / f'{vid}_clean.wav'
        sf.write(path, track, SR, subtype='PCM_16')
        actual, rate = sf.read(path, dtype='int16', always_2d=True)
        actual_f32, _ = sf.read(path, dtype='float32', always_2d=True)
        assert rate == SR and actual.shape == track.shape and np.isfinite(actual_f32).all(), path
        assert float(np.max(np.abs(track - actual_f32))) <= 1.0 / 32767.0 + 1e-5, path
        for row in subset:
            if row['route'] not in KEEP:
                assert not actual[row['start_sample']:row['end_sample']].any(), row['segment_id']
        results[vid] = dict(samples=total, duration_sec=total / SR, duration_diff_ms=0.,
                            drop_nonzero_samples=0, crossfaded_seams=crossfaded,
                            sha256=phase1.digest(path))
    return results


def history_rows():
    rows = []
    for vid in VIDEOS:
        path = ROOT / 'outputs/manifest' / vid / 'segments.jsonl'
        pos = 0
        for row in read_rows(path):
            start, end = (round(row[key] * SR) for key in ('start_sec', 'end_sec'))
            assert row['audio_id'] == vid and row['bucket'] in BUCKETS and start == pos < end, (path, row)
            pos = end
            rows.append(dict(video_id=vid, segment_id=row['segment_id'], start_sample=start, end_sample=end,
                             start_sec=row['start_sec'], end_sec=row['end_sec'], bucket=row['bucket'],
                             ced_music=row['raw_ced_music'], ced_speech=row['raw_ced_speech'],
                             ced_singing=row['raw_ced_singing'], sv_has_bgm='BGM' in row['raw_sensevoice_events']))
        assert pos == sf.info(wav_path(vid)).frames, (path, pos)
    assert len(rows) == len({r['segment_id'] for r in rows}) == 165
    return rows


def history_metrics(rows):
    groups = {bucket: [bucket] for bucket in BUCKETS}
    groups.update(speech=[BUCKETS[i] for i in (0, 1, 3)], bgm=[BUCKETS[i] for i in (2, 4)])
    report = {}
    for key, buckets in groups.items():
        subset = [r for r in rows if r['bucket'] in buckets]
        dropped = [r['segment_id'] for r in subset if r['route'] not in KEEP]
        report[key] = dict(total=len(subset), dropped=len(dropped), ids=dropped,
                           rate=len(dropped) / len(subset) if subset else None)
    correct = report['speech']['total'] - report['speech']['dropped'] + report['bgm']['dropped']
    return dict(groups=report, total=len(rows), correct=correct, accuracy=correct / len(rows))


def choose_spots(rows, audit=None):
    by_id = {row['segment_id']: row for row in rows}
    chosen, seen = [], set()
    # Pin known regression moments by timestamp first (stable across utterance-aligned segmentation).
    for vid, ts in REGRESSION_POINTS:
        for row in rows:
            if row['video_id'] == vid and row['start_sec'] <= ts < row['end_sec']:
                if row['segment_id'] not in seen:
                    chosen.append(row)
                    seen.add(row['segment_id'])
                break
    if not chosen:
        for cid in REGRESSION_IDS:
            if cid in by_id and cid not in seen:
                chosen.append(by_id[cid])
                seen.add(cid)

    groups = {route: [row for row in rows if row['route'] == route] for route in ROUTES}
    limits = {route: min(3, len(group)) for route, group in groups.items()}
    changed = True
    while sum(limits.values()) < 20 and changed:
        changed = False
        for route in (R4, R3, R2, R1, R0, NO_LIP, SINGING):
            if sum(limits.values()) < 20 and len(groups[route]) > limits[route]:
                limits[route] += 1
                changed = True
    for route, group in groups.items():
        feature = {R3: 'visual_overlap_ratio', R0: 'valid_seed_ratio', R4: 'valid_seed_ratio',
                   NO_LIP: 'face_present_ratio'}.get(route, 'ced_music')
        group.sort(key=lambda r: (r[feature], r['segment_id']))
        for i in range(limits[route]):
            pick = group[math.floor((i + 0.5) * len(group) / limits[route])]
            if pick['segment_id'] not in seen:
                chosen.append(pick)
                seen.add(pick['segment_id'])

    # Surface up to 6 additional worst alerted segments so defects are never hidden.
    max_total = 32 if len({r['video_id'] for r in rows}) >= 6 else 26
    if audit:
        alerted = [a for a in audit if a.get('alerts')]
        alerted.sort(key=lambda a: (
            -len(a['alerts']),
            -a.get('asr', {}).get('onset_del_chars', 0),
            a.get('speaker', {}).get('post_min_sim') if a.get('speaker', {}).get('post_min_sim') is not None else 1.0,
            -a['clean']['ced_music'],
            a['segment_id'],
        ))
        added_alerts = 0
        for a in alerted:
            cid = a['segment_id']
            if cid in by_id and cid not in seen and added_alerts < 6 and len(chosen) < max_total:
                chosen.append(by_id[cid])
                seen.add(cid)
                added_alerts += 1
    assert len(chosen) == len({r['segment_id'] for r in chosen})
    return chosen


def spotcheck(out, row):
    vid, cid = row['video_id'], row['segment_id']
    dest = out / 'spotcheck_pack' / cid
    dest.mkdir()
    start, end = row['start_sample'], row['end_sample']
    raw = read_span(wav_path(vid), start, end, 2)
    clean = read_span(out / 'stitched' / f'{vid}_clean.wav', start, end, 2)
    assert bool(clean.any()) == (row['route'] in KEEP), cid
    for key, wave in [('raw', raw), ('routed_clean', clean)]:
        path = dest / f'{key}.flac'
        sf.write(path, wave, SR, subtype='PCM_16')
        saved, rate = sf.read(path, dtype='float32')
        assert rate == SR and np.array_equal(wave, saved), (path, wave.shape, saved.shape)
    frames = math.ceil((end - start) / FRAME)
    video = dest / 'video.mp4'
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-n', '-threads', '2', '-ss', str(start / SR),
                    '-i', str(video_path(vid)), '-map', '0:v:0', '-an', '-frames:v', str(frames), '-c:v', 'libx264',
                    '-threads', '2', '-preset', 'fast', '-crf', '26', '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart', str(video)], check=True)
    assert scan.video_info(video)[2] == frames, (video, frames)
    return dict(row, raw=f'{cid}/raw.flac', routed_clean=f'{cid}/routed_clean.flac',
                video=f'{cid}/video.mp4', video_frames=frames, audio_samples=end - start, duration_diff_ms=0.)


def _compress_full_video(out: Path, vid: str, manifest_rows: list[dict]) -> dict:
    dest = out / 'spotcheck_pack' / 'full_media' / vid
    dest.mkdir(parents=True, exist_ok=True)
    src_mp4 = video_path(vid)
    w, h, n_frames = scan.video_info(src_mp4)
    vf = "scale='min(360,iw)':-2" if w >= h else "scale=-2:'min(420,ih)'"
    out_mp4 = dest / 'video.mp4'
    subprocess.run([
        'ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-y', '-threads', '2',
        '-i', str(src_mp4), '-map', '0:v:0', '-an', '-vf', vf,
        '-c:v', 'libx264', '-threads', '2', '-preset', 'slow', '-crf', '32', '-g', '50',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out_mp4),
    ], check=True)
    out_w, out_h, out_frames = scan.video_info(out_mp4)
    assert out_frames == n_frames, (vid, out_frames, n_frames)

    out_raw = dest / 'raw.m4a'
    subprocess.run([
        'ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-y', '-i', str(wav_path(vid)),
        '-vn', '-c:a', 'aac', '-b:a', '96k', '-ar', str(SR), '-movflags', '+faststart', str(out_raw),
    ], check=True)

    out_cln = dest / 'clean.m4a'
    subprocess.run([
        'ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-y', '-i', str(out / 'stitched' / f'{vid}_clean.wav'),
        '-vn', '-ac', '1', '-c:a', 'aac', '-b:a', '64k', '-ar', str(SR), '-movflags', '+faststart', str(out_cln),
    ], check=True)

    total_samples = sf.info(wav_path(vid)).frames
    dur_sec = total_samples / SR
    timeline = [
        dict(
            segment_id=r['segment_id'],
            start_sec=round(float(r['start_sec']), 3),
            end_sec=round(float(r['end_sec']), 3),
            duration_sec=round(float(r['duration_sec']), 3),
            route=r['route'],
            content_type=r['content_type'],
            training_tier=r['training_tier'],
            tier_label_zh=r['tier_label_zh'],
            hard_issues=r.get('hard_issues') or [],
            hard_issues_zh=r.get('hard_issues_zh') or [],
            info_notes_zh=r.get('info_notes_zh') or [],
            sv_raw_text=r.get('sv_raw_text') or '',
            sv_clean_text=r.get('sv_clean_text') or '',
        )
        for r in manifest_rows
    ]
    return dict(
        video_id=vid,
        duration_sec=round(dur_sec, 3),
        width=out_w,
        height=out_h,
        video=f'full_media/{vid}/video.mp4',
        raw=f'full_media/{vid}/raw.m4a',
        clean=f'full_media/{vid}/clean.m4a',
        video_bytes=out_mp4.stat().st_size,
        raw_bytes=out_raw.stat().st_size,
        clean_bytes=out_cln.stat().st_size,
        segments=timeline,
    )


def make_full_media(out: Path, videos: tuple[str, ...], *, gpus=GPUS) -> list[dict]:
    manifest_rows = read_rows(out / 'training_manifest.jsonl')
    by_vid = {}
    for r in manifest_rows:
        by_vid.setdefault(r['video_id'], []).append(r)
    with ThreadPoolExecutor(max_workers=min(len(videos), len(gpus))) as executor:
        items = list(executor.map(lambda v: _compress_full_video(out, v, by_vid.get(v, [])), videos))
    (out / 'spotcheck_pack' / 'full_videos.json').write_text(
        json.dumps(items, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8'
    )
    return items


def make_pack(out, rows, audit=None, *, gpus=GPUS):
    folder = out / 'spotcheck_pack'
    folder.mkdir()
    with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        samples = list(executor.map(lambda r: spotcheck(out, r), choose_spots(rows, audit)))
    write_rows(folder / 'manifest.jsonl', samples)
    return dict(Counter(r['route'] for r in samples))


def distribution(rows, videos=None):
    vids = tuple(dict.fromkeys(r['video_id'] for r in rows)) if videos is None else tuple(videos)
    result = {}
    for vid in (*vids, 'all'):
        subset = [r for r in rows if vid == 'all' or r['video_id'] == vid]
        total = sum(r['end_sample'] - r['start_sample'] for r in subset)
        result[vid] = {}
        for route in ROUTES:
            matches = [r for r in subset if r['route'] == route]
            samples = sum(r['end_sample'] - r['start_sample'] for r in matches)
            result[vid][route] = dict(count=len(matches), count_share=len(matches) / len(subset),
                                      duration_sec=samples / SR, duration_share=samples / total)
    return result


def summarize_audit(audit):
    summary = {}
    for route in (*KEEP, 'all'):
        subset = [r for r in audit if route == 'all' or r['route'] == route]
        if subset:
            summary[route] = dict(count=len(subset))
            for mode in ('raw', 'clean'):
                summary[route][mode] = {key: float(np.mean([r[mode][key] for r in subset])) for key in METRICS}
            summary[route]['ced_music_reduction'] = float(np.mean([r['ced_music_reduction'] for r in subset]))
    return summary


def union_seconds(intervals):
    duration, last = 0., 0.
    for start, end in sorted(intervals):
        assert 0 < start <= end, (start, end)
        duration += max(0., end - max(last, start))
        last = max(last, end)
    return duration


def span(records, *kinds):
    subset = [r for r in records if not kinds or r['kind'] in kinds]
    if not subset:
        return 0.
    return max(r['end'] for r in subset) - min(r['start'] for r in subset)


def summarize_alerts(audit):
    counts = Counter(alert for row in audit for alert in (row.get('alerts') or ()))
    alerted = [row for row in audit if row.get('alerts')]
    alerted.sort(key=lambda a: (
        -len(a['alerts']),
        -a.get('asr', {}).get('onset_del_chars', 0),
        a.get('speaker', {}).get('post_min_sim') if a.get('speaker', {}).get('post_min_sim') is not None else 1.0,
        -a['clean']['ced_music'],
        a['segment_id'],
    ))
    worst = [dict(
        segment_id=a['segment_id'], route=a['route'], alerts=a['alerts'],
        onset_del_chars=a.get('asr', {}).get('onset_del_chars', 0),
        onset_del_text=a.get('asr', {}).get('onset_del_text', ''),
        sv_clean_text=a.get('asr', {}).get('sv_clean_text', ''),
        post_min_sim=a.get('speaker', {}).get('post_min_sim'),
        muted_islands=a.get('speaker', {}).get('muted_islands', 0),
        ced_music=round(a['clean']['ced_music'], 4),
        ced_singing=round(a['clean']['ced_singing'], 4),
        cal_lip_drop=round(a['clean']['cal_lip_drop'], 4),
    ) for a in alerted[:12]]
    post_sims = [a['speaker']['post_min_sim'] for a in audit
                 if a.get('speaker', {}).get('post_min_sim') is not None]
    return dict(
        total_checked=len(audit),
        alerted_segments=len(alerted),
        alert_counts=dict(counts),
        total_muted_islands=sum(a.get('speaker', {}).get('muted_islands', 0) for a in audit),
        onset_del_segments=sum(a.get('asr', {}).get('onset_del_chars', 0) >= 1 for a in audit),
        min_post_speaker_sim=round(min(post_sims), 4) if post_sims else None,
        median_post_speaker_sim=round(float(np.median(post_sims)), 4) if post_sims else None,
        worst_segments=worst,
    )


def timing(phase_a, phase_b, times, phase_refine=(), verify_rec=None, phase_v=None):
    def _cold(phase):
        gpu = [(r['launch'], r['ready']) for r in phase if r['gpu'] is not None]
        return union_seconds(gpu) if gpu else 0.

    if phase_v is not None:
        times['visual'] = span(phase_v, 'visual')
        times['audio'] = span(phase_a, 'ced', 'diarizen', 'sense')
        times['scan_active'] = times['visual'] + times['audio']
        times['scan_cold'] = _cold(phase_v) + _cold(phase_a)
    else:
        times['scan_active'] = span(phase_a)
        times['visual'] = span(phase_a, 'visual')
        times['audio'] = span(phase_a, 'ced', 'diarizen', 'sense')
        times['scan_cold'] = _cold(phase_a)
    times['stage2_active'] = union_seconds([(r['start'], r['end']) for r in phase_b]) if phase_b else 0.
    times['refine_active'] = span(phase_refine) if phase_refine else 0.
    times['verify_speaker'] = (verify_rec['end'] - verify_rec['start']) if verify_rec else 0.
    for key in ('ced', 'diarizen', 'sense', *KEEP):
        times[key] = span(phase_a + phase_b, key)
    times['stage2_cold'] = _cold(phase_b)
    times['refine_cold'] = _cold(phase_refine)
    writes, active = [], []
    for record in (*phase_b, *phase_refine):
        pos = record['start']
        for row in record['result']:
            active.append((pos, row['write_start']))
            writes.append((row['write_start'], row['write_end']))
            pos = row['write_end']
        active.append((pos, record['end']))
    times['clip_write_verify'] = union_seconds(writes)
    times['stage2_compute'] = union_seconds(active)
    times['steady_compute'] = (
        times['segment'] + times['scan_active'] + times['route']
        + times['stage2_compute'] + times['verify_speaker']
    )


def provenance(out, gpus=GPUS, videos=VIDEOS):
    checkpoints = [ROOT / 'weights/r2_av' / name for name in ('sfd_face.pth', 'light_asd.model', 'av_mossformer2.pt')]
    checkpoints += [ROOT / 'weights/r2_audio' / name for name in (
        'flow_bsrnn.ckpt', 'last_best_checkpoint_m.pt', 'last_best_checkpoint_g.pt')]
    checkpoints += [ROOT / 'weights/lane2/valid.loss.ave_5best.pth', ROOT / 'weights/r3_osd/diarizen_s80/pytorch_model.bin',
                    ROOT / 'weights/r3_osd/campplus/campplus_cn_common.bin',
                    MODELS / 'SenseVoiceSmall/model.pt', EXTRA / 'models/mispeech/ced-base/model.safetensors',
                    EXTRA / 'models/facebook/audiobox-aesthetics/checkpoint.pt']
    for name in ('big_beta6.ckpt', 'big_beta6.yaml'):
        cand = ROOT / 'weights/lane1' / name
        if cand.is_file():
            checkpoints.append(cand)
    inputs = [f for vid in videos for f in (wav_path(vid), video_path(vid))]
    if 's1_xiaoyu' in videos:
        inputs.append(video_path('s1_xiaoyu', panorama=True))
    sources = [*Path(__file__).parent.glob('*.py'), Path(phase1.__file__), ROOT / 'src/denoise/asd_gate.py']
    manifests = [ROOT / 'outputs/manifest' / v / 'segments.jsonl' for v in videos
                 if (ROOT / 'outputs/manifest' / v / 'segments.jsonl').is_file()]
    files = [*inputs, *checkpoints, *sources, *manifests]
    return dict(host=socket.gethostname(), command=shlex.join(sys.orig_argv), git_commit=get_git_commit(ROOT),
                output=str(out), seed=SEED, physical_gpus=tuple(gpus),
                sha256={str(p): phase1.digest(p) for p in files},
                config=dict(stride=scan.STRIDE, face_batch=scan.FACE_BATCH, visual_workers=scan.VISUAL_WORKERS,
                            asd_overlap=True, asd_stabilize_crops=True, asd_halo_frames=scan.ASD_HALO_FRAMES,
                            ced_batch=scan.CED_BATCH, diarizen_batch=scan.DIAR_BATCH, gate=scan.GATE,
                            backtrack_gate=scan.BACKTRACK_GATE,
                            context_samples=pool.CONTEXT, window_samples=pool.WINDOW, overlap_samples=pool.OVERLAP,
                            flow_steps=pool.FLOW_STEPS, batch=pool.BATCH, workers=pool.WORKERS,
                            speed=pool.SPEED, sample_rate=SR, fps=FPS))


def markdown(report):
    t, total = report['seconds'], report['duration_sec']
    pg = tuple(report.get('physical_gpus', GPUS))
    gpu_label = f'物理 GPU {pg[0]}–{pg[-1]}' if pg == tuple(range(pg[0], pg[-1] + 1)) else f'物理 GPU {",".join(map(str, pg))}'
    title_prefix = {4: '四卡', 8: '八卡'}.get(len(pg), f'{len(pg)}卡')
    lines = [f'# {title_prefix}直播清洗实测', '',
             f"{report['host']} · {gpu_label} · {len(report['tracks'])} 条 · {total:.3f} s · {report['segments']} 段。"
             f"保留 {report['kept']} 段，训练标记通过 {report['training']} 段，试听 {sum(report['spots'].values())} 段。", '',
             '## 墙钟时间', '']
    keep_routes = tuple(k for k in KEEP if k in t)
    all_routes = tuple(k for k in ROUTES if k in next(iter(report['routes'].values())))
    stages = [('稳态计算', 'steady_compute'), ('含冷启动至整轨落盘校验', 'through_stitch'),
              ('全流程含质检、抽检与历史校验', 'end_to_end'), ('切片', 'segment'),
              ('Stage 0 加载与预热', 'scan_cold'), ('Stage 0 并发扫描', 'scan_active'),
              ('视觉含右侧双窗', 'visual'), ('音频并发', 'audio'), ('CED', 'ced'), ('SenseVoice', 'sense'),
              ('DiariZen', 'diarizen'), ('合并逐帧缓存', 'merge'), ('路由', 'route'),
              ('Stage 2 加载与预热', 'stage2_cold'), ('Stage 2 并发含写盘', 'stage2_active'),
              *((k.split('_')[0], k) for k in keep_routes)]
    if 'refine_active' in t:
        stages += [('Stage 2b 去噪重算ASD与回溯门控', 'refine_active'),
                   ('Stage 2c CAM++ 声纹核验过滤', 'verify_speaker')]
    stages += [('切片写盘回读并集', 'clip_write_verify'),
               ('整轨拼接写盘回读', 'stitch'), ('全量质检', 'audit'), ('试听包', 'pack'), ('历史校验', 'history')]
    phase1.table(lines, ['阶段', '实测秒'], [(name, f'{t[key]:.3f}') for name, key in stages])
    lines += ['稳态按切片、预热后并发扫描、路由和去除独占写盘时间的并发去噪计，含输入解码与在线特征缓存。'
              '同一阶段并行项不可相加。全流程从入口启动计至校验和产物摘要完成，含模型加载及进程退出，不计报告自身序列化。', '',
              '同类负载线性外推，按本次稳态速度和整轨落盘开销估算，冷启动固定一次。质检和历史回放不计入清洗外推。', '']
    phase1.table(lines, ['输入', '稳态计算 s', '含冷启动至整轨落盘 s'],
                 [(key, f"{v['steady']:.2f}", f"{v['through_stitch']:.2f}") for key, v in report['projections'].items()])
    lines += ['## 调度与分流', '', 'S3FD 步长 3、B64、每卡 4 进程。CED B32，DiariZen B8。'
              'R1 B8、每卡 4 进程，R2 Euler 15 步、B8、每卡 3 进程，尾批按实际窗口数。'
              'R3 依次执行 TF-GridNet、AV-MossFormer2 TSE、MossFormer2 SR。R0 在 CPU 并行门控。', '']
    phase1.table(lines, ['路由', '预计卡秒', '物理 GPU', '实际进程数'],
                 [(k, f"{v:.2f}", str(report['cards'][k]), sum(r['kind'] == k for r in report['workers']))
                  for k, v in report['card_seconds'].items()])
    lines += ['单元格为段数（段数占比）和秒数（时长占比）。', '']
    phase1.table(lines, ['视频', *[r.split('_')[0] for r in keep_routes], '无口型丢弃', '歌唱/BGM 丢弃'],
                 [[vid] + [f"{d[k]['count']} ({d[k]['count_share']:.1%}) · {d[k]['duration_sec']:.3f} ({d[k]['duration_share']:.1%})"
                           for k in all_routes] for vid, d in report['routes'].items()])
    lines += ['每 3 帧实际检测一次，多脸计数只计检测帧，目标窗取最大脸。右窗连续可见至少 5 帧计为稳定，'
              '重叠为目标与任一稳定右窗同时可见且分数均大于 0.5 的帧占比。', '']
    phase1.table(lines, ['视频', '目标多脸检测帧', '多人房段', '48 kHz 样本/声道', '时长差 ms', '丢弃区非零样本'],
                 [(vid, v['multi_face_frames'], v['multi_room_segments'], v['samples'], v['duration_diff_ms'],
                   v['drop_nonzero_samples']) for vid, v in report['tracks'].items()])
    history = report.get('history')
    if history:
        lines += ['## 历史 165 段离线校验', '',
                  '仅使用五条源视频冻结清单的原始边界、CED 和 SenseVoice。按原区间计算 DiariZen 并聚合覆盖该区间的 ASD 帧。'
                  'B1/B2/B4 为有效说话，B3/B5 为应拦截。桶标签是历史代理标签，无法逐段确认目标人是否真的说话。'
                  f"保留/丢弃一致 {history['correct']}/{history['total']}（{history['accuracy']:.2%}）。", '']
        labels = {'speech': 'B1/B2/B4 误杀', 'bgm': 'B3/B5 拦截'}
        phase1.table(lines, ['桶', '总段', '丢弃', '丢弃率'],
                     [(labels.get(key, key), g['total'], g['dropped'], '—' if g['rate'] is None else f"{g['rate']:.2%}")
                      for key, g in history['groups'].items()])
    if report.get('quality'):
        lines += ['## 全量保留段质检', '',
                  '各段等权。CED 采用 4 秒窗、2 秒步长，降幅为原始减清洗。PQ、PC 来自 Audiobox。'
                  '原始与清洗分别将所有可见且分数大于 0.5 的帧能量中位数校准至 −24 dBFS。'
                  '漏音和误删以全部帧为分母。', '']
        phase1.table(lines, ['路由', '段数', '音频', 'CED music', 'PQ', 'PC', 'cal_non_lip_leak', 'cal_lip_drop', '音乐降幅'],
                     [[key, q['count'], mode] + [f'{q[mode][m]:.5f}' for m in METRICS] +
                      [f"{q['ced_music_reduction']:.5f}" if mode == 'clean' else '—']
                      for key, q in report['quality'].items() for mode in ('raw', 'clean')])
    if 'alerts' in report:
        al = report['alerts']
        lines += ['## 独立反作弊质检与异常告警', '',
                  f"独立检查 {al['total_checked']} 段保留输出：触发告警 **{al['alerted_segments']} 段**，"
                  f"句首丢字段数 **{al['onset_del_segments']}**，CAM++ 静音非主播语音岛 **{al['total_muted_islands']} 个**，"
                  f"清洗后最低/中位主播声纹余弦相似度 `{al['min_post_speaker_sim']}` / `{al['median_post_speaker_sim']}`。", '']
        if al['alert_counts']:
            phase1.table(lines, ['告警类型', '段数'], sorted(al['alert_counts'].items()))
        if al['worst_segments']:
            phase1.table(
                lines,
                ['片段', '路由', '告警', '句首丢字', '最低声纹', '静音岛', 'CED音乐', 'clean转写'],
                [[w['segment_id'], w['route'].split('_')[0], ','.join(w['alerts']),
                  f"{w['onset_del_chars']} ({w['onset_del_text']})" if w['onset_del_chars'] else '0',
                  '—' if w['post_min_sim'] is None else f"{w['post_min_sim']:.3f}",
                  w['muted_islands'], f"{w['ced_music']:.3f}", (w['sv_clean_text'] or '')[:24]]
                 for w in al['worst_segments']],
            )
    lines += ['## 抽检与复现', '', ' · '.join(f"{k} {report['spots'].get(k, 0)} 段" for k in all_routes), '',
              '试听索引为 `spotcheck_pack/manifest.jsonl`。视频为同步无声目标窗，配套原声与路由结果为无损 FLAC。'
              'R0 保存原始双声道门控结果，其他保留段为单声道，拼接时复制至双声道。各去噪段前后各取至多 0.5 秒上下文，裁回后门控。', '',
              f"提交 `{report['git_commit']}`，随机种子 {SEED}。代码、输入与权重 SHA-256 和进程时间见 JSON 报告。", '',
              f"执行 `{report['command']}`。复跑请指定新的 `--run-name`。", '']
    return '\n'.join(lines)


def run(out, gpus=GPUS, videos=VIDEOS, *, low_vram=False):
    videos = tuple(videos)
    out.mkdir(parents=True, exist_ok=False)
    work = out / 'work'
    work.mkdir()
    times = {}
    if low_vram:
        os.environ.setdefault('ALL5_BATCH_SIZE', '4')
    vis_w = int(os.environ.get('ALL5_VISUAL_WORKERS', '1' if low_vram else str(scan.VISUAL_WORKERS)))
    groups = scan.visual_jobs(videos, gpus=gpus, workers_per_gpu=vis_w)
    visual_jobs = [('visual', gpus[i % len(gpus)], group) for i, group in enumerate(groups)]
    print(f'{out}: videos={videos}, GPUs={gpus}, low_vram={low_vram}. Starting Stage 0a (Visual Light-ASD first).', flush=True)
    with ExitStack() as stack:
        phase_v, _, times['visual_wall'] = run_phase(stack, out, visual_jobs, gpus=gpus)
        start = monotonic()
        scan.merge_visual(groups, out)
        times['merge'] = monotonic() - start

        # Segment timeline from full-video Light-ASD activity (dedicated multi-face state machine when co-host panes exist).
        start = monotonic()
        rows = []
        for vid in videos:
            cache = scan.load_cache(out, vid)
            total_s = int(cache['reference_samples'].item())
            if cohost_panes(cache):
                rows.extend(split_timeline_from_multiface_asd(
                    cache, total_s, vid,
                    high_score=scan.GATE['high_score'], low_score=scan.GATE['low_score'],
                    collar_frames=scan.GATE['collar_frames'], min_seed_frames=scan.GATE['min_seed_frames'],
                ))
            else:
                rows.extend(split_timeline_from_asd(
                    cache['visible'], cache['scores'], total_s, vid,
                    high_score=scan.GATE['high_score'], low_score=scan.GATE['low_score'],
                    collar_frames=scan.GATE['collar_frames'], min_seed_frames=scan.GATE['min_seed_frames'],
                ))
        for ordinal, row in enumerate(rows, 1):
            row['ordinal'] = ordinal
        times['segment'] = monotonic() - start
        duration = sum(r['end_sample'] - r['start_sample'] for r in rows) / SR
        active_rows = [r for r in rows if r['is_visual_active']]
        active_dur = sum(r['end_sample'] - r['start_sample'] for r in active_rows) / SR
        print(
            f'{out}: {duration:.3f} s -> {len(rows)} segments ({len(active_rows)} visual-active, '
            f'{active_dur:.1f} s / {active_dur / max(1e-6, duration):.1%}). Starting Stage 0b (Audio scan).',
            flush=True,
        )

        if active_rows:
            audio_jobs = [
                ('ced', gpus[0], active_rows),
                ('sense', gpus[min(1, len(gpus) - 1)], active_rows),
                ('diarizen', gpus[min(2, len(gpus) - 1)], active_rows),
            ]
            phase_a, resident, times['audio_wall'] = run_phase(stack, out, audio_jobs, gpus=gpus)
            features = [r['result'] for r in phase_a]
            # Split >14 s active runs at sharp CED speech <-> music-only cliffs so speech never hides in R4.
            caches_0 = {vid: scan.load_cache(out, vid) for vid in videos}
            rows, unchanged_map, rescan_rows = split_ced_scene_transitions(rows, features[0], caches_0)
            if rescan_rows:
                t_rescan = monotonic()
                phase1.save(work / 'split_rows.json', rescan_rows)
                for key in ('ced', 'sense', 'diarizen'):
                    resident[key].send('rescan_split')
                split_recs = [resident[key].receive('rescan_split') for key in ('ced', 'sense', 'diarizen')]
                merged_features = []
                for old_feat, srec in zip(features, split_recs, strict=True):
                    remapped = {new_id: old_feat[old_id] for old_id, new_id in unchanged_map.items() if old_id in old_feat}
                    remapped.update(srec['result'])
                    merged_features.append(remapped)
                features = merged_features
                times['audio_wall'] += monotonic() - t_rescan
                print(f'CED scene-transition split: {len(rescan_rows) // 2} long segment(s) split and rescanned.', flush=True)
        else:
            phase_a, resident, times['audio_wall'], features = [], {}, 0., []
        times['scan_wall'] = times['visual_wall'] + times['audio_wall']

        start = monotonic()
        routed = combine(rows, out, features, videos=videos)
        times['route'] = monotonic() - start
        write_rows(out / 'stage0_routed.jsonl', routed)
        kept = [r for r in routed if r['route'] in KEEP]
        weights, cards = pool.allocation(routed, gpus=gpus)
        jobs = pool.worker_groups(kept, cards, max_workers_per_gpu=1 if low_vram else None)
        r0_rows = [r for r in kept if r['route'] == R0]
        print(Counter(r['route'] for r in routed), weights, cards, flush=True)
        if jobs or r0_rows:
            active_kinds = list(dict.fromkeys(job[0] for job in jobs))
            if len(gpus) >= len(active_kinds):
                phase_b, _, times['stage2_wall'] = run_phase(stack, out, jobs, r0_rows, gpus=gpus)
            else:
                phase_b, stage2_wall = [], 0.
                for wave_idx, route_kind in enumerate(active_kinds):
                    wave_jobs = [job for job in jobs if job[0] == route_kind]
                    wave_r0 = r0_rows if wave_idx == 0 else None
                    recs, _, wall = run_phase(stack, out, wave_jobs, wave_r0, gpus=gpus)
                    phase_b.extend(recs)
                    stage2_wall += wall
                if not active_kinds and r0_rows:
                    recs, _, stage2_wall = run_phase(stack, out, [], r0_rows, gpus=gpus)
                    phase_b.extend(recs)
                times['stage2_wall'] = stage2_wall
            completed_s2 = [entry for record in phase_b for entry in record['result']]
            assert sorted(r['segment_id'] for r in kept) == sorted(r['segment_id'] for r in completed_s2)
        else:
            phase_b, completed_s2, times['stage2_wall'] = [], [], 0.

        # Stage 2b: Re-score R1/R2/R3/R4 segments with Light-ASD on denoised audio + backtrack gating.
        r123 = [r for r in kept if r['route'] != R0]
        phase_refine = []
        refined_map = {}
        if r123:
            refine_gpus = gpus[:min(len(gpus), len(r123))]
            shards = [r123[i::len(refine_gpus)] for i in range(len(refine_gpus))]
            refine_jobs = [('refine_asd', gpu, shard) for gpu, shard in zip(refine_gpus, shards, strict=True) if shard]
            phase_refine, _, times['refine_wall'] = run_phase(stack, out, refine_jobs, gpus=gpus)
            for rec in phase_refine:
                for entry in rec['result']:
                    refined_map[entry['segment_id']] = entry
            assert set(refined_map) == {r['segment_id'] for r in r123}
        else:
            times['refine_wall'] = 0.

        # Clean up any segment that became completely silent after denoised-ASD gating.
        empty_after_refine = set()
        for r in r123:
            if not refined_map[r['segment_id']]['has_signal']:
                pool.clean_path(out, r).unlink(missing_ok=True)
                empty_after_refine.add(r['segment_id'])

        # Stage 2c: CAM++ verification on ALL kept segments (speech island filter + R4 singing anchor verification).
        verify_candidates = [r for r in kept if r['segment_id'] not in empty_after_refine]
        if verify_candidates and 'sense' in resident:
            phase1.save(work / 'verify_rows.json', verify_candidates)
            resident['sense'].send('verify_speaker')
            verify_rec = resident['sense'].receive('verify_speaker')
            speaker_map = verify_rec['result']
        else:
            verify_rec, speaker_map = None, {}

        # Build final_routed incorporating refined-ASD & CAM++ speaker/singing verification drops.
        final_routed = []
        for row in routed:
            cid = row['segment_id']
            updated = dict(row, stage0_route=row['route'], flags=list(row.get('flags') or []))
            if cid in refined_map:
                updated['asd_refine_fallback'] = refined_map[cid]['asd_refine_fallback']
                updated['asd_backtrack_added_frames'] = refined_map[cid]['asd_gate_backtrack_added_frames']
            if cid in empty_after_refine:
                updated['route'] = SINGING
                updated['content_type'] = 'drop'
                updated['keep_for_training'] = False
                if 'refined_asd_empty' not in updated['flags']:
                    updated['flags'].append('refined_asd_empty')
            elif cid in speaker_map:
                sp = speaker_map[cid]
                updated['campp_muted_islands'] = sp['muted_islands']
                updated['campp_cohost_muted_islands'] = sp.get('cohost_muted_islands', 0)
                updated['campp_sub_muted_spans'] = sp.get('sub_muted_spans') or []
                updated['campp_muted_ratio'] = sp['muted_ratio']
                updated['campp_post_min_sim'] = sp['post_min_sim']
                updated['campp_post_min_margin'] = sp.get('post_min_margin')
                if 'singing_verified_mode' in sp:
                    updated['singing_verified_mode'] = sp['singing_verified_mode']
                    updated['singing_speech_sim'] = sp.get('singing_speech_sim')
                    updated['singing_anchor_sim'] = sp.get('singing_anchor_sim')
                if sp['all_muted']:
                    updated['route'] = SINGING
                    updated['content_type'] = 'drop'
                    updated['keep_for_training'] = False
                    if row['route'] == R4:
                        updated['flags'] = [f for f in updated['flags'] if f != 'live_singing_vocal']
                        if 'singing_unverified_dropped' not in updated['flags']:
                            updated['flags'].append('singing_unverified_dropped')
                    elif 'speaker_mismatch_dropped' not in updated['flags']:
                        updated['flags'].append('speaker_mismatch_dropped')
                else:
                    if sp.get('cohost_muted_islands', 0) > 0:
                        if 'cohost_speaker_muted' not in updated['flags']:
                            updated['flags'].append('cohost_speaker_muted')
                        if row.get('multi_face_state') == 'solo_target' and 'cohost_overlap' not in updated['flags']:
                            updated['flags'].append('cohost_overlap')
                    elif (sp['muted_islands'] > 0 or sp.get('sub_muted_spans')) and 'campp_partial_mute' not in updated['flags']:
                        updated['flags'].append('campp_partial_mute')
            final_routed.append(updated)
        final_kept = [r for r in final_routed if r['route'] in KEEP]
        write_rows(work / 'clean_checks.jsonl', completed_s2)

        # Stage 2c-bis: Selective R2 -> USEF-TFGridNet -> MossFormer2 SR 48k background vocal separation
        # with SenseVoice + CAM++ anti-deletion guard (runs only on confirmed heavy-BGM multi-vocal R2 segments).
        if final_kept and 'sense' in resident:
            t_bgs = monotonic()
            phase1.save(work / 'bg_sep_plan_input.json', dict(rows=final_kept, speaker_map=speaker_map))
            resident['sense'].send('plan_bg_vocal_sep')
            bg_plan = resident['sense'].receive('plan_bg_vocal_sep')['result']
            bg_cands = bg_plan['candidates']
            if bg_cands:
                sep_gpu = gpus[0]
                run_phase(stack, out, [('bg_vocal_usef', sep_gpu, bg_cands)], gpus=gpus)
                run_phase(stack, out, [('bg_vocal_sr', sep_gpu, bg_cands)], gpus=gpus)
                gate_recs, _, _ = run_phase(stack, out, [('bg_vocal_gate', sep_gpu, bg_cands)], gpus=gpus)
                gate_info_map = {e['segment_id']: e for rec in gate_recs for e in rec['result']}
                phase1.save(work / 'bg_sep_commit_input.json', dict(candidates=bg_cands, fine_before=bg_plan['fine_before']))
                resident['sense'].send('commit_bg_vocal_sep')
                bg_commit = resident['sense'].receive('commit_bg_vocal_sep')['result']
                accepted_ids = [cid for cid, d in bg_commit['decisions'].items() if d.get('accepted')]
                for cid, sp_upd in bg_commit['updated_speakers'].items():
                    speaker_map[cid] = sp_upd
                acc_set = set(accepted_ids)
                for row in final_routed:
                    cid = row['segment_id']
                    if cid in bg_commit['decisions']:
                        row['bg_vocal_sep'] = bg_commit['decisions'][cid]
                    if cid in acc_set:
                        sp = speaker_map[cid]
                        row['campp_muted_islands'] = sp['muted_islands']
                        row['campp_sub_muted_spans'] = sp.get('sub_muted_spans') or []
                        row['campp_muted_ratio'] = sp['muted_ratio']
                        row['campp_post_min_sim'] = sp['post_min_sim']
                        if cid in gate_info_map:
                            row['asd_refine_fallback'] = gate_info_map[cid]['asd_refine_fallback']
                            row['asd_backtrack_added_frames'] = gate_info_map[cid]['asd_gate_backtrack_added_frames']
                            row['bg_vocal_sep_rms_scale'] = gate_info_map[cid]['rms_scale']
                        if 'bg_vocal_separated' not in row['flags']:
                            row['flags'].append('bg_vocal_separated')
                print(
                    f"Stage 2c-bis background-vocal sep ({monotonic() - t_bgs:.1f} s): "
                    f"accepted {len(accepted_ids)}/{len(bg_cands)} ({accepted_ids}); "
                    f"details={bg_commit['decisions']}",
                    flush=True,
                )

        # Stage 2d: Closed-loop SenseVoice+CAM++ boundary truncation audit & safe auto-repair BEFORE stitching!
        if final_kept and 'sense' in resident:
            phase1.save(work / 'audit_rows.json', final_kept)
            resident['sense'].send('audit_repair_asr')
            audit_asr_rec = resident['sense'].receive('audit_repair_asr')
            asr_map = audit_asr_rec['result']
            repaired_ids = [cid for cid, rec in asr_map.items() if rec.get('truncation_repaired')]
            if repaired_ids:
                rep_set = set(repaired_ids)
                for row in final_routed:
                    if row['segment_id'] in rep_set and 'truncation_auto_repaired' not in row['flags']:
                        row['flags'].append('truncation_auto_repaired')
                print(f'Stage 2d auto-repaired boundary truncation on {len(repaired_ids)} segment(s): {repaired_ids}', flush=True)
        else:
            audit_asr_rec, asr_map = None, {}
        write_rows(out / 'final_routed.jsonl', final_routed)

        start = monotonic()
        tracks = stitch(out, final_routed, videos=videos)
        times['stitch'] = monotonic() - start
        times['through_stitch'] = monotonic() - PROCESS_START
        print(f"Stitched and reloaded {len(videos)} track(s) in {times['through_stitch']:.3f} s. Starting independent audit.", flush=True)

        # Independent CED+Audiobox audit on the final (post-Stage2d) clean segments, reusing asr_map.
        start = monotonic()
        if final_kept and 'ced' in resident and 'sense' in resident:
            phase1.save(work / 'audit_rows.json', final_kept)
            resident['ced'].send('audit')
            audit_model = resident['ced'].receive('audit')
            calibration, audit = scan.audit_frames(final_kept, out, audit_model['result'])
            for entry in audit:
                cid = entry['segment_id']
                entry['asr'] = asr_map[cid]
                entry['speaker'] = speaker_map.get(cid, {})
                entry['alerts'] = verify.evaluate_audit_alerts(entry)
                verdict = verify.classify_segment_quality(next(r for r in final_kept if r['segment_id'] == cid), entry)
                entry['training_tier'] = verdict['training_tier']
                entry['hard_issues'] = verdict['hard_issues']
        else:
            audit_model, calibration, audit = None, {}, []
        write_rows(out / 'quality_audit.jsonl', audit)
        verify.write_training_manifest(out)
        times['audit'] = monotonic() - start
        start = monotonic()
        spots = make_pack(out, final_routed, audit, gpus=gpus)
        make_full_media(out, videos, gpus=gpus)
        times['pack'] = monotonic() - start
        start = monotonic()
        if (
            set(VIDEOS).issubset(videos)
            and 'diarizen' in resident
            and all((ROOT / 'outputs/manifest' / v / 'segments.jsonl').is_file() for v in VIDEOS)
        ):
            historical = history_rows()
            phase1.save(work / 'history_rows.json', historical)
            resident['diarizen'].send('history')
            history_model = resident['diarizen'].receive('history')
            replay = combine(historical, out, [history_model['result']], videos=VIDEOS)
            write_rows(work / 'history_routed.jsonl', replay)
            history = history_metrics(replay)
        else:
            history_model, history = None, None
        times['history'] = monotonic() - start
    for vid, track in tracks.items():
        subset = [r for r in final_routed if r['video_id'] == vid]
        track.update(multi_face_frames=sum(r['multi_face_frames'] for r in subset),
                     multi_room_segments=sum(r['room_face_count'] >= 2 for r in subset))
    timing(phase_a, phase_b, times, phase_refine=phase_refine, verify_rec=verify_rec, phase_v=phase_v)
    steady = times['steady_compute']
    cold = times['scan_cold'] + times['stage2_cold'] + times['refine_cold']
    projections = {f'{hours} h': dict(steady=steady * hours * 3600 / duration,
                                      through_stitch=cold + (times['through_stitch'] - cold) * hours * 3600 / duration)
                   for hours in (1, 10)}
    workers = [{k: v for k, v in record.items() if k != 'result'}
               for record in [*phase_v, *phase_a, *phase_b, *phase_refine, verify_rec, audit_model, audit_asr_rec, history_model]
               if record is not None]
    alerts = summarize_alerts(audit)
    report = dict(provenance(out, gpus, videos=videos), duration_sec=duration, segments=len(rows), kept=len(final_kept), workers=workers,
                  training=sum(r['keep_for_training'] for r in final_kept), routes=distribution(final_routed, videos=videos),
                  stage0_routes=distribution(routed, videos=videos), tracks=tracks,
                  card_seconds=weights, cards=cards, quality=summarize_audit(audit), alerts=alerts,
                  calibration=calibration, history=history, projections=projections, spots=spots, seconds=times,
                  completed_utc=datetime.now(timezone.utc).isoformat())
    times['end_to_end'] = monotonic() - PROCESS_START
    phase1.save(out / 'pipeline_report.json', report)
    (out / 'pipeline_report.md').write_text(markdown(report), encoding='utf-8')
    from .build_spotcheck_page import build_spotcheck_page
    page = build_spotcheck_page(out)
    assert page.is_file() and page.stat().st_size > 0, page
    print(f"Finished in {times['end_to_end']:.3f} s. See {out / 'pipeline_report.md'} and {page}", flush=True)


if __name__ == '__main__':
    if 'ALL5_JOB' in os.environ:
        worker(Path(os.environ['ALL5_JOB']))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--run-name', type=identifier, default='all5')
        parser.add_argument('--output-root', type=Path, default=phase1.OUT, help='Output root directory (default: outputs/pipeline or $DENOISE_OUT_DIR)')
        parser.add_argument('--gpus', default=MASK, help='Comma-separated physical GPUs, e.g. 0,1,2,3 or 0,1,2,3,4,5,6,7')
        parser.add_argument('--videos', default=','.join(VIDEOS), help='Comma-separated video IDs, e.g. s5_sing')
        parser.add_argument('--low-vram', action='store_true', help='1 worker/GPU and batch=4 (<=5 GB/GPU) for shared GPU servers')
        args = parser.parse_args()
        gpus = parse_gpus(args.gpus)
        videos = parse_videos(args.videos)
        expected_mask = ','.join(map(str, gpus))
        if os.environ.setdefault('CUDA_VISIBLE_DEVICES', expected_mask) != expected_mask:
            raise RuntimeError(f'Expected CUDA_VISIBLE_DEVICES={expected_mask}')
        run(args.output_root / args.run_name, gpus=gpus, videos=videos, low_vram=args.low_vram)
