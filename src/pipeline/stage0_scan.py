"""Resident visual and audio scanners. Model imports stay inside their isolated environments."""
import json
import math
import os
import subprocess
import sys

import numpy as np

from scripts.cigai77 import bench_phase1 as phase1
from src.denoise.asd_gate import (
    _frame_masks,
    apply_asd_soft_gate,
    DEFAULT_MIN_SEED_FRAMES,
    stabilize_crops,
)
from src.denoise.contract import EVAL_16K_SR, resample_audio, validate_waveform
from src.denoise.runners import av_tse_runner as av
from src.eval import eval_video_asd as asd
from .segmenter import FPS, FRAME, SR, VIDEOS, cohost_max_scores, cohost_panes, read_span, video_path, wav_path

STRIDE, FACE_BATCH, VISUAL_WORKERS = 3, 64, 4
CED_BATCH, DIAR_BATCH = 32, 8
# Preserve the alignment of every 1..6 second Light-ASD context across jobs.
BLOCK_FRAMES = math.lcm(*asd.CONTEXT_SECONDS) * FPS
ASD_HALO_FRAMES = max(asd.CONTEXT_SECONDS) * FPS
PANES = {'target': None, 'upper': (320, 256, 320, 0), 'lower': (320, 256, 320, 256)}
GATE = dict(high_score=0.5, low_score=-0.25, min_seed_frames=DEFAULT_MIN_SEED_FRAMES,
            collar_frames=6, fade_ms=80.0, floor_db=None)
BACKTRACK_GATE = dict(GATE, backtrack_max_frames=30, backtrack_right_max_frames=25,
                      backtrack_floor_db=-50.0, backtrack_drop_db=18.0,
                      backtrack_score_guard=-1.5, backtrack_margin_frames=2)
BG_SINGING_BACKTRACK_GATE = dict(GATE, backtrack_max_frames=20, backtrack_right_max_frames=12,
                                 backtrack_floor_db=-50.0, backtrack_drop_db=18.0,
                                 backtrack_score_guard=-0.8, backtrack_margin_frames=2)
MULTI_FACE_SOLO_GATE = dict(GATE, backtrack_max_frames=15, backtrack_right_max_frames=10,
                            backtrack_floor_db=-50.0, backtrack_drop_db=18.0,
                            backtrack_score_guard=-0.5, backtrack_margin_frames=2)
MULTI_FACE_OVERLAP_GATE = dict(GATE, collar_frames=4, backtrack_max_frames=0, backtrack_right_max_frames=0)


def video_info(path):
    stream, = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=width,height,r_frame_rate,nb_frames,start_time', '-of', 'json', str(path)]))['streams']
    assert stream['r_frame_rate'] == f'{FPS}/1' and float(stream['start_time']) == 0, (path, stream)
    return stream['width'], stream['height'], int(stream['nb_frames'])


def visual_jobs(rows_or_videos, *, gpus=phase1.GPUS, workers_per_gpu=VISUAL_WORKERS):
    import soundfile as sf

    tasks = []
    if rows_or_videos and isinstance(rows_or_videos[0], str):
        videos = tuple(dict.fromkeys(rows_or_videos))
        sample_counts = {vid: sf.info(wav_path(vid)).frames for vid in videos}
    else:
        videos = tuple(dict.fromkeys(row['video_id'] for row in rows_or_videos))
        sample_counts = {vid: next(row['total_samples'] for row in rows_or_videos if row['video_id'] == vid)
                         for vid in videos}
    for vid in videos:
        samples = sample_counts[vid]
        for pane in PANES if vid == 's1_xiaoyu' else ['target']:
            path = video_path(vid, panorama=pane != 'target')
            width, height, count = video_info(path)
            assert count == math.ceil(samples / FRAME), (path, count, samples)
            if pane != 'target':
                assert (width, height) == (640, 512), (path, width, height)
                width, height = PANES[pane][:2]
            for start in range(0, count, BLOCK_FRAMES):
                tasks.append(dict(video_id=vid, pane=pane, start=start, end=min(count, start + BLOCK_FRAMES),
                                  count=count, samples=samples, width=width, height=height,
                                  name=f'{vid}_{pane}_{start}'))
    n_groups = min(len(tasks), max(1, workers_per_gpu) * len(gpus))
    groups = [[] for _ in range(n_groups)]
    loads = [0] * len(groups)

    def cost(t):
        return (t['end'] - t['start']) * t['width'] * t['height']

    for task in sorted(tasks, key=cost, reverse=True):
        index = int(np.argmin(loads))
        groups[index].append(task)
        loads[index] += cost(task)
    assert all(groups), loads
    return groups


def load_visual():
    import cv2
    import torch
    from clearvoice.models.av_mossformer2_tse.faceDetector.s3fd import S3FDNet

    sys.path.insert(0, str(asd.REPOS / 'Light-ASD'))
    from loss import lossAV, lossV
    from model.Model import ASD_Model

    cv2.setNumThreads(1)
    detector = S3FDNet(device='cuda:0')
    detector.load_state_dict(torch.load(av.WEIGHTS / 'sfd_face.pth', map_location='cpu', weights_only=True))
    detector.eval().cuda()
    detector.detect.conf_thresh = av.FACE_CONFIDENCE
    net = torch.nn.ModuleDict({'model': ASD_Model(), 'lossAV': lossAV(), 'lossV': lossV()})
    net.load_state_dict(torch.load(av.WEIGHTS / 'light_asd.model', map_location='cpu', weights_only=True))
    return detector, net.eval().cuda()


def main_face(faces, context):
    if len(faces) == 0:
        return None
    sizes = faces[:, 2:4] - faces[:, :2]
    assert np.isfinite(faces).all() and (sizes > 0).all(), (context, faces)
    left, top, right, bottom = faces[np.argmax(sizes.prod(axis=1)), :4]
    return (left + right) / 2, (top + bottom) / 2, max(right - left, bottom - top) / 2


def detect(frames, detector, task, start):
    import torch
    from clearvoice.models.av_mossformer2_tse.faceDetector.s3fd import img_mean, nms_

    batch = np.stack(frames).transpose(0, 3, 1, 2).astype(np.float32) - img_mean
    predictions = detector(torch.from_numpy(batch[:, ::-1].copy()).cuda())[:, 1].cpu().numpy()
    assert len(predictions) == len(frames) and np.isfinite(predictions).all(), (task, start, predictions.shape)
    for i, candidates in enumerate(predictions):
        boxes = candidates[candidates[:, 0] > av.FACE_CONFIDENCE][:, [1, 2, 3, 4, 0]]
        if len(boxes):
            boxes[:, :4] *= [task['width'], task['height']] * 2
            boxes = boxes[nms_(boxes, 0.1)]
        yield main_face(boxes, (task['name'], start + i * STRIDE)), len(boxes)


def decode_crops(task, detector):
    import cv2

    path = video_path(task['video_id'], panorama=task['pane'] != 'target')
    pane = PANES[task['pane']]
    width, height = task['width'], task['height']
    # Include smoothing and interpolation context from the adjacent block.
    halo = (math.ceil((av.SMOOTH_FRAMES // 2) / STRIDE) + 1) * STRIDE
    first, last = max(0, task['start'] - halo), min(task['count'], task['end'] + halo)
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-threads', '2', '-ss', str(first / FPS),
           '-i', str(path), '-map', '0:v:0', '-frames:v', str(last - first), '-filter_threads', '1']
    if pane:
        cmd.extend(['-vf', 'crop=' + ':'.join(map(str, pane))])
    cmd.extend(['-threads', '1', '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-'])
    gray, boxes, counts, batch = [], [], [], []
    face_batch = int(os.environ.get('ALL5_FACE_BATCH', FACE_BATCH))
    indices = np.arange(0, last - first, STRIDE)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as process:
        for i in range(last - first):
            data = process.stdout.read(height * width * 3)
            if len(data) != height * width * 3:
                raise ValueError(f'{path}: frame {first + i}/{last}, got {len(data)} bytes')
            image = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
            gray.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            if i % STRIDE == 0:
                batch.append(image)
                if len(batch) == face_batch or i == indices[-1]:
                    for box, count in detect(batch, detector, task, first + len(boxes) * STRIDE):
                        boxes.append(box)
                        counts.append(count)
                    batch.clear()
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, cmd)
    crops, visible = av.crop_faces(gray, phase1.interpolate_boxes(len(gray), indices, boxes))
    assert np.array_equal(visible[indices], np.asarray(counts) > 0), task
    multi = np.zeros(len(gray), dtype=bool)
    multi[indices] = np.asarray(counts) > 1  # Count only actual S3FD observations.
    span = slice(task['start'] - first, task['end'] - first)
    return crops[span], visible[span], multi[span]


def load_light_asd():
    import torch

    sys.path.insert(0, str(asd.REPOS / 'Light-ASD'))
    from loss import lossAV, lossV
    from model.Model import ASD_Model

    net = torch.nn.ModuleDict({'model': ASD_Model(), 'lossAV': lossAV(), 'lossV': lossV()})
    net.load_state_dict(torch.load(av.WEIGHTS / 'light_asd.model', map_location='cpu', weights_only=True))
    return net.eval().cuda()


def scan_visual(models, tasks, work):
    detector, net = models
    for task in tasks:
        start, end = task['start'], task['end']
        asd_first = max(0, start - ASD_HALO_FRAMES)
        asd_last = min(task['count'], end + ASD_HALO_FRAMES)
        halo_task = dict(task, start=asd_first, end=asd_last)
        crops_h, visible_h, multi_h = decode_crops(halo_task, detector)
        raw_h = read_span(wav_path(task['video_id']), asd_first * FRAME, min(asd_last * FRAME, task['samples']), 2)
        scores_h = phase1.visual_scores(net, raw_h.mean(axis=1), stabilize_crops(crops_h), overlap=True)
        core = slice(start - asd_first, end - asd_first)
        crops, visible, multi, scores = crops_h[core], visible_h[core], multi_h[core], scores_h[core]
        assert crops.shape == (end - start, av.FACE_SIZE, av.FACE_SIZE) and crops.dtype == np.uint8, task
        assert visible.shape == scores.shape == multi.shape == (end - start,) and np.isfinite(scores).all(), task
        np.savez(work / (task['name'] + '.npz'), visible=visible, scores=scores, multi=multi)
        if task['pane'] == 'target':
            np.save(work / (task['name'] + '.npy'), crops, allow_pickle=False)
    return [task['name'] for task in tasks]


def refine_visual_and_gate(net, rows, out, *, crops_dir=None, cache_root=None):
    """Re-score kept R1/R2/R3 segments with Light-ASD on denoised audio, then apply backtrack gating."""
    import soundfile as sf
    from time import monotonic
    from . import stage2_denoise_pool as pool

    crops_root = crops_dir if crops_dir is not None else out / 'work'
    asd_root = cache_root if cache_root is not None else out
    cache = {}
    refined_dir = out / 'work' / 'refined_asd'
    refined_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for row in rows:
        vid, cid = row['video_id'], row['segment_id']
        if vid not in cache:
            cache[vid] = load_cache(asd_root, vid)
        ctx_lo, ctx_hi = pool.context_bounds(row)
        ungated_path = pool.ungated_path(out, row)
        ungated_ctx = read_span(ungated_path, 0, ctx_hi - ctx_lo, 1)[:, 0]

        total_frames = len(cache[vid]['visible'])
        seg_first = row['start_sample'] // FRAME
        seg_last = math.ceil(row['end_sample'] / FRAME)
        a_first = max(0, math.ceil(ctx_lo / FRAME))
        a_last = total_frames if ctx_hi == row['total_samples'] else min(total_frames, ctx_hi // FRAME)
        assert 0 <= a_first <= seg_first < seg_last <= a_last <= total_frames, (cid, a_first, seg_first, seg_last, a_last)

        s0 = a_first * FRAME - ctx_lo
        s1 = min(ctx_hi, a_last * FRAME) - ctx_lo
        audio_slice = ungated_ctx[s0:s1]
        assert 0 <= (a_last - a_first) * FRAME - len(audio_slice) < FRAME, (cid, len(audio_slice), a_first, a_last)

        crops_h = pool.target_crops(crops_root, vid, a_first, a_last)
        denoised_h = phase1.visual_scores(net, audio_slice, stabilize_crops(crops_h), overlap=True)
        denoised_scores = denoised_h[seg_first - a_first:seg_last - a_first]

        span = frame_slice(row)
        visible = cache[vid]['visible'][span]
        raw_scores = cache[vid]['scores'][span]
        cohost_sc = cohost_max_scores(cache[vid], span)
        assert denoised_scores.shape == raw_scores.shape == visible.shape, (cid, denoised_scores.shape, raw_scores.shape)

        is_mf_overlap = cohost_sc is not None and (row.get('route') == 'R3_AV_OVERLAP' or row.get('multi_face_state') == 'overlap')
        _, _, valid_den = _frame_masks(visible, denoised_scores, GATE['high_score'], GATE['low_score'],
                                       GATE['collar_frames'], GATE['min_seed_frames'])
        fallback = (not is_mf_overlap) and (not valid_den.any()) and row['valid_seed_frame_count'] >= GATE['min_seed_frames']
        gate_scores = np.maximum(raw_scores, denoised_scores) if fallback else denoised_scores

        seg_audio = ungated_ctx[row['start_sample'] - ctx_lo:row['end_sample'] - ctx_lo]
        length = row['end_sample'] - row['start_sample']
        assert seg_audio.dtype == np.float32 and len(seg_audio) == length and np.isfinite(seg_audio).all(), cid
        has_bg_vocal_risk = (
            cohost_sc is None
            and row.get('route') in ('R1_STANDARD_SE', 'R2_HEAVY_BGM_FLOW')
            and int(row.get('diarizen_est_speakers') or 0) >= 2
            and float(row.get('ced_music') or 0.0) >= 0.25
        )
        gate_cfg = (
            MULTI_FACE_OVERLAP_GATE if is_mf_overlap
            else (MULTI_FACE_SOLO_GATE if cohost_sc is not None
                  else (BG_SINGING_BACKTRACK_GATE if has_bg_vocal_risk else BACKTRACK_GATE))
        )
        gated, info = apply_asd_soft_gate(seg_audio, SR, visible, gate_scores, cohost_scores=cohost_sc, **gate_cfg)
        assert validate_waveform(gated, SR, length / SR) == 0., (cid, gated.shape)

        np.savez(refined_dir / f'{cid}.npz', visible=visible, raw_scores=raw_scores,
                 denoised_scores=denoised_scores, gate_scores=gate_scores, fallback=np.bool_(fallback))

        path = pool.clean_path(out, row)
        t_write = monotonic()
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, gated, SR, subtype='PCM_16')
        saved = read_span(path, 0, length, 1)
        assert sf.info(path).frames == length and sf.info(path).subtype == 'PCM_16', path
        assert saved.size == gated.size, (path, saved.shape)
        results.append(dict(segment_id=cid, duration_diff_ms=0., samples=length, channels=1,
                            write_start=t_write, write_end=monotonic(),
                            asd_refine_fallback=bool(fallback), has_signal=bool(saved.any()), **info))
    return results


def merge_visual(groups, out):
    cache = out / 'light_asd'
    cache.mkdir()
    videos = tuple(dict.fromkeys(t['video_id'] for group in groups for t in group))
    for vid in videos:
        data = {}
        for pane in PANES if vid == 's1_xiaoyu' else ['target']:
            parts = sorted((t for group in groups for t in group if t['video_id'] == vid and t['pane'] == pane),
                           key=lambda t: t['start'])
            pos = 0
            arrays = {key: [] for key in ('visible', 'scores', 'multi')}
            for part in parts:
                assert part['start'] == pos, part
                with np.load(out / 'work' / (part['name'] + '.npz'), allow_pickle=False) as block:
                    for key in arrays:
                        assert block[key].shape == (part['end'] - pos,), (part, key)
                        arrays[key].append(block[key])
                pos = part['end']
            assert pos == parts[-1]['count'], parts[-1]
            prefix = '' if pane == 'target' else pane + '_'
            data.update({prefix + key: np.concatenate(values) for key, values in arrays.items()})
        np.savez(cache / f'{vid}.npz', **data, reference_samples=parts[-1]['samples'], fps=FPS)


def frame_slice(row):
    return slice(row['start_sample'] // FRAME, math.ceil(row['end_sample'] / FRAME))


def visual_features(row, cache):
    span = frame_slice(row)
    visible, scores = cache['visible'][span], cache['scores'][span]
    assert len(scores) == span.stop - span.start and np.isfinite(scores).all(), row['segment_id']
    opened, seed, valid = _frame_masks(visible, scores, GATE['high_score'], GATE['low_score'],
                                       GATE['collar_frames'], GATE['min_seed_frames'])
    guests = np.zeros_like(visible)
    count, diagnostics = 1, {}
    for pane in cohost_panes(cache):
        seen, values = cache[pane + '_visible'][span], cache[pane + '_scores'][span]
        assert seen.dtype == np.bool_ and seen.shape == values.shape == seed.shape and np.isfinite(values).all()
        stable = bool(np.lib.stride_tricks.sliding_window_view(seen, DEFAULT_MIN_SEED_FRAMES).all(1).any())
        count += int(stable)
        speaking = seen & (values > GATE['high_score'])
        diagnostics[pane + '_face_present_ratio'] = float(seen.mean())
        diagnostics[pane + '_lip_active_ratio'] = float(speaking.mean())
        if stable:
            guests |= speaking
    opened_vis = opened & visible
    return dict(face_present_ratio=float(visible.mean()), multi_face_frames=int(cache['multi'][span].sum()),
                room_face_count=count, visual_overlap_ratio=float((seed & guests).mean()),
                lip_active_ratio=float(seed.mean()), valid_seed_ratio=float(valid.mean()),
                valid_seed_frame_count=int(valid.sum()), asd_gate_open_ratio=float(opened.mean()),
                asd_score_mean=float(scores[visible].mean()) if visible.any() else 0.,
                opened_asd_score_mean=float(scores[opened_vis].mean()) if opened_vis.any() else 0., **diagnostics)


def load_cache(out, vid):
    with np.load(out / 'light_asd' / f'{vid}.npz', allow_pickle=False) as cache:
        assert cache['fps'].item() == FPS and len(cache['visible']) == math.ceil(cache['reference_samples'].item() / FRAME)
        return dict(cache)


def clip16(row, clean_path=None):
    start, end = row['start_sample'], row['end_sample']
    audio = (read_span(wav_path(row['video_id']), start, end, 2) if clean_path is None
             else read_span(clean_path, 0, end - start))
    result = resample_audio(audio.mean(axis=1), SR, EVAL_16K_SR)
    assert result.shape == (math.ceil((end - start) / 3),) and np.isfinite(result).all(), row['segment_id']
    return result


def load_sense():
    from funasr import AutoModel
    from src.eval.audio_metrics import MODELS

    model = AutoModel(model=str(MODELS / 'SenseVoiceSmall'), device='cuda:0', disable_update=True,
                      disable_pbar=True, disable_log=True)
    assert next(model.model.parameters()).is_cuda
    return model


def sense_scan(model, rows):
    from src.eval.eval_nvasr import parse_text

    result = {}
    for row in rows:
        cid = row['segment_id']
        pred, = model.generate(input=clip16(row), fs=EVAL_16K_SR, language='zh', use_itn=False, batch_size_s=0)
        assert isinstance(pred['text'], str), cid
        parsed = parse_text(cid, '', pred['text'])
        result[cid] = dict(sv_events=parsed['sv_events'], sv_has_bgm='BGM' in parsed['sv_events'],
                           sv_text=parsed['sv_clean_text'], sv_emotion=parsed['sv_emotion'])
    return result


def diar_scan(gpu, rows):
    from .osd import detect_overlap_diarizen

    result = {}
    videos = tuple(dict.fromkeys(row['video_id'] for row in rows))
    for vid in videos:
        subset = [row for row in rows if row['video_id'] == vid]
        if subset:
            for entry in detect_overlap_diarizen(wav_path(vid), subset, gpu=gpu, batch_size=DIAR_BATCH):
                cid = entry.pop('segment_id')
                result[cid] = {'diarizen_' + key: val for key, val in entry.items()}
    return result


def load_listeners():
    import inspect
    from src.eval.eval_activity import load_predictors

    # Share exactly the benchmark checkpoints and predictors across scan and audit.
    state = inspect.getclosurevars(inspect.unwrap(load_predictors())).nonlocals
    return {key: state[key] for key in ('ced', 'extractor', 'config', 'aesthetic')}


def ced_scan(models, waves):
    from src.eval.eval_activity import WINDOW, HOP, LABELS

    if not waves:
        return []
    windows = [
        np.pad(wave, (0, WINDOW - len(wave)))[None] if len(wave) < WINDOW
        else np.lib.stride_tricks.sliding_window_view(wave, WINDOW)[::HOP]
        for wave in waves
    ]
    inputs = np.concatenate(windows)
    config = models['config']
    outputs = []
    for start in range(0, len(inputs), CED_BATCH):
        batch = inputs[start:start + CED_BATCH]
        features = models['extractor'](batch.copy(), sampling_rate=EVAL_16K_SR, return_tensors='pt')
        scores = models['ced'](features.input_values.cuda()).logits.float().cpu().numpy()
        assert scores.shape == (len(batch), config.outputdim) and np.all((0 <= scores) & (scores <= 1)), start
        outputs.append(scores)
    groups = np.split(np.concatenate(outputs), np.cumsum(list(map(len, windows)))[:-1])
    results = []
    for group in groups:
        record = {}
        for name, label in LABELS.items():
            values = group[:, config.label2id[label]]
            record['ced_' + name] = float(values.mean())
            record['ced_' + name + '_max'] = float(values.max())
            if name in ('speech', 'music'):
                record['ced_' + name + '_windows'] = [round(float(v), 4) for v in values]
        results.append(record)
    return results


def audit_listeners(models, rows, out):
    import torch
    from .stage2_denoise_pool import clean_path

    waves = [clip16(row, clean_path(out, row)) for row in rows]
    clean = ced_scan(models, waves)
    result = {}
    for row, wave, scores in zip(rows, waves, clean, strict=True):
        cid = row['segment_id']
        pair = {
            'raw': {k: v for k, v in row.items() if k.startswith('ced_') and not k.endswith('_windows')},
            'clean': {k: v for k, v in scores.items() if not k.endswith('_windows')},
        }
        for key, audio in [('raw', clip16(row)), ('clean', wave)]:
            quality, = models['aesthetic'].forward([{'path': torch.from_numpy(audio)[None],
                                                     'sample_rate': EVAL_16K_SR}])
            pair[key].update({'ab_' + axis.lower(): float(value) for axis, value in quality.items()})
            assert all(math.isfinite(x) for x in pair[key].values()), (cid, key, pair[key])
        result[cid] = pair
    return result


def frame_energy(audio):
    # Same all-channel power and partial-frame denominator as eval_video_asd.frame_dbfs.
    power = np.mean(np.square(audio, dtype=np.float64), axis=1)
    starts = np.arange(0, len(power), FRAME)
    average = np.add.reduceat(power, starts) / np.minimum(FRAME, len(power) - starts)
    return 10 * np.log10(np.maximum(average, np.finfo(np.float64).tiny))


def audit_frames(rows, out, listeners):
    from .stage2_denoise_pool import clean_path

    if not rows:
        return {}, []
    frames = {'raw': {}, 'clean': {}}
    cache = {}
    for row in rows:
        vid, cid = row['video_id'], row['segment_id']
        if vid not in cache:
            cache[vid] = load_cache(out, vid)
        span = frame_slice(row)
        face = cache[vid]['visible'][span], cache[vid]['scores'][span]
        raw = read_span(wav_path(vid), row['start_sample'], row['end_sample'], 2)
        frames['raw'][cid] = (*face, frame_energy(raw))
        frames['clean'][cid] = (*face, asd.frame_dbfs(clean_path(out, row), len(raw)))
    calibrations = {}
    for key, data in frames.items():
        calibrations[key], metrics = phase1.calibrated(data)
        for cid, values in metrics.items():
            listeners[cid][key].update({name: values[name] for name in (
                'cal_non_lip_leak', 'cal_lip_drop', 'non_lip_audio_leak_ratio', 'lip_active_audio_drop_ratio')})
    records = []
    for row in rows:
        cid = row['segment_id']
        pair = listeners[cid]
        records.append(dict(segment_id=cid, video_id=row['video_id'], route=row['route'],
                            duration_sec=row['duration_sec'], duration_diff_ms=0.,
                            ced_music_reduction=pair['raw']['ced_music'] - pair['clean']['ced_music'], **pair))
    return calibrations, records
