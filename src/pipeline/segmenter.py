"""Sample-exact segmentation on the 25 fps clock, independent of any manifest."""
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from src.denoise.asd_gate import (
    DEFAULT_COLLAR_FRAMES,
    DEFAULT_HIGH_SCORE,
    DEFAULT_LOW_SCORE,
    DEFAULT_MIN_SEED_FRAMES,
    _frame_masks,
    _true_runs,
)
from src.denoise.contract import CANONICAL_SR as SR

ROOT = Path(__file__).resolve().parents[2]
VIDEOS = ('live', 's1_xiaoyu', 's2_lanlan', 's3_xinyi', 's4_llm')
FPS = 25
FRAME = SR // FPS
MIN_SAMPLES, MAX_SAMPLES = 8 * SR, 14 * SR
TARGET_SEC, SEARCH_SEC, PAUSE_MS = 11.5, 1.8, 160
ASD_MERGE_GAP_FRAMES = 38    # 1.52 s: bridge natural clause pauses while splitting >1.5 s BGM gaps
ASD_PAD_PRE_FRAMES = 25      # 1.00 s (+0.24 s mask collar): protect heavy-BGM speech onsets from raw-ASD lag
ASD_PAD_POST_FRAMES = 25     # 1.00 s (+0.24 s mask collar): preserve sustained singing tails for Stage 2b backtrack
ASD_MAX_FRAMES = 30 * FPS    # 30.0 s max segment duration (95.5% of natural runs stay unsplit; safe for SenseVoice/R3)
ASD_MIN_SPLIT_FRAMES = 15 * FPS
ASD_TAIL_MIN_FRAMES = 4 * FPS


def wav_path(video_id):
    return ROOT / 'data/audio' / f'{video_id}_48k_stereo.wav'


def video_path(video_id, *, panorama=False):
    suffix = '_left' if video_id == 's1_xiaoyu' and not panorama else ''
    return ROOT / 'data/all5_video' / f'{video_id}{suffix}.mp4'


def read_span(path, start, end, channels=None):
    with sf.SoundFile(path) as stream:
        if stream.samplerate != SR or stream.channels not in (1, 2) or (
                channels is not None and stream.channels != channels) or not 0 <= start < end <= len(stream):
            raise ValueError(f'{path}: [{start}:{end}] / {len(stream)}, {stream.samplerate} Hz, {stream.channels} ch')
        stream.seek(start)
        wave = stream.read(end - start, dtype='float32', always_2d=True)
        assert wave.shape == (end - start, stream.channels) and np.isfinite(wave).all(), (path, start, wave.shape)
        return wave


def split_timeline(audio, video_id, sr=SR):
    """Minimize local RMS while reserving a feasible length for every remaining segment."""
    if sr != SR or audio.ndim not in (1, 2) or (audio.ndim == 2 and audio.shape[1] not in (1, 2)):
        raise ValueError(f'{video_id}: expected 48 kHz mono/stereo, got {sr} Hz {audio.shape}')
    if audio.dtype.kind not in 'fi' or not np.isfinite(audio).all():
        raise ValueError(f'{video_id}: invalid waveform {audio.shape} {audio.dtype}')
    total = len(audio)
    least, most = math.ceil(total / MAX_SAMPLES), total // MIN_SAMPLES
    if most < max(1, least):
        raise ValueError(f'{video_id}: cannot partition {total} samples into 8–14 s intervals')
    count = min(most, max(least, round(total / (TARGET_SEC * SR))))
    blocks = audio[:total // FRAME * FRAME].reshape(total // FRAME, -1)
    power = np.einsum('ij,ij->i', blocks, blocks, dtype=np.float64)
    half = PAUSE_MS * FPS // 2000
    energy = np.convolve(power, np.ones(2 * half), mode='valid')
    edges = [0]
    for i in range(1, count):
        remaining = count - i
        lo = max(edges[-1] + MIN_SAMPLES, total - remaining * MAX_SAMPLES)
        hi = min(edges[-1] + MAX_SAMPLES, total - remaining * MIN_SAMPLES)
        candidates = np.arange(math.ceil(lo / FRAME), hi // FRAME + 1)
        assert candidates.size, (video_id, i, lo, hi)
        distance = np.abs(candidates * FRAME - i * total / count)
        nearby = candidates[distance <= max(SEARCH_SEC * SR, distance.min())]
        # On flat pauses, prefer the valley nearest the nominal boundary.
        order = np.lexsort((np.abs(nearby * FRAME - i * total / count), energy[nearby - half]))
        edges.append(int(nearby[order[0]]) * FRAME)
    edges.append(total)
    rows = []
    for i, (start, end) in enumerate(zip(edges, edges[1:]), 1):
        assert MIN_SAMPLES <= end - start <= MAX_SAMPLES and start % FRAME == 0, (video_id, i, start, end)
        rows.append(dict(video_id=video_id, segment_id=f'{video_id}_{i:04d}', start_sample=start,
                         end_sample=end, total_samples=total, start_sec=start / SR, end_sec=end / SR,
                         duration_sec=(end - start) / SR))
    return rows


def segment_video(video_id):
    path = wav_path(video_id)
    return split_timeline(read_span(path, 0, sf.info(path).frames, 2), video_id)


def split_timeline_from_asd(
    visible: np.ndarray,
    scores: np.ndarray,
    total_samples: int,
    video_id: str,
    *,
    high_score: float = DEFAULT_HIGH_SCORE,
    low_score: float = DEFAULT_LOW_SCORE,
    collar_frames: int = DEFAULT_COLLAR_FRAMES,
    min_seed_frames: int = DEFAULT_MIN_SEED_FRAMES,
    merge_gap_frames: int = ASD_MERGE_GAP_FRAMES,
    pad_pre_frames: int = ASD_PAD_PRE_FRAMES,
    pad_post_frames: int = ASD_PAD_POST_FRAMES,
    max_active_frames: int = ASD_MAX_FRAMES,
    max_inactive_frames: int = ASD_MAX_FRAMES,
) -> list[dict]:
    """Partition [0, total_samples) cleanly into Light-ASD active utterances and inactive BGM gaps."""
    n_frames = math.ceil(total_samples / FRAME)
    assert visible.shape == scores.shape == (n_frames,), (video_id, visible.shape, scores.shape, n_frames)
    assert visible.dtype == np.bool_ and np.isfinite(scores).all(), (video_id, visible.dtype)
    assert total_samples > 0 and max_active_frames >= ASD_MIN_SPLIT_FRAMES and max_inactive_frames >= FPS

    opened, _, valid = _frame_masks(visible, scores, high_score, low_score, collar_frames, min_seed_frames)
    # Keep only opened runs that contain genuine visible valid_seed frames (exclude camera-off blackouts).
    runs = [[int(s), int(e)] for s, e in _true_runs(opened) if valid[s:e].any()]

    merged = []
    for s, e in runs:
        if merged and s - merged[-1][1] <= merge_gap_frames:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    padded = []
    for s, e in merged:
        lo = max(0, s - pad_pre_frames)
        hi = min(n_frames, e + pad_post_frames)
        if padded and lo < padded[-1][1]:
            mid = (padded[-1][1] + s) // 2
            padded[-1][1] = mid
            lo = mid
        if hi > lo:
            padded.append([lo, hi])

    # Build a contiguous frame-grid partition of [0, n_frames) labeled by is_visual_active.
    pieces = []
    pos = 0
    for s, e in padded:
        if s > pos:
            cur = pos
            while s - cur > max_inactive_frames:
                pieces.append((cur, cur + max_inactive_frames, False))
                cur += max_inactive_frames
            pieces.append((cur, s, False))
        cur = s
        while e - cur > max_active_frames:
            lo_cut = cur + ASD_MIN_SPLIT_FRAMES
            hi_cut = min(e - ASD_TAIL_MIN_FRAMES, cur + max_active_frames)
            cut = cur + max_active_frames if hi_cut <= lo_cut else lo_cut + int(np.argmin(scores[lo_cut:hi_cut]))
            pieces.append((cur, cut, True))
            cur = cut
        pieces.append((cur, e, True))
        pos = e
    if pos < n_frames:
        cur = pos
        while n_frames - cur > max_inactive_frames:
            pieces.append((cur, cur + max_inactive_frames, False))
            cur += max_inactive_frames
        pieces.append((cur, n_frames, False))

    rows = []
    sample_pos = 0
    for i, (f0, f1, is_active) in enumerate(pieces, 1):
        start = f0 * FRAME
        end = total_samples if i == len(pieces) else min(total_samples, f1 * FRAME)
        assert start == sample_pos < end <= total_samples and start % FRAME == 0, (video_id, i, start, end, total_samples)
        sample_pos = end
        rows.append(dict(
            video_id=video_id,
            segment_id=f'{video_id}_{i:04d}',
            start_sample=start,
            end_sample=end,
            total_samples=total_samples,
            start_sec=start / SR,
            end_sec=end / SR,
            duration_sec=(end - start) / SR,
            is_visual_active=bool(is_active),
        ))
    assert sample_pos == total_samples, (video_id, sample_pos, total_samples)
    return rows


MULTI_FACE_COHOST_COLLAR_FRAMES = 4   # +/- 160 ms co-host activity guard
MULTI_FACE_MERGE_GAP_FRAMES = 15      # 0.60 s max intra-state gap bridge
MULTI_FACE_MIN_SOLO_FRAMES = 20       # 0.80 s minimum solo slice when bordering overlap
MULTI_FACE_PAD_FRAMES = 6             # 0.24 s tight padding (never encroaching on co-host speech)
MULTI_FACE_MIN_VISIBLE_RATIO = 0.05


def cohost_panes(cache: dict) -> tuple[str, ...]:
    """Return sorted non-target pane prefixes with stable visible faces in a Light-ASD cache."""
    panes = []
    for key in sorted(cache):
        if key.endswith('_scores') and key != 'scores':
            prefix = key[:-len('_scores')]
            vis_key = f'{prefix}_visible'
            if vis_key in cache and len(cache[vis_key]) > 0 and float(cache[vis_key].mean()) >= MULTI_FACE_MIN_VISIBLE_RATIO:
                panes.append(prefix)
    return tuple(panes)


def cohost_max_scores(cache: dict, span: slice | None = None) -> np.ndarray | None:
    """Return per-frame max visible co-host ASD score (-10.0 when no co-host visible), or None if single-face."""
    panes = cohost_panes(cache)
    if not panes:
        return None
    out = None
    for pane in panes:
        vis = cache[f'{pane}_visible'][span] if span is not None else cache[f'{pane}_visible']
        sc = cache[f'{pane}_scores'][span] if span is not None else cache[f'{pane}_scores']
        masked = np.where(vis, sc.astype(np.float32), -10.0)
        out = masked if out is None else np.maximum(out, masked)
    return out


def split_timeline_from_multiface_asd(
    cache: dict,
    total_samples: int,
    video_id: str,
    *,
    high_score: float = DEFAULT_HIGH_SCORE,
    low_score: float = DEFAULT_LOW_SCORE,
    collar_frames: int = DEFAULT_COLLAR_FRAMES,
    min_seed_frames: int = DEFAULT_MIN_SEED_FRAMES,
    cohost_collar_frames: int = MULTI_FACE_COHOST_COLLAR_FRAMES,
    merge_gap_frames: int = MULTI_FACE_MERGE_GAP_FRAMES,
    min_solo_frames: int = MULTI_FACE_MIN_SOLO_FRAMES,
    pad_frames: int = MULTI_FACE_PAD_FRAMES,
    max_active_frames: int = ASD_MAX_FRAMES,
    max_inactive_frames: int = ASD_MAX_FRAMES,
) -> list[dict]:
    """Partition a multi-face video into pure solo-target (S1), overlap (S3), and inactive/co-host (S0/S2) segments."""
    visible, scores = cache['visible'], cache['scores']
    n_frames = math.ceil(total_samples / FRAME)
    assert visible.shape == scores.shape == (n_frames,), (video_id, visible.shape, scores.shape, n_frames)
    assert visible.dtype == np.bool_ and np.isfinite(scores).all(), (video_id, visible.dtype)
    panes = cohost_panes(cache)
    assert panes, f'{video_id}: expected multi-face cache with co-host panes'

    t_op, _, t_val = _frame_masks(visible, scores, high_score, low_score, collar_frames, min_seed_frames)
    t_act = np.zeros(n_frames, dtype=np.bool_)
    for s, e in _true_runs(t_op):
        if t_val[s:e].any():
            t_act[s:e] = True

    o_act = np.zeros(n_frames, dtype=np.bool_)
    for pane in panes:
        p_vis, p_sc = cache[f'{pane}_visible'], cache[f'{pane}_scores']
        assert p_vis.shape == p_sc.shape == (n_frames,), (video_id, pane, p_vis.shape, n_frames)
        p_op, _, p_val = _frame_masks(p_vis, p_sc, high_score, low_score, cohost_collar_frames, min_seed_frames)
        for s, e in _true_runs(p_op):
            if p_val[s:e].any():
                o_act[s:e] = True

    # Frame labels: 0=inactive (S0/S2), 1=solo_target (S1), 2=overlap (S3).
    state = np.zeros(n_frames, dtype=np.int8)
    state[t_act & ~o_act] = 1
    state[t_act & o_act] = 2

    # Bridge brief <=0.60 s pauses between identical active states without crossing co-host activity for solo.
    for val_id in (1, 2):
        runs = _true_runs(state == val_id)
        for (_, e1), (s2, _) in zip(runs, runs[1:]):
            if s2 - e1 <= merge_gap_frames and (state[e1:s2] == 0).all():
                if val_id == 1 and o_act[e1:s2].any():
                    continue
                state[e1:s2] = val_id

    # Absorb tiny solo slivers (<0.80 s) bordering overlap into overlap (never contaminate solo with overlap).
    for s, e in _true_runs(state == 1):
        if e - s < min_solo_frames:
            if (s > 0 and state[s - 1] == 2) or (e < n_frames and state[e] == 2):
                state[s:e] = 2

    # Drop collar-only overlap fragments with fewer than min_seed_frames genuine target seeds.
    for s, e in _true_runs(state == 2):
        if int(t_val[s:e].sum()) < min_seed_frames:
            state[s:e] = 0
    for s, e in _true_runs(state == 1):
        if int(t_val[s:e].sum()) < min_seed_frames:
            state[s:e] = 0

    # Extract contiguous labeled runs [s, e, st] and pad into safe inactive frames only.
    active_runs: list[list[int]] = []
    pos = 0
    while pos < n_frames:
        st = int(state[pos])
        nxt = pos + 1
        while nxt < n_frames and int(state[nxt]) == st:
            nxt += 1
        if st > 0:
            active_runs.append([pos, nxt, st])
        pos = nxt

    padded: list[list[int]] = []
    for idx, (s, e, st) in enumerate(active_runs):
        prev_end = padded[-1][1] if padded else 0
        next_start = active_runs[idx + 1][0] if idx + 1 < len(active_runs) else n_frames
        lo = s
        if s > prev_end:
            for k in range(1, pad_frames + 1):
                cand = s - k
                if cand < prev_end or (st == 1 and o_act[cand]):
                    break
                lo = cand
        hi = e
        if e < next_start:
            for k in range(pad_frames):
                cand = e + k
                if cand >= next_start or (st == 1 and o_act[cand]):
                    break
                hi = cand + 1
        # Split padding evenly if two separate runs compete for an inactive gap.
        if padded and lo < padded[-1][1]:
            mid = (padded[-1][1] + s) // 2
            padded[-1][1] = mid
            lo = mid
        if hi > lo:
            padded.append([lo, hi, st])

    pieces: list[tuple[int, int, str]] = []
    pos = 0
    for s, e, st in padded:
        if s > pos:
            cur = pos
            while s - cur > max_inactive_frames:
                pieces.append((cur, cur + max_inactive_frames, 'inactive'))
                cur += max_inactive_frames
            pieces.append((cur, s, 'inactive'))
        label = 'solo_target' if st == 1 else 'overlap'
        cur = s
        while e - cur > max_active_frames:
            lo_cut = cur + ASD_MIN_SPLIT_FRAMES
            hi_cut = min(e - ASD_TAIL_MIN_FRAMES, cur + max_active_frames)
            cut = cur + max_active_frames if hi_cut <= lo_cut else lo_cut + int(np.argmin(scores[lo_cut:hi_cut]))
            pieces.append((cur, cut, label))
            cur = cut
        pieces.append((cur, e, label))
        pos = e
    if pos < n_frames:
        cur = pos
        while n_frames - cur > max_inactive_frames:
            pieces.append((cur, cur + max_inactive_frames, 'inactive'))
            cur += max_inactive_frames
        pieces.append((cur, n_frames, 'inactive'))

    rows = []
    sample_pos = 0
    for i, (f0, f1, mf_state) in enumerate(pieces, 1):
        start = f0 * FRAME
        end = total_samples if i == len(pieces) else min(total_samples, f1 * FRAME)
        assert start == sample_pos < end <= total_samples and start % FRAME == 0, (video_id, i, start, end, total_samples)
        sample_pos = end
        rows.append(dict(
            video_id=video_id,
            segment_id=f'{video_id}_{i:04d}',
            start_sample=start,
            end_sample=end,
            total_samples=total_samples,
            start_sec=start / SR,
            end_sec=end / SR,
            duration_sec=(end - start) / SR,
            is_visual_active=(mf_state != 'inactive'),
            multi_face_state=mf_state,
        ))
    assert sample_pos == total_samples, (video_id, sample_pos, total_samples)
    return rows


CED_SPLIT_MIN_DUR_SEC = 14.0
CED_SPEECH_WIN_THR = 0.45
CED_MUSIC_SPEECH_MAX = 0.15
CED_MUSIC_WIN_THR = 0.45
CED_MIN_SPEECH_WINS = 2
CED_MIN_MUSIC_WINS = 3


def find_ced_scene_split_frame(
    speech_wins: list[float],
    music_wins: list[float],
    scores: np.ndarray,
    start_frame: int,
    end_frame: int,
) -> int | None:
    """Detect a sharp speech <-> music-only cliff inside a long (>14 s) active run and return an ASD-valley cut."""
    n_wins = len(speech_wins)
    if n_wins < CED_MIN_SPEECH_WINS + CED_MIN_MUSIC_WINS or len(music_wins) != n_wins:
        return None
    if end_frame - start_frame <= round(CED_SPLIT_MIN_DUR_SEC * FPS):
        return None
    labels = [
        'S' if sp >= CED_SPEECH_WIN_THR else ('M' if sp < CED_MUSIC_SPEECH_MAX and mu >= CED_MUSIC_WIN_THR else 'N')
        for sp, mu in zip(speech_wins, music_wins, strict=True)
    ]
    s_idx = [i for i, lbl in enumerate(labels) if lbl == 'S']
    m_idx = [i for i, lbl in enumerate(labels) if lbl == 'M']
    if len(s_idx) < CED_MIN_SPEECH_WINS or len(m_idx) < CED_MIN_MUSIC_WINS:
        return None

    # Clean S -> M cliff (e.g. streamer talks then eats during loud pop song) or M -> S cliff.
    k_win = None
    if s_idx[-1] < m_idx[0]:
        k_win = m_idx[0]
    elif m_idx[-1] < s_idx[0]:
        k_win = s_idx[0]
    else:
        return None

    # Window i spans [2*i, 2*i + 4] s; the actual boundary sits ~1.5 s into the first window of the new regime.
    nominal = start_frame + round((k_win * 2.0 + 1.5) * FPS)
    lo = max(start_frame + ASD_TAIL_MIN_FRAMES, nominal - 2 * FPS)
    hi = min(end_frame - ASD_TAIL_MIN_FRAMES, nominal + 2 * FPS)
    if hi <= lo:
        return None
    return int(lo + int(np.argmin(scores[lo:hi])))


def split_ced_scene_transitions(
    rows: list[dict],
    ced_map: dict[str, dict],
    caches: dict[str, dict],
) -> tuple[list[dict], dict[str, str], list[dict]]:
    """Split >14 s active segments at sharp CED speech<->music cliffs, preserving sample-exact timeline."""
    new_rows: list[dict] = []
    unchanged_old_to_new: dict[str, str] = {}
    rescan_rows: list[dict] = []
    vid_counters: dict[str, int] = {}

    def _emit(template: dict, start_sample: int, end_sample: int, is_active: bool) -> dict:
        vid = template['video_id']
        idx = vid_counters.get(vid, 0) + 1
        vid_counters[vid] = idx
        rec = dict(
            video_id=vid,
            segment_id=f'{vid}_{idx:04d}',
            start_sample=start_sample,
            end_sample=end_sample,
            total_samples=template['total_samples'],
            start_sec=start_sample / SR,
            end_sec=end_sample / SR,
            duration_sec=(end_sample - start_sample) / SR,
            is_visual_active=bool(is_active),
        )
        if 'multi_face_state' in template:
            rec['multi_face_state'] = template['multi_face_state']
        return rec

    for row in rows:
        cid = row['segment_id']
        vid = row['video_id']
        ced = ced_map.get(cid)
        cut_frame = None
        if (
            row.get('is_visual_active')
            and row.get('multi_face_state') != 'overlap'
            and ced
            and 'ced_speech_windows' in ced
            and 'ced_music_windows' in ced
        ):
            f0 = row['start_sample'] // FRAME
            f1 = math.ceil(row['end_sample'] / FRAME)
            cut_frame = find_ced_scene_split_frame(
                ced['ced_speech_windows'], ced['ced_music_windows'], caches[vid]['scores'], f0, f1
            )
        if cut_frame is not None:
            cut_sample = cut_frame * FRAME
            assert row['start_sample'] < cut_sample < row['end_sample'], (cid, cut_sample, row)
            left = _emit(row, row['start_sample'], cut_sample, True)
            right = _emit(row, cut_sample, row['end_sample'], True)
            new_rows.extend([left, right])
            rescan_rows.extend([left, right])
        else:
            copied = _emit(row, row['start_sample'], row['end_sample'], row.get('is_visual_active', True))
            new_rows.append(copied)
            unchanged_old_to_new[cid] = copied['segment_id']

    for ordinal, r in enumerate(new_rows, 1):
        r['ordinal'] = ordinal
    return new_rows, unchanged_old_to_new, rescan_rows
