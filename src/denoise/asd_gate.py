"""Hysteresis lip-activity soft gating driven by Light-ASD frame scores."""

import math
import numpy as np

DEFAULT_FPS = 25
DEFAULT_HIGH_SCORE = 0.5
DEFAULT_LOW_SCORE = -0.25
DEFAULT_COLLAR_FRAMES = 6       # +/- 240 ms at 25 fps
DEFAULT_MIN_SEED_FRAMES = 5
DEFAULT_FADE_MS = 80.0
DEFAULT_FLOOR_DB = None
DEFAULT_BACKTRACK_MAX_FRAMES = 0
DEFAULT_BACKTRACK_FLOOR_DB = -50.0
DEFAULT_BACKTRACK_DROP_DB = 18.0
DEFAULT_BACKTRACK_SCORE_GUARD = -1.5
DEFAULT_BACKTRACK_MARGIN_FRAMES = 2


def stabilize_crops(crops: np.ndarray) -> np.ndarray:
    """Per-frame luminance/contrast stabilization to suppress disco/RGB lighting strobe.

    Matches every frame's mean and std to the sequence median. Steady-lit videos remain
    nearly unchanged, while violent RGB strobe swings are flattened before Light-ASD.
    """
    assert crops.ndim == 3 and crops.dtype == np.uint8 and crops.shape[0] > 0, (crops.shape, crops.dtype)
    arr = crops.astype(np.float32)
    means = arr.mean(axis=(1, 2), keepdims=True)
    stds = arr.std(axis=(1, 2), keepdims=True)
    ref_mean = float(np.median(means))
    ref_std = max(float(np.median(stds)), 1.0)
    out = (arr - means) * (ref_std / np.maximum(stds, 1.0)) + ref_mean
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def frame_rms_db(audio: np.ndarray, sr: int, fps: int = DEFAULT_FPS) -> np.ndarray:
    """Compute per-frame RMS in dBFS (clamped at -96 dBFS) aligned to the video frame clock."""
    assert sr > 0 and fps > 0 and sr % fps == 0, (sr, fps)
    assert audio.ndim in (1, 2) and audio.shape[0] > 0 and np.isfinite(audio).all(), audio.shape
    step = sr // fps
    power = (
        np.mean(np.square(audio, dtype=np.float64), axis=1)
        if audio.ndim == 2
        else np.square(audio, dtype=np.float64)
    )
    starts = np.arange(0, len(power), step)
    avg = np.add.reduceat(power, starts) / np.minimum(step, len(power) - starts)
    rms = np.sqrt(np.maximum(avg, 0.0))
    db = np.where(rms <= 1e-5, -96.0, 20.0 * np.log10(np.maximum(rms, 1e-5)))
    return db.astype(np.float32)


def backtrack_speech_boundaries(
    keep_frames: np.ndarray,
    visible: np.ndarray,
    scores: np.ndarray,
    valid_seed: np.ndarray,
    frame_db: np.ndarray,
    *,
    max_left_frames: int = 30,
    max_right_frames: int | None = None,
    floor_db: float = DEFAULT_BACKTRACK_FLOOR_DB,
    drop_db: float = DEFAULT_BACKTRACK_DROP_DB,
    score_guard: float = DEFAULT_BACKTRACK_SCORE_GUARD,
    margin_frames: int = DEFAULT_BACKTRACK_MARGIN_FRAMES,
    allowed_extra: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Extend gate boundaries along continuous voiced denoised speech without crossing silence.

    Recovers utterance onsets/offsets clipped by visual onset lag while refusing to cross
    >=80 ms silence valleys or hard closed-mouth frames (`visible & (scores <= score_guard)`).
    """
    n = keep_frames.size
    assert visible.shape == scores.shape == valid_seed.shape == frame_db.shape == (n,), (
        keep_frames.shape, visible.shape, scores.shape, valid_seed.shape, frame_db.shape
    )
    assert max_left_frames >= 0 and margin_frames >= 0
    if max_right_frames is None:
        max_right_frames = max_left_frames // 2
    assert max_right_frames >= 0
    if not valid_seed.any() or not keep_frames.any() or (max_left_frames == 0 and max_right_frames == 0):
        return keep_frames.copy(), 0

    active_db = float(np.median(frame_db[valid_seed]))
    speech_thr = max(float(floor_db), active_db - float(drop_db))
    allowed_visual = (~visible) | (scores > score_guard)
    if allowed_extra is not None:
        assert allowed_extra.shape == (n,) and allowed_extra.dtype == np.bool_, (allowed_extra.shape, allowed_extra.dtype)
        allowed_visual = allowed_visual & allowed_extra
    voiced = frame_db > speech_thr

    extended = keep_frames.copy()
    for start, end in _true_runs(keep_frames):
        # Walk left across continuous voiced frames (bridging at most a 1-frame stop closure).
        if max_left_frames > 0 and start > 0:
            t = start - 1
            limit = max(0, start - max_left_frames)
            recovered_left = start
            while t >= limit:
                if not allowed_visual[t]:
                    break
                if voiced[t]:
                    recovered_left = t
                    t -= 1
                elif t - 1 >= limit and allowed_visual[t - 1] and voiced[t - 1]:
                    recovered_left = t - 1
                    t -= 2
                else:
                    break
            if recovered_left < start:
                pad_lo = max(0, recovered_left - margin_frames)
                extended[pad_lo:start] = True

        # Walk right across continuous trailing speech.
        if max_right_frames > 0 and end < n:
            t = end
            limit = min(n, end + max_right_frames)
            recovered_right = end
            while t < limit:
                if not allowed_visual[t]:
                    break
                if voiced[t]:
                    recovered_right = t + 1
                    t += 1
                elif t + 1 < limit and allowed_visual[t + 1] and voiced[t + 1]:
                    recovered_right = t + 2
                    t += 2
                else:
                    break
            if recovered_right > end:
                pad_hi = min(n, recovered_right + margin_frames)
                extended[end:pad_hi] = True

    added = int(extended.sum() - keep_frames.sum())
    return extended, added


def smooth_mask_gain(
    keep_frames: np.ndarray,
    n_samples: int,
    sr: int,
    *,
    fps: int = DEFAULT_FPS,
    fade_ms: float = DEFAULT_FADE_MS,
    floor_db: float | None = DEFAULT_FLOOR_DB,
) -> np.ndarray:
    """Convert a boolean frame mask into a raised-cosine smoothed sample gain envelope."""
    assert sr > 0 and fps > 0 and sr % fps == 0, (sr, fps)
    assert floor_db is None or (np.isfinite(floor_db) and floor_db <= 0.0), floor_db
    step = sr // fps
    expected_frames = math.ceil(n_samples / step)
    assert keep_frames.ndim == 1 and keep_frames.dtype == np.bool_ and len(keep_frames) == expected_frames, (
        keep_frames.shape, keep_frames.dtype, expected_frames
    )
    sample_mask = np.repeat(keep_frames.astype(np.float32), step)[:n_samples]
    fade_samples = max(1, round(sr * fade_ms / 1000.0))
    if fade_samples % 2 == 0:
        fade_samples += 1
    if fade_samples > 1:
        win = np.hanning(fade_samples + 2)[1:-1].astype(np.float32)
        win /= win.sum()
        offset = fade_samples // 2
        # Edge-pad so active segment boundaries stay at unity gain without a -6 dB stitch seam dip.
        padded = np.pad(sample_mask, (offset, offset), mode="edge")
        smooth = np.convolve(padded, win, mode="valid").clip(0.0, 1.0)
    else:
        smooth = sample_mask
    floor_gain = 0.0 if floor_db is None else float(10.0 ** (floor_db / 20.0))
    return (floor_gain + (1.0 - floor_gain) * smooth).astype(np.float32)


def _true_runs(mask: np.ndarray) -> np.ndarray:
    """Return half-open intervals, including runs touching either boundary."""
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return edges.reshape(-1, 2)


def _frame_masks(
    visible: np.ndarray,
    scores: np.ndarray,
    high_score: float,
    low_score: float,
    collar_frames: int,
    min_seed_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    assert visible.ndim == 1 and scores.shape == visible.shape and visible.size > 0, (
        visible.shape, scores.shape
    )
    assert visible.dtype == np.bool_ and np.isfinite(scores).all(), (visible.dtype, scores.shape)
    assert high_score >= low_score and collar_frames >= 0
    assert isinstance(min_seed_frames, (int, np.integer)) and min_seed_frames >= 1, min_seed_frames

    seed = visible & (scores > high_score)
    valid_seed = np.zeros_like(seed)
    for start, end in _true_runs(seed):
        if end - start >= min_seed_frames:
            valid_seed[start:end] = True

    allowed = visible & (scores > low_score)
    keep = ~visible
    for start, end in _true_runs(allowed):
        if valid_seed[start:end].any():
            keep[start:end] = True

    if collar_frames > 0:
        for start, end in _true_runs(keep):
            keep[max(0, start - collar_frames):end + collar_frames] = True
    return keep, seed, valid_seed


def build_hysteresis_mask(
    visible: np.ndarray,
    scores: np.ndarray,
    *,
    high_score: float = DEFAULT_HIGH_SCORE,
    low_score: float = DEFAULT_LOW_SCORE,
    collar_frames: int = DEFAULT_COLLAR_FRAMES,
    min_seed_frames: int = DEFAULT_MIN_SEED_FRAMES,
) -> np.ndarray:
    """Return boolean frame mask keeping target-lip-active islands plus collar.

    Frames with missing face detections (`~visible`) fail-safe open so brief head
    turns never clip target speech. Confirmed closed-mouth frames remain closed
    unless connected via `scores > low_score` to at least `min_seed_frames`
    consecutive visible frames above `high_score`, or inside the collar.
    """
    keep, _, _ = _frame_masks(visible, scores, high_score, low_score, collar_frames, min_seed_frames)
    return keep


def apply_asd_soft_gate(
    audio: np.ndarray,
    sr: int,
    visible: np.ndarray,
    scores: np.ndarray,
    *,
    fps: int = DEFAULT_FPS,
    high_score: float = DEFAULT_HIGH_SCORE,
    low_score: float = DEFAULT_LOW_SCORE,
    collar_frames: int = DEFAULT_COLLAR_FRAMES,
    min_seed_frames: int = DEFAULT_MIN_SEED_FRAMES,
    fade_ms: float = DEFAULT_FADE_MS,
    floor_db: float | None = DEFAULT_FLOOR_DB,
    backtrack_max_frames: int = DEFAULT_BACKTRACK_MAX_FRAMES,
    backtrack_right_max_frames: int | None = None,
    backtrack_floor_db: float = DEFAULT_BACKTRACK_FLOOR_DB,
    backtrack_drop_db: float = DEFAULT_BACKTRACK_DROP_DB,
    backtrack_score_guard: float = DEFAULT_BACKTRACK_SCORE_GUARD,
    backtrack_margin_frames: int = DEFAULT_BACKTRACK_MARGIN_FRAMES,
    cohost_scores: np.ndarray | None = None,
    cohost_block_thr: float = DEFAULT_HIGH_SCORE,
) -> tuple[np.ndarray, dict]:
    """Apply a raised-cosine gate to mono/stereo audio, muting closed regions by default."""
    assert sr > 0 and fps > 0 and sr % fps == 0, (sr, fps)
    assert audio.ndim in (1, 2) and np.isfinite(audio).all(), audio.shape
    assert floor_db is None or (np.isfinite(floor_db) and floor_db <= 0.0), floor_db
    step = sr // fps
    n_samples = audio.shape[0]
    expected_frames = math.ceil(n_samples / step)
    assert len(visible) == expected_frames, (len(visible), expected_frames)
    if cohost_scores is not None:
        assert cohost_scores.shape == (expected_frames,) and np.isfinite(cohost_scores).all(), cohost_scores.shape

    keep_frames, seed, valid_seed = _frame_masks(
        visible, scores, high_score, low_score, collar_frames, min_seed_frames
    )
    backtrack_added = 0
    if backtrack_max_frames > 0 and valid_seed.any() and keep_frames.any():
        db = frame_rms_db(audio, sr, fps)
        allowed_extra = (cohost_scores < 0.0) if cohost_scores is not None else None
        keep_frames, backtrack_added = backtrack_speech_boundaries(
            keep_frames, visible, scores, valid_seed, db,
            max_left_frames=backtrack_max_frames,
            max_right_frames=backtrack_right_max_frames,
            floor_db=backtrack_floor_db,
            drop_db=backtrack_drop_db,
            score_guard=backtrack_score_guard,
            margin_frames=backtrack_margin_frames,
            allowed_extra=allowed_extra,
        )

    cohost_blocked = 0
    if cohost_scores is not None:
        # Never allow collar or backtrack to stay open while target mouth is closed/invisible and a co-host speaks.
        block_mask = (cohost_scores > cohost_block_thr) & ((~visible) | (scores < 0.0))
        cohost_blocked = int((keep_frames & block_mask).sum())
        keep_frames = keep_frames & (~block_mask)

    gain = smooth_mask_gain(keep_frames, n_samples, sr, fps=fps, fade_ms=fade_ms, floor_db=floor_db)
    gated = audio * gain[:, None] if audio.ndim == 2 else audio * gain
    assert gated.shape == audio.shape and np.isfinite(gated).all()

    valid_seed_frame_count = int(valid_seed.sum())
    valid_seed_ratio = valid_seed_frame_count / visible.size
    info = {
        "asd_gate_high_score": high_score,
        "asd_gate_low_score": low_score,
        "asd_gate_collar_frames": collar_frames,
        "asd_gate_min_seed_frames": min_seed_frames,
        "asd_gate_fade_ms": fade_ms,
        "asd_gate_floor_db": floor_db,
        "asd_gate_backtrack_max_frames": backtrack_max_frames,
        "asd_gate_backtrack_added_frames": backtrack_added,
        "asd_gate_cohost_blocked_frames": cohost_blocked,
        "lip_active_ratio": round(float(seed.mean()), 6),
        "valid_seed_frame_count": valid_seed_frame_count,
        "valid_seed_ratio": round(valid_seed_ratio, 6),
        "asd_gate_open_ratio": round(float(keep_frames.mean()), 6),
        "no_target_lip_activity": bool(valid_seed_ratio < 0.02),
    }
    return gated.astype(np.float32, copy=False), info
