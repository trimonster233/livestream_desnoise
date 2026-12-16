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
) -> tuple[np.ndarray, dict]:
    """Apply a raised-cosine gate to mono/stereo audio, muting closed regions by default."""
    assert sr > 0 and fps > 0 and sr % fps == 0, (sr, fps)
    assert audio.ndim in (1, 2) and np.isfinite(audio).all(), audio.shape
    assert floor_db is None or (np.isfinite(floor_db) and floor_db <= 0.0), floor_db
    step = sr // fps
    n_samples = audio.shape[0]
    expected_frames = math.ceil(n_samples / step)
    assert len(visible) == expected_frames, (len(visible), expected_frames)

    keep_frames, seed, valid_seed = _frame_masks(
        visible, scores, high_score, low_score, collar_frames, min_seed_frames
    )
    sample_mask = np.repeat(keep_frames.astype(np.float32), step)[:n_samples]

    fade_samples = max(1, round(sr * fade_ms / 1000.0))
    if fade_samples % 2 == 0:
        fade_samples += 1
    if fade_samples > 1:
        win = np.hanning(fade_samples + 2)[1:-1].astype(np.float32)
        win /= win.sum()
        offset = fade_samples // 2
        smooth = np.convolve(sample_mask, win, mode="full")[offset:offset + n_samples].clip(0.0, 1.0)
    else:
        smooth = sample_mask

    floor_gain = 0.0 if floor_db is None else float(10.0 ** (floor_db / 20.0))
    gain = (floor_gain + (1.0 - floor_gain) * smooth).astype(np.float32)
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
        "lip_active_ratio": round(float(seed.mean()), 6),
        "valid_seed_frame_count": valid_seed_frame_count,
        "valid_seed_ratio": round(valid_seed_ratio, 6),
        "asd_gate_open_ratio": round(float(keep_frames.mean()), 6),
        "no_target_lip_activity": bool(valid_seed_ratio < 0.02),
    }
    return gated.astype(np.float32, copy=False), info
