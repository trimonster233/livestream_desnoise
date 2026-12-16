"""Hysteresis lip-activity soft gating driven by Light-ASD frame scores."""

import math
import numpy as np

DEFAULT_FPS = 25
DEFAULT_HIGH_SCORE = 0.5
DEFAULT_LOW_SCORE = -0.25
DEFAULT_COLLAR_FRAMES = 6       # +/- 240 ms at 25 fps
DEFAULT_FADE_MS = 80.0
DEFAULT_FLOOR_DB = -60.0


def build_hysteresis_mask(
    visible: np.ndarray,
    scores: np.ndarray,
    *,
    high_score: float = DEFAULT_HIGH_SCORE,
    low_score: float = DEFAULT_LOW_SCORE,
    collar_frames: int = DEFAULT_COLLAR_FRAMES,
) -> np.ndarray:
    """Return boolean frame mask keeping target-lip-active islands plus collar.

    Frames with missing face detections (`~visible`) fail-safe open so brief head
    turns never clip target speech. Confirmed closed-mouth frames remain closed
    unless connected to a `scores > high_score` seed via `scores > low_score`
    or inside the +/- `collar_frames` transition collar.
    """
    assert visible.ndim == 1 and scores.shape == visible.shape and visible.size > 0
    assert visible.dtype == np.bool_ and np.isfinite(scores).all()
    assert high_score >= low_score and collar_frames >= 0

    n = visible.size
    seed = visible & (scores > high_score)
    allowed = visible & (scores > low_score)
    keep = (~visible).copy()

    # Connected-component hysteresis expansion from seeds through `allowed`.
    idx = 0
    while idx < n:
        if not allowed[idx]:
            idx += 1
            continue
        end = idx
        while end < n and allowed[end]:
            end += 1
        if seed[idx:end].any():
            keep[idx:end] = True
        idx = end

    # Temporal collar dilation to protect plosives, breath-ins, and phrase tails.
    if collar_frames > 0 and keep.any():
        kernel = np.ones(2 * collar_frames + 1, dtype=np.int32)
        keep = np.convolve(keep.astype(np.int32), kernel, mode="same") > 0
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
    fade_ms: float = DEFAULT_FADE_MS,
    floor_db: float = DEFAULT_FLOOR_DB,
) -> tuple[np.ndarray, dict]:
    """Apply smooth raised-cosine lip-activity gain envelope to 1D/2D audio."""
    assert sr > 0 and sr % fps == 0 and np.isfinite(audio).all()
    step = sr // fps
    n_samples = audio.shape[0]
    expected_frames = math.ceil(n_samples / step)
    assert len(visible) == expected_frames, (len(visible), expected_frames)

    keep_frames = build_hysteresis_mask(
        visible, scores, high_score=high_score, low_score=low_score, collar_frames=collar_frames
    )
    sample_mask = np.repeat(keep_frames.astype(np.float32), step)[:n_samples]

    fade_samples = max(1, round(sr * fade_ms / 1000.0))
    if fade_samples % 2 == 0:
        fade_samples += 1
    if fade_samples > 1:
        win = np.hanning(fade_samples + 2)[1:-1].astype(np.float32)
        win /= win.sum()
        smooth = np.convolve(sample_mask, win, mode="same").clip(0.0, 1.0)
    else:
        smooth = sample_mask

    floor_gain = float(10.0 ** (floor_db / 20.0))
    gain = (floor_gain + (1.0 - floor_gain) * smooth).astype(np.float32)
    gated = audio * gain[:, None] if audio.ndim == 2 else audio * gain
    assert gated.shape == audio.shape and np.isfinite(gated).all()

    lip_active_ratio = float((visible & (scores > high_score)).mean())
    info = {
        "asd_gate_high_score": high_score,
        "asd_gate_low_score": low_score,
        "asd_gate_collar_frames": collar_frames,
        "asd_gate_fade_ms": fade_ms,
        "asd_gate_floor_db": floor_db,
        "lip_active_ratio": round(lip_active_ratio, 6),
        "asd_gate_open_ratio": round(float(keep_frames.mean()), 6),
        "no_target_lip_activity": bool(lip_active_ratio < 0.02),
    }
    return gated.astype(np.float32, copy=False), info
