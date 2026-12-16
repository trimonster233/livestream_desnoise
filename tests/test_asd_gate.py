"""Light-ASD gate boundary cases and read-only bench_v2 regressions."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.denoise.asd_gate import apply_asd_soft_gate, build_hysteresis_mask

CACHE = ROOT / "outputs/eval/bench_v2/_light_asd_cache"
NO_SPEECH = {1, 2, 3, 4, 10, 11, 12, 18}
SR = 16_000
FPS = 25
STEP = SR // FPS


@pytest.mark.parametrize("length", [1, 2, 4, 5, 7])
@pytest.mark.parametrize("position", ["start", "middle", "end"])
def test_consecutive_seeds_unlock_whole_island(length, position):
    scores = np.zeros(50)
    start = {"start": 0, "middle": 20, "end": scores.size - length}[position]
    scores[start:start + length] = 0.6
    visible = np.ones_like(scores, dtype=bool)
    mask = build_hysteresis_mask(visible, scores)
    assert mask.shape == scores.shape and mask.dtype == np.bool_
    assert (mask == (length >= 5)).all()


def test_high_threshold_breaks_run_without_breaking_island():
    scores = np.array([0.6] * 4 + [0.5] + [0.6] * 4)
    visible = np.ones_like(scores, dtype=bool)
    audio = np.ones(scores.size * STEP, dtype=np.float32)
    gated, info = apply_asd_soft_gate(audio, SR, visible, scores)
    assert not gated.any() and info["asd_gate_open_ratio"] == 0.0
    assert info["lip_active_ratio"] == round(8 / 9, 6)
    assert info["valid_seed_frame_count"] == 0 and info["valid_seed_ratio"] == 0.0
    assert info["no_target_lip_activity"] is True
    assert build_hysteresis_mask(visible, scores, min_seed_frames=4).all()


def test_missing_face_splits_seeds_but_stays_open_with_collar():
    visible = np.ones(9, dtype=bool)
    visible[4] = False
    scores = np.ones(9)
    mask = build_hysteresis_mask(visible, scores, collar_frames=1)
    np.testing.assert_array_equal(mask, [False] * 3 + [True] * 3 + [False] * 3)
    _, info = apply_asd_soft_gate(np.ones(9 * STEP), SR, visible, scores, collar_frames=1)
    assert info["valid_seed_frame_count"] == 0 and info["no_target_lip_activity"] is True


def test_valid_count_excludes_weak_neighbors_short_runs_and_collar():
    scores = np.array([0.6, 0.0, 0.6, 0.6, 0.6, 0.0, 0.7, 0.7, 0.7, 0.7, 0.0, -0.25, 0.6, 0.6])
    visible = np.ones_like(scores, dtype=bool)
    audio = np.tile([0.25, -0.5], (scores.size * STEP - 1, 1))
    gated, info = apply_asd_soft_gate(
        audio, SR, visible, scores, min_seed_frames=3, collar_frames=1, fade_ms=0
    )
    assert info["asd_gate_min_seed_frames"] == 3
    assert info["valid_seed_frame_count"] == 7 and info["valid_seed_ratio"] == 0.5
    assert info["lip_active_ratio"] == round(10 / 14, 6)
    assert info["asd_gate_open_ratio"] == round(12 / 14, 6)
    assert info["no_target_lip_activity"] is False
    assert gated.shape == audio.shape and gated.dtype == np.float32
    np.testing.assert_array_equal(gated[:12 * STEP], audio[:12 * STEP])
    assert not gated[12 * STEP:].any()


@pytest.mark.parametrize(("frames", "inactive"), [(250, False), (251, True)])
def test_activity_threshold_uses_valid_seeds_not_open_or_raw_ratio(frames, inactive):
    scores = np.zeros(frames)
    scores[:5] = scores[-1] = 1.0
    _, info = apply_asd_soft_gate(np.ones(frames * STEP), SR, np.ones(frames, bool), scores, fade_ms=0)
    assert info["asd_gate_open_ratio"] == 1.0 and info["lip_active_ratio"] > 0.02
    assert info["valid_seed_frame_count"] == 5
    assert info["valid_seed_ratio"] == round(5 / frames, 6)
    assert info["no_target_lip_activity"] is inactive


@pytest.mark.parametrize("frames", [1, 2, 5])
def test_short_clip_preserves_frame_and_sample_lengths(frames):
    visible = np.ones(frames, dtype=bool)
    scores = np.ones(frames)
    audio = np.ones(frames * STEP - 1, dtype=np.float32)
    mask = build_hysteresis_mask(visible, scores)
    assert mask.shape == visible.shape and (mask == (frames == 5)).all()
    gated, info = apply_asd_soft_gate(audio, SR, visible, scores)
    assert gated.shape == audio.shape and gated.dtype == np.float32 and np.isfinite(gated).all()
    assert bool(gated.any()) == (frames == 5)
    assert info["asd_gate_min_seed_frames"] == 5


@pytest.mark.parametrize("floor_db", [None, -60.0, -12.0, 0.0])
def test_floor_outside_fade_and_smooth_transition(floor_db):
    scores = np.full(15, -1.0)
    scores[5:10] = 1.0
    audio = np.ones(scores.size * STEP, dtype=np.float32)
    gated, info = apply_asd_soft_gate(
        audio, SR, np.ones(scores.size, bool), scores, collar_frames=0, floor_db=floor_db
    )
    floor = np.float32(0.0 if floor_db is None else 10 ** (floor_db / 20))
    assert info["asd_gate_floor_db"] == floor_db
    assert (gated[:4 * STEP] == floor).all() and (gated[11 * STEP:] == floor).all()
    np.testing.assert_allclose(gated[6 * STEP:9 * STEP], 1.0, atol=1e-6)
    if floor_db == 0.0:
        np.testing.assert_array_equal(gated, audio)
    else:
        assert floor < gated[5 * STEP] < 1.0 and floor < gated[10 * STEP] < 1.0


@pytest.mark.parametrize("minimum", [-1, 0, 1.5])
def test_invalid_min_seed_frames(minimum):
    visible, scores = np.ones(5, bool), np.ones(5)
    with pytest.raises(AssertionError):
        build_hysteresis_mask(visible, scores, min_seed_frames=minimum)
    with pytest.raises(AssertionError):
        apply_asd_soft_gate(np.ones(5 * STEP), SR, visible, scores, min_seed_frames=minimum)


@pytest.mark.parametrize("floor_db", [0.1, np.inf, -np.inf, np.nan])
def test_invalid_floor(floor_db):
    with pytest.raises(AssertionError):
        apply_asd_soft_gate(np.ones(STEP), SR, np.ones(1, bool), np.zeros(1), floor_db=floor_db)


def test_input_guards():
    visible, scores = np.ones(2, bool), np.zeros(2)
    with pytest.raises(AssertionError):
        build_hysteresis_mask(visible, scores[:1])
    with pytest.raises(AssertionError):
        build_hysteresis_mask(visible.astype(int), scores)
    with pytest.raises(AssertionError):
        build_hysteresis_mask(visible, np.array([0.0, np.nan]))
    with pytest.raises(AssertionError):
        apply_asd_soft_gate(np.ones(2 * STEP), SR + 1, visible, scores)
    with pytest.raises(AssertionError):
        apply_asd_soft_gate(np.ones(STEP), SR, visible, scores)
    with pytest.raises(AssertionError):
        apply_asd_soft_gate(np.full(2 * STEP, np.inf), SR, visible, scores)


def _original_bench_mask(visible, scores):
    """Independent reference for the original any-seed gate at bench_v2 defaults."""
    seed = visible & (scores > 0.5)
    allowed = visible & (scores > -0.25)
    keep = ~visible
    start = 0
    for end in np.flatnonzero(np.r_[~allowed, True]):
        if seed[start:end].any():
            keep[start:end] = True
        start = end + 1
    collar_frames = 6
    return np.convolve(keep, np.ones(2 * collar_frames + 1), mode="same") > 0


@pytest.mark.parametrize("number", range(1, 21))
def test_bench_v2_cache(number, capsys):
    paths = list(CACHE.glob(f"v2_{number:02d}_*.npz"))
    assert len(paths) == 1, (CACHE, number, paths)
    path = paths[0]
    with np.load(path, allow_pickle=False) as cache:
        visible, scores = cache["visible"], cache["scores"]
        samples = int(cache["reference_samples"].item())
    original = _original_bench_mask(visible, scores)
    np.testing.assert_array_equal(
        build_hysteresis_mask(visible, scores, min_seed_frames=1), original, err_msg=path.stem
    )
    mask = build_hysteresis_mask(visible, scores)
    gated, info = apply_asd_soft_gate(np.ones(samples, dtype=np.float32), 48_000, visible, scores)
    assert gated.shape == (samples,) and gated.dtype == np.float32 and np.isfinite(gated).all(), path
    assert info["asd_gate_floor_db"] is None and info["asd_gate_min_seed_frames"] == 5, path
    assert info["asd_gate_open_ratio"] == round(float(mask.mean()), 6), path
    if number in NO_SPEECH:
        assert not mask.any() and info["asd_gate_open_ratio"] == 0.0, path
        assert info["valid_seed_frame_count"] == 0 and info["valid_seed_ratio"] == 0.0, path
        assert info["no_target_lip_activity"] is True and not gated.any(), path
    else:
        assert info["asd_gate_open_ratio"] > 0 and info["no_target_lip_activity"] is False, path
        assert info["valid_seed_frame_count"] >= 5 and gated.any(), path
        np.testing.assert_array_equal(mask, original, err_msg=path.stem)
    if number == 10:
        assert path.stem == "v2_10_xiaoyu_ms1"
        np.testing.assert_array_equal(np.flatnonzero(visible & (scores > 0.5)), [0, 1])
        np.testing.assert_array_equal(np.flatnonzero(original), np.arange(55))
        with capsys.disabled():
            print(f"\n{path.stem}: open_frames={original.sum()}/{mask.size} -> {mask.sum()}/{mask.size}, "
                  f"open_ratio={original.mean():.6f} -> {info['asd_gate_open_ratio']:.6f}, "
                  f"valid_seed_frame_count={info['valid_seed_frame_count']}, "
                  f"no_target_lip_activity={info['no_target_lip_activity']}")
