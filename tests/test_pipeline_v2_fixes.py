"""Unit tests for Fixes A-F (exposure stabilization, backtrack gating, router, CAM++ verify, independent audit)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.denoise.asd_gate import (
    apply_asd_soft_gate,
    backtrack_speech_boundaries,
    frame_rms_db,
    smooth_mask_gain,
    stabilize_crops,
)
from src.pipeline.router import R0, R1, R2, R3, R4, SINGING, route_segment
from src.pipeline.segmenter import (
    FRAME,
    SR,
    cohost_max_scores,
    cohost_panes,
    find_ced_scene_split_frame,
    split_ced_scene_transitions,
    split_timeline_from_asd,
    split_timeline_from_multiface_asd,
)
from src.pipeline import bg_vocal_sep as bgsep, run_all5 as run, stage2_denoise_pool as pool
from src.pipeline.speaker_verify import (
    build_speaker_anchor,
    classify_segment_quality,
    compute_boundary_truncation,
    detect_voiced_islands,
    evaluate_audit_alerts,
    extend_truncated_boundary,
    extract_pane_solo_islands,
    find_mixed_island_mute_spans,
    has_boundary_gate_cut,
    mute_frame_spans,
    mute_rejected_islands,
    should_reject_cohost_island,
    should_reject_island,
    verify_r4_singing_decisions,
)

SR = 48_000
FPS = 25
FRAME = SR // FPS


def test_stabilize_crops_flattens_rgb_strobe_and_preserves_steady():
    rng = np.random.default_rng(0)
    base = np.clip(120 + rng.normal(0, 20, size=(1, 112, 112)), 20, 220)
    steady = np.repeat(base, 20, axis=0).astype(np.uint8)
    out_steady = stabilize_crops(steady)
    assert out_steady.shape == steady.shape and out_steady.dtype == np.uint8
    assert np.abs(out_steady.astype(np.float32) - steady.astype(np.float32)).mean() < 1.0

    # Inject disco strobe (+/- 45 gray swing every 2 frames).
    offsets = np.array([45 if (i // 2) % 2 == 0 else -45 for i in range(20)], dtype=np.float32)[:, None, None]
    strobed = np.clip(base + offsets, 0, 255).astype(np.uint8)
    raw_mean_std = float(strobed.mean(axis=(1, 2)).std())
    fixed = stabilize_crops(strobed)
    fixed_mean_std = float(fixed.mean(axis=(1, 2)).std())
    assert raw_mean_std > 35.0 and fixed_mean_std < 1.5


def test_backtrack_recovers_onset_and_respects_silence_and_closed_mouth_guard():
    n = 100
    visible = np.ones(n, dtype=bool)
    scores = np.full(n, -2.2, dtype=np.float64)
    # Valid seed at frames 50..70, subtle onset at frames 32..49 (score -0.8 > -1.5).
    scores[50:70] = 2.0
    scores[32:50] = -0.8

    # Construct denoised audio: silence 0..31, speech 32..70 with a 1-frame plosive dip at frame 40.
    audio = np.zeros(n * FRAME, dtype=np.float32)
    t = np.arange(n * FRAME, dtype=np.float32) / SR
    tone = (0.04 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)  # ~ -31 dBFS
    audio[32 * FRAME:70 * FRAME] = tone[32 * FRAME:70 * FRAME]
    audio[40 * FRAME:41 * FRAME] = 0.0  # 1-frame (40 ms) stop closure dip

    # Without backtracking (default): collar=6 opens at frame 44, chopping 32..43.
    gated_no_bt, info_no_bt = apply_asd_soft_gate(audio, SR, visible, scores, collar_frames=6, fade_ms=0.0)
    assert info_no_bt["asd_gate_backtrack_added_frames"] == 0
    assert not gated_no_bt[32 * FRAME:44 * FRAME].any()

    # With backtracking: recovers 32..43 (plus 2-frame attack cushion -> opens at 30) and stops before 0..29 silence.
    gated_bt, info_bt = apply_asd_soft_gate(
        audio, SR, visible, scores, collar_frames=6, fade_ms=0.0, backtrack_max_frames=30
    )
    assert info_bt["asd_gate_backtrack_added_frames"] == 14  # frames 30..43
    assert gated_bt[32 * FRAME:40 * FRAME].any()
    assert not gated_bt[:30 * FRAME].any()

    # Now add loud singing at frames 20..31 while mouth is firmly closed (score = -2.2 <= -1.5 guard):
    audio[20 * FRAME:32 * FRAME] = tone[20 * FRAME:32 * FRAME]
    gated_guard, _ = apply_asd_soft_gate(
        audio, SR, visible, scores, collar_frames=6, fade_ms=0.0, backtrack_max_frames=30
    )
    # Score guard stops backtracking at frame 32 (plus 2-frame cushion -> 30), never leaking frames 20..29!
    assert not gated_guard[:30 * FRAME].any()


def test_router_fix_f_drops_live_0039_without_dropping_real_speech():
    base = dict(
        segment_id="case", valid_seed_ratio=0.08, ced_speech=0.131, ced_music=0.134,
        ced_singing=0.008, sv_has_bgm=True, room_face_count=1, face_present_ratio=1.0,
        visual_overlap_ratio=0.0, diarizen_overlap_ratio=0.0, diarizen_est_speakers=0,
    )
    # live_0039 profile -> dropped as SINGING
    r_drop = route_segment(base)
    assert r_drop["route"] == SINGING and not r_drop["keep_for_training"]

    # live_0047 profile (diarizen_est_speakers=2) -> kept as R1
    r_keep = route_segment(dict(base, ced_speech=0.177, ced_music=0.148, diarizen_est_speakers=2))
    assert r_keep["route"] == R1 and r_keep["keep_for_training"]

    # Clean speech with no BGM and low music -> R0 even if diar_spk=0
    r_clean = route_segment(dict(base, ced_speech=0.17, ced_music=0.04, sv_has_bgm=False, diarizen_est_speakers=0))
    assert r_clean["route"] == R0

    with pytest.raises(ValueError, match="diarizen_est_speakers"):
        route_segment(dict(base, diarizen_est_speakers=-1))


def test_speaker_verify_anchor_rejection_and_muting():
    # Anchor built from 4 coherent vectors + 1 outlier singer vector.
    rng = np.random.default_rng(7)
    anchor_dir = np.ones(192, dtype=np.float32)
    anchor_dir /= np.linalg.norm(anchor_dir)
    singer_dir = np.zeros(192, dtype=np.float32)
    singer_dir[0] = 1.0

    embs = np.stack([
        anchor_dir + 0.01 * rng.normal(size=192),
        anchor_dir + 0.01 * rng.normal(size=192),
        anchor_dir + 0.01 * rng.normal(size=192),
        anchor_dir + 0.01 * rng.normal(size=192),
        singer_dir,
    ]).astype(np.float32)
    meta = [dict(dur_sec=2.0, peak_db=-25.0, med_db=-35.0, ced_speech=0.7) for _ in range(5)]
    anchor, ref_db = build_speaker_anchor(embs, meta)
    assert float(anchor @ anchor_dir) > 0.98 and ref_db == pytest.approx(-35.0)

    # Calibrated rejection cases (exact s3_xinyi_0037 & live_0039 measurements)
    assert should_reject_island(0.76, 0.300, -57.6, -67.6, -42.5)[0] is True
    assert should_reject_island(1.56, 0.168, -45.5, -53.1, -42.5)[0] is True
    assert should_reject_island(2.04, 0.381, -50.0, -58.8, -45.0)[0] is True
    assert should_reject_island(0.32, 0.185, -54.5, -55.7, -45.0)[0] is True
    # Genuine streamer islands must be preserved
    assert should_reject_island(1.96, 0.637, -26.2, -48.5, -42.5)[0] is False
    assert should_reject_island(1.80, 0.673, -31.4, -44.0, -42.5)[0] is False
    assert should_reject_island(2.64, 0.749, -33.3, -45.1, -45.0)[0] is False
    assert should_reject_island(3.44, 0.389, -24.6, -32.8, -45.0)[0] is False
    # Short sniff/cough near normal loudness is NOT rejected
    assert should_reject_island(0.24, 0.170, -40.0, -45.4, -42.5)[0] is False

    # Verify island detection + selective muting preserves kept burst and zeroes rejected burst
    n_frames = 100
    audio = np.zeros(n_frames * FRAME, dtype=np.float32)
    t = np.arange(n_frames * FRAME, dtype=np.float32) / SR
    tone = (0.05 * np.sin(2 * np.pi * 300.0 * t)).astype(np.float32)
    audio[10 * FRAME:30 * FRAME] = tone[10 * FRAME:30 * FRAME]  # rejected burst
    audio[40 * FRAME:42 * FRAME] = 0.001 * tone[40 * FRAME:42 * FRAME]  # sub-threshold singing tail
    audio[60 * FRAME:85 * FRAME] = tone[60 * FRAME:85 * FRAME]  # kept burst
    islands = detect_voiced_islands(audio, SR, thr_db=-60.0)
    assert len(islands) == 2
    muted = mute_rejected_islands(audio, SR, islands, [True, False], fade_ms=0.0)
    assert not muted[10 * FRAME:30 * FRAME].any()
    assert not muted[40 * FRAME:42 * FRAME].any()  # sub-threshold bleed also zeroed
    np.testing.assert_allclose(muted[60 * FRAME:85 * FRAME], audio[60 * FRAME:85 * FRAME], atol=1e-6)

    # All rejected -> exact zeros
    all_zero = mute_rejected_islands(audio, SR, islands, [True, True], fade_ms=40.0)
    assert not all_zero.any()


def test_independent_asr_truncation_and_audit_alerts():
    # live_0024 missing '尊'
    d24 = compute_boundary_truncation("尊嘟吗？那老师你给我点个关注吧", "嘟吗，那老师你给我点个关注吧")
    assert d24["onset_del_chars"] == 1 and d24["onset_del_text"] == "尊"

    # live_0032 missing '到底是谁说'
    d32 = compute_boundary_truncation("到底是谁说的七点钟开播流量会好", "的七点钟开播流量会好")
    assert d32["onset_del_chars"] == 5 and d32["onset_del_text"] == "到底是谁说"

    # Clean exact match (only punctuation differs)
    d_ok = compute_boundary_truncation("尊嘟吗？那老师你给我点个关注吧！", "尊嘟吗那老师你给我点个关注吧")
    assert d_ok["onset_del_chars"] == 0 and d_ok["del_chars"] == 0

    alerts_bad = evaluate_audit_alerts(dict(
        asr=d24,
        speaker=dict(post_min_sim=0.28),
        clean=dict(ced_music=0.18, ced_singing=0.02, cal_lip_drop=0.20),
    ))
    assert set(alerts_bad) == {
        "onset_truncation", "low_speaker_sim", "high_music_residual", "high_singing_residual", "high_lip_drop"
    }

    alerts_good = evaluate_audit_alerts(dict(
        asr=d_ok,
        speaker=dict(post_min_sim=0.73),
        clean=dict(ced_music=0.02, ced_singing=0.001, cal_lip_drop=0.02),
    ))
    assert alerts_good == []


def test_sliding_mixed_island_trimmer_and_8gpu_allocation():
    # live_0027 profile: 140 frames (5.6s) male singer (sim=0.08) abutting 190 frames streamer (sim=0.52)
    fmax = np.concatenate([np.full(140, 0.08, dtype=np.float32), np.full(190, 0.52, dtype=np.float32)])
    fdb = np.full(330, -40.0, dtype=np.float32)
    spans = find_mixed_island_mute_spans(fmax, fdb, ref_med_db=-45.0)
    assert spans == [(0, 140)]

    # live_0029 profile: 20 quiet edge frames (sim=0.34, -68 dB) + 40 singer frames (sim=0.14) + 80 streamer frames (sim=0.55) + 15 sigh frames (sim=0.25)
    fmax29 = np.concatenate([
        np.full(20, 0.34, dtype=np.float32),
        np.full(40, 0.14, dtype=np.float32),
        np.full(80, 0.55, dtype=np.float32),
        np.full(15, 0.25, dtype=np.float32),
    ])
    fdb29 = np.concatenate([
        np.full(20, -68.0, dtype=np.float32),
        np.full(40, -53.0, dtype=np.float32),
        np.full(80, -47.0, dtype=np.float32),
        np.full(15, -60.0, dtype=np.float32),
    ])
    # Quiet left edge merges into singer mute [0, 60), while 15-frame (<25) sigh at right is preserved!
    assert find_mixed_island_mute_spans(fmax29, fdb29, ref_med_db=-45.0) == [(0, 60)]

    # Mute spans zeros [0, 60) and leaves [65, 155) intact
    audio = np.ones(155 * FRAME, dtype=np.float32) * 0.1
    out = mute_frame_spans(audio, SR, [(0, 60)], fade_ms=0.0)
    assert not out[:60 * FRAME].any()
    np.testing.assert_allclose(out[60 * FRAME:], 0.1, atol=1e-6)

    # 8-GPU allocation uses all 8 GPUs and allows R3 up to 2 cards
    assert run.parse_gpus('0,1,2,3,4,5,6,7') == tuple(range(8))
    assert run.parse_videos('s5_sing') == ('s5_sing',)
    with pytest.raises(ValueError):
        run.parse_gpus('0,8')
    with pytest.raises(ValueError):
        run.parse_videos('s5_sing,s5_sing')
    rows = [
        *[dict(duration_sec=11.0, route=R1) for _ in range(42)],
        *[dict(duration_sec=11.0, route=R2) for _ in range(15)],
        *[dict(duration_sec=11.0, route=R3) for _ in range(10)],
    ]
    _, cards8 = pool.allocation(rows, gpus=tuple(range(8)))
    assert sorted(sum(cards8.values(), [])) == list(range(8))
    assert len(cards8[R3]) == 2

    # Read-only omitted_streamer_speech audit alert fires when omitted_target_islands is non-empty
    alerts_omit = evaluate_audit_alerts(dict(
        asr=dict(clean_chars=4, onset_del_chars=0, offset_del_chars=0),
        speaker=dict(post_min_sim=0.72, omitted_target_islands=[dict(start_sec=2.56, end_sec=3.52, sim=0.651)]),
        clean=dict(ced_music=0.05, ced_singing=0.003, cal_lip_drop=0.0),
    ))
    assert alerts_omit == ["omitted_streamer_speech"]

    # Unambiguous 3-tier classification: clean | review | drop
    v_clean = classify_segment_quality(
        dict(route=R1, keep_for_training=True, flags=["multi_speaker_separated", "campp_partial_mute"]),
        dict(alerts=["high_lip_drop"]),
    )
    assert v_clean["training_tier"] == "clean" and v_clean["hard_issues"] == []

    v_review_alert = classify_segment_quality(
        dict(route=R2, keep_for_training=True, flags=["campp_partial_mute"]),
        dict(alerts=["low_speaker_sim", "high_lip_drop"]),
    )
    assert v_review_alert["training_tier"] == "review" and v_review_alert["hard_issues"] == ["low_speaker_sim"]

    v_review_border = classify_segment_quality(
        dict(route=R2, keep_for_training=True, flags=["borderline_singing"]),
        dict(alerts=[]),
    )
    assert v_review_border["training_tier"] == "review" and v_review_border["hard_issues"] == ["borderline_singing"]

    v_drop = classify_segment_quality(
        dict(route=SINGING, keep_for_training=False, flags=["singing_or_bgm_only"]),
        None,
    )
    assert v_drop["training_tier"] == "drop"


def test_r4_live_singing_routing_and_audit():
    # Streamer singing live on camera (s5_sing_0019 profile) -> R4_SINGING_VOCAL
    base = dict(
        segment_id="s5_sing_0019",
        valid_seed_ratio=0.89,
        asd_score_mean=2.82,
        face_present_ratio=1.0,
        room_face_count=1,
        visual_overlap_ratio=0.0,
        diarizen_overlap_ratio=0.0,
        diarizen_est_speakers=1,
        ced_speech=0.004,
        ced_music=0.80,
        ced_singing=0.074,
        sv_has_bgm=True,
    )
    r_sing = route_segment(base)
    assert r_sing["route"] == R4 and r_sing["content_type"] == "singing" and r_sing["keep_for_training"]
    assert "live_singing_vocal" in r_sing["flags"]

    # Background singing while streamer is NOT singing (s5_sing_0004 / live_0039 profile) -> dropped as SINGING
    r_bgm = route_segment(dict(base, segment_id="s5_sing_0004", valid_seed_ratio=0.07, asd_score_mean=-0.88))
    assert r_bgm["route"] == SINGING and r_bgm["content_type"] == "drop" and not r_bgm["keep_for_training"]

    # R4 clean acapella singing triggers AudioSet Music/Singing legitimately -> 0 alerts when instrument is low
    al_ok = evaluate_audit_alerts(dict(
        route=R4,
        asr=dict(clean_chars=12, onset_del_chars=0, offset_del_chars=0),
        speaker={},
        clean=dict(ced_music=0.35, ced_singing=0.04, ced_instrument=0.0014, cal_lip_drop=0.02),
    ))
    assert al_ok == []
    assert classify_segment_quality(r_sing, dict(alerts=al_ok))["training_tier"] == "clean"

    # R4 with accompaniment instrument bleed -> high_instrument_residual -> review
    al_inst = evaluate_audit_alerts(dict(
        route=R4,
        asr=dict(clean_chars=12, onset_del_chars=0, offset_del_chars=0),
        speaker={},
        clean=dict(ced_music=0.60, ced_singing=0.05, ced_instrument=0.03, cal_lip_drop=0.02),
    ))
    assert al_inst == ["high_instrument_residual"]
    assert classify_segment_quality(r_sing, dict(alerts=al_inst))["training_tier"] == "review"

    # 8-GPU allocation assigns GPUs cleanly when R4 is active alongside R1/R2
    _, cards = pool.allocation(
        [dict(duration_sec=12.0, route=R1)] * 5 + [dict(duration_sec=12.0, route=R2)] * 15 + [dict(duration_sec=12.0, route=R4)] * 18,
        gpus=tuple(range(8)),
    )
    assert len(cards[R4]) >= 1 and sorted(sum(cards.values(), [])) == list(range(8))

    # diar_spk == 0 (live_0039 weak BGM profile) must NEVER route to R4 even if valid_seed_ratio >= 0.35
    r_39 = route_segment(dict(base, segment_id="live_0039", valid_seed_ratio=0.48, asd_score_mean=0.11,
                              ced_speech=0.13, ced_music=0.13, ced_singing=0.008, diarizen_est_speakers=0))
    assert r_39["route"] == SINGING and not r_39["keep_for_training"]

    # Strong continuous live singing where speech-only DiariZen outputs 0 (s5_sing_0042 profile) -> R4!
    r_42 = route_segment(dict(base, segment_id="s5_sing_0042", valid_seed_ratio=0.83, asd_score_mean=1.59,
                              opened_asd_score_mean=1.82, valid_seed_frame_count=253, diarizen_est_speakers=0))
    assert r_42["route"] == R4 and r_42["keep_for_training"]

    # Short soft outro diluted by 1.0s pre-pad (s5_sing_0058 profile) still enters Stage 0 R4 via opened_asd_score_mean!
    r_58 = route_segment(dict(base, segment_id="s5_sing_0058", valid_seed_ratio=0.31, asd_score_mean=-0.18,
                              opened_asd_score_mean=0.48, valid_seed_frame_count=28, diarizen_est_speakers=1))
    assert r_58["route"] == R4 and r_58["keep_for_training"]


def test_verify_r4_singing_decisions_separates_live_singing_from_chewing_and_male_bgm():
    # Construct unit vectors in 4D with controlled cosine similarities:
    # speech_anchor = [1, 0, 0, 0]
    # streamer_sing = [0.26, 0.9656, 0, 0] (sim to speech = 0.26)
    # streamer_outro = [0.18, 0.78, 0.599, 0] (sim to speech = 0.18, sim to sing ~ 0.80)
    # male_bgm      = [0.12, 0.22, 0.0, 0.968] (sim to speech = 0.12, sim to sing ~ 0.24)
    sa = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v_core = np.array([0.26, 0.9656, 0.0, 0.0], dtype=np.float32)
    v_outro = np.array([0.18, 0.78, 0.599, 0.0], dtype=np.float32)
    v_male = np.array([0.12, 0.22, 0.0, 0.968], dtype=np.float32)

    # Case 1: s5_sing-like video (core singing + soft outro + 2 male BGM segments)
    metrics_s5 = [
        dict(segment_id="s5_core1", duration_sec=12.0, den_asd_mean=2.37, den_asd_p90=4.42, has_signal=True),
        dict(segment_id="s5_core2", duration_sec=11.0, den_asd_mean=2.65, den_asd_p90=4.19, has_signal=True),
        dict(segment_id="s5_outro", duration_sec=3.1, den_asd_mean=0.20, den_asd_p90=1.25, has_signal=True),
        dict(segment_id="s5_male1", duration_sec=3.2, den_asd_mean=0.59, den_asd_p90=2.11, has_signal=True),
        dict(segment_id="s5_male2", duration_sec=4.0, den_asd_mean=-0.23, den_asd_p90=1.13, has_signal=True),
    ]
    embs_s5 = np.stack([v_core, v_core, v_outro, v_male, v_male])
    dec_s5 = verify_r4_singing_decisions(metrics_s5, embs_s5, sa)
    assert dec_s5["s5_core1"]["verified"] and dec_s5["s5_core1"]["mode"] == "core"
    assert dec_s5["s5_core2"]["verified"] and dec_s5["s5_core2"]["mode"] == "core"
    assert dec_s5["s5_outro"]["verified"] and dec_s5["s5_outro"]["mode"] == "singing_anchor"
    assert not dec_s5["s5_male1"]["verified"] and dec_s5["s5_male1"]["mode"] == "rejected"
    assert not dec_s5["s5_male2"]["verified"] and dec_s5["s5_male2"]["mode"] == "rejected"

    # Case 2: s3_xinyi-like eating/chewing video with studio pop BGM -> 0 core -> all rejected!
    metrics_s3 = [
        dict(segment_id="s3_eat1", duration_sec=13.8, den_asd_mean=0.56, den_asd_p90=1.49, has_signal=True),
        dict(segment_id="s3_eat2", duration_sec=11.6, den_asd_mean=0.76, den_asd_p90=1.50, has_signal=True),
        dict(segment_id="s3_eat3", duration_sec=5.3, den_asd_mean=0.46, den_asd_p90=0.87, has_signal=True),
    ]
    embs_s3 = np.stack([v_core, v_core, v_core])
    dec_s3 = verify_r4_singing_decisions(metrics_s3, embs_s3, sa)
    assert all(not d["verified"] for d in dec_s3.values())

    # Case 3: Pure-singing video with no speech segments (speech_anchor=None)
    dec_nosp = verify_r4_singing_decisions(
        [
            dict(segment_id="pure_sing", duration_sec=12.0, den_asd_mean=2.1, den_asd_p90=4.0, has_signal=True),
            dict(segment_id="pure_chew", duration_sec=8.0, den_asd_mean=0.6, den_asd_p90=1.4, has_signal=True),
        ],
        np.stack([v_core, v_male]),
        None,
    )
    assert dec_nosp["pure_sing"]["verified"] and not dec_nosp["pure_chew"]["verified"]

    # singing_unverified_dropped maps to unambiguous drop tier
    v_drop_r4 = classify_segment_quality(
        dict(route=SINGING, keep_for_training=False, flags=["singing_unverified_dropped"]),
        None,
    )
    assert v_drop_r4["training_tier"] == "drop"


def test_split_timeline_from_asd_utterance_aligned():
    # 20 s video (500 frames): 10 s closed-mouth BGM, 3.4 s speech (frames 250..335),
    # 0.8 s short breath pause (335..355 -> merged!), 2.0 s speech (355..405), 3.8 s silence
    n_frames = 500
    total_samples = n_frames * FRAME + 512  # non-multiple of FRAME to verify sample-exact tail
    vis = np.ones(n_frames + 1, dtype=np.bool_)
    sc = np.full(n_frames + 1, -2.5, dtype=np.float32)
    sc[250:335] = 3.5
    sc[355:405] = 2.8
    # Camera-off blackout at frames 40..80 with zero valid_seed must remain inactive!
    vis[40:80] = False
    sc[40:80] = 0.0

    rows = split_timeline_from_asd(vis, sc, total_samples, "test_vid")
    assert rows[0]["start_sample"] == 0 and rows[-1]["end_sample"] == total_samples
    for a, b in zip(rows, rows[1:]):
        assert a["end_sample"] == b["start_sample"] and b["start_sample"] % FRAME == 0

    active = [r for r in rows if r["is_visual_active"]]
    inactive = [r for r in rows if not r["is_visual_active"]]
    assert len(active) == 1
    assert active[0]["start_sec"] <= 250 / 25 and active[0]["end_sec"] >= 405 / 25
    assert any(not r["is_visual_active"] and r["start_sec"] == 0.0 and r["end_sec"] >= 8.0 for r in inactive)
    assert len(inactive) >= 2

    # Long continuous 45 s speech run splits cleanly <= 30 s at ASD valley in [15 s, 30 s]
    n2 = 45 * FPS
    vis2 = np.ones(n2, dtype=np.bool_)
    sc2 = np.full(n2, 2.5, dtype=np.float32)
    sc2[22 * FPS:22 * FPS + 5] = 0.6
    rows2 = split_timeline_from_asd(vis2, sc2, n2 * FRAME, "long_vid")
    assert all(r["duration_sec"] <= 30.0 + 1e-6 for r in rows2)
    assert len([r for r in rows2 if r["is_visual_active"]]) == 2
    assert 21.5 <= rows2[0]["end_sec"] <= 22.5

    # smooth_mask_gain edge-pads active boundaries so adjacent kept segments stitch with unity gain (no -6 dB dip)
    mask_all_true = np.ones(25, dtype=np.bool_)
    gain = smooth_mask_gain(mask_all_true, 25 * FRAME, SR, fade_ms=80.0, floor_db=None)
    np.testing.assert_allclose(gain, 1.0, atol=1e-6)


def test_build_spotcheck_page_with_full_videos_timeline(tmp_path):
    import json
    from src.pipeline.build_spotcheck_page import build_spotcheck_page

    pack = tmp_path / "spotcheck_pack"
    (pack / "seg_0001").mkdir(parents=True)
    (pack / "full_media" / "demo").mkdir(parents=True)
    for rel in ("seg_0001/video.mp4", "seg_0001/raw.flac", "seg_0001/routed_clean.flac",
                "full_media/demo/video.mp4", "full_media/demo/raw.m4a", "full_media/demo/clean.m4a"):
        (pack / rel).write_bytes(b"ok")
    (tmp_path / "pipeline_report.json").write_text(json.dumps({
        "seconds": {"steady_compute": 10.0, "through_stitch": 12.0},
        "physical_gpus": [0], "duration_sec": 30.0, "segments": 3, "kept": 2,
        "tracks": {"demo": {}}, "calibration": {"raw": {"gain_db": 0.0}, "clean": {"gain_db": 0.0}},
    }), encoding="utf-8")
    (pack / "manifest.jsonl").write_text(json.dumps({
        "video_id": "demo", "segment_id": "seg_0001", "start_sec": 0.0, "end_sec": 10.0, "duration_sec": 10.0,
        "route": R1, "keep_for_training": True, "flags": [], "valid_seed_ratio": 0.8, "asd_gate_open_ratio": 0.9,
        "visual_overlap_ratio": 0.0, "ced_music": 0.1, "ced_speech": 0.8, "sv_text": "你好",
        "video": "seg_0001/video.mp4", "raw": "seg_0001/raw.flac", "routed_clean": "seg_0001/routed_clean.flac",
    }) + "\n", encoding="utf-8")
    (pack / "full_videos.json").write_text(json.dumps([{
        "video_id": "demo", "duration_sec": 30.0, "width": 360, "height": 202,
        "video": "full_media/demo/video.mp4", "raw": "full_media/demo/raw.m4a", "clean": "full_media/demo/clean.m4a",
        "video_bytes": 1000, "raw_bytes": 1000, "clean_bytes": 500,
        "segments": [
            {"segment_id": "seg_0001", "start_sec": 0.0, "end_sec": 10.0, "duration_sec": 10.0, "route": R1,
             "content_type": "speech", "training_tier": "clean", "tier_label_zh": "✅ 可直接训练",
             "hard_issues": [], "hard_issues_zh": [], "info_notes_zh": [], "sv_raw_text": "你好", "sv_clean_text": "你好"},
            {"segment_id": "seg_0002", "start_sec": 10.0, "end_sec": 20.0, "duration_sec": 10.0, "route": R2,
             "content_type": "speech", "training_tier": "review", "tier_label_zh": "⚠️ 异常·建议过滤",
             "hard_issues": ["low_speaker_sim"], "hard_issues_zh": ["声纹偏低"], "info_notes_zh": [], "sv_raw_text": "", "sv_clean_text": ""},
            {"segment_id": "seg_0003", "start_sec": 20.0, "end_sec": 30.0, "duration_sec": 10.0, "route": SINGING,
             "content_type": "drop", "training_tier": "drop", "tier_label_zh": "❌ 已自动剔除",
             "hard_issues": [], "hard_issues_zh": ["纯唱歌或纯BGM"], "info_notes_zh": [], "sv_raw_text": "", "sv_clean_text": ""},
        ],
    }]), encoding="utf-8")
    page = build_spotcheck_page(tmp_path)
    html = page.read_text(encoding="utf-8")
    assert "full-video-workbench" in html and "fv-timeline" in html and "full_media/demo/video.mp4" in html


def test_ced_scene_split_and_r4_speech_max_guard():
    # s3_xinyi_0002 profile: 28 s run with speech in [15..25 s] and pop music-only in [25..39 s]
    sp_wins = [0.17, 0.29, 0.60, 0.65, 0.65, 0.60, 0.11, 0.05, 0.12, 0.02, 0.01, 0.01, 0.01]
    mu_wins = [0.64, 0.36, 0.20, 0.23, 0.29, 0.36, 0.58, 0.62, 0.60, 0.66, 0.76, 0.76, 0.79]
    n_frames = 28 * FPS
    scores = np.full(n_frames + 300, 1.2, dtype=np.float32)
    scores[300 + 340] = -0.3  # valley right around 13.6 s into segment (~24.8 s)
    cut = find_ced_scene_split_frame(sp_wins, mu_wins, scores, 300, 300 + n_frames)
    assert cut == 300 + 340

    # Pure singing (no speech windows) must NEVER split!
    assert find_ced_scene_split_frame([0.01] * 11, [0.80] * 11, scores, 300, 300 + 25 * FPS) is None
    # Pure speech (no music-only block) must NEVER split!
    assert find_ced_scene_split_frame([0.75] * 11, [0.15] * 11, scores, 300, 300 + 25 * FPS) is None

    # split_ced_scene_transitions preserves sample-exact timeline and reports rescan_rows
    row_long = dict(video_id="s3", segment_id="s3_0001", start_sample=300 * FRAME,
                    end_sample=(300 + n_frames) * FRAME, total_samples=(300 + n_frames) * FRAME,
                    start_sec=12.0, end_sec=40.0, duration_sec=28.0, is_visual_active=True)
    ced_map = {"s3_0001": dict(ced_speech_windows=sp_wins, ced_music_windows=mu_wins)}
    new_rows, unchanged, rescan = split_ced_scene_transitions([row_long], ced_map, {"s3": dict(scores=scores)})
    assert len(new_rows) == 2 and len(rescan) == 2 and unchanged == {}
    assert new_rows[0]["end_sample"] == new_rows[1]["start_sample"] == (300 + 340) * FRAME

    # ced_speech_max >= 0.45 (s5_sing_0006 profile) must NEVER route to R4_SINGING_VOCAL!
    r_hybrid = route_segment(dict(
        segment_id="s5_sing_0006", valid_seed_ratio=0.50, asd_score_mean=0.90, opened_asd_score_mean=1.20,
        face_present_ratio=1.0, room_face_count=1, visual_overlap_ratio=0.0, diarizen_overlap_ratio=0.0,
        diarizen_est_speakers=1, ced_speech=0.27, ced_speech_max=0.64, ced_music=0.55, ced_singing=0.01, sv_has_bgm=True,
    ))
    assert r_hybrid["route"] == R2 and r_hybrid["content_type"] == "speech"


def test_extend_truncated_boundary_recovers_onset_and_stop_closure_offset_preserving_internal_mute():
    n_frames = 100  # 4.0 s
    n_samples = n_frames * FRAME
    t = np.arange(n_samples, dtype=np.float32) / SR
    ug = (0.1 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    # Silence outside [10..86), plus an 80 ms (2-frame) consonant stop closure at [75..77) before offset word [77..86)
    ug[:10 * FRAME] = 0.0
    ug[75 * FRAME:77 * FRAME] = 0.0
    ug[86 * FRAME:] = 0.0
    # Clean was truncated to [20..75) and had an internal CAM++ muted island at [40..50)
    cln = ug.copy()
    cln[:20 * FRAME] = 0.0
    cln[40 * FRAME:50 * FRAME] = 0.0
    cln[75 * FRAME:] = 0.0
    den_scores = np.full(n_frames, -1.7, dtype=np.float32)  # below -1.5 but above -2.5 repair guard
    den_scores[20:75] = 1.5

    cand, on_add, off_add, new_lo, new_hi = extend_truncated_boundary(
        cln, ug, den_scores, repair_onset=True, repair_offset=True
    )
    assert cand is not None and on_add >= 10 and off_add >= 11
    assert new_lo <= 10 and new_hi >= 86
    # Recovered onset [11..19) and offset [78..85) now have strong signal, while internal CAM++ mute [41..49) stays zero!
    assert np.abs(cand[12 * FRAME:18 * FRAME]).max() > 0.05
    assert np.abs(cand[78 * FRAME:85 * FRAME]).max() > 0.05
    assert not cand[41 * FRAME:49 * FRAME].any()


def test_multiface_segmentation_and_plan_a_routing():
    # 16 s synthetic multi-face timeline (400 frames):
    # [0..50): co-host solo (S2); [50..160): target solo (S1); [160..220): overlap (S3);
    # [220..280): co-host solo (S2); [280..360): target solo (S1); [360..400): all quiet (S0)
    n_frames = 400
    total_samples = n_frames * FRAME
    t_vis = np.ones(n_frames, dtype=np.bool_)
    t_sc = np.full(n_frames, -1.2, dtype=np.float32)
    t_sc[50:220] = 1.6
    t_sc[280:360] = 1.5
    l_vis = np.ones(n_frames, dtype=np.bool_)
    l_sc = np.full(n_frames, -1.5, dtype=np.float32)
    l_sc[0:45] = 3.2
    l_sc[160:275] = 4.1
    cache = dict(visible=t_vis, scores=t_sc, lower_visible=l_vis, lower_scores=l_sc)
    assert cohost_panes(cache) == ("lower",)
    cmax = cohost_max_scores(cache)
    assert cmax is not None and cmax.shape == (n_frames,) and float(cmax[180]) > 4.0

    rows = split_timeline_from_multiface_asd(cache, total_samples, "mf_demo")
    assert rows[0]["start_sample"] == 0 and rows[-1]["end_sample"] == total_samples
    for a, b in zip(rows, rows[1:]):
        assert a["end_sample"] == b["start_sample"]
    states = [r["multi_face_state"] for r in rows if r["is_visual_active"]]
    assert states == ["solo_target", "overlap", "solo_target"], states

    # Plan A routing: solo_target without audio overlap -> native R1 + multi_face_solo -> clean!
    base = dict(
        segment_id="mf_1", valid_seed_ratio=0.70, asd_score_mean=1.2, opened_asd_score_mean=1.4,
        face_present_ratio=1.0, room_face_count=2, visual_overlap_ratio=0.0, diarizen_overlap_ratio=0.0,
        diarizen_est_speakers=1, ced_speech=0.75, ced_speech_max=0.85, ced_music=0.12, ced_singing=0.0, sv_has_bgm=False,
    )
    r_solo = route_segment(dict(base, multi_face_state="solo_target"))
    assert r_solo["route"] == R1 and "multi_face_solo" in r_solo["flags"] and "cohost_overlap" not in r_solo["flags"]
    assert classify_segment_quality(r_solo)["training_tier"] == "clean"

    # Solo with DiariZen overlap conflict -> escalate to R3 + cohost_overlap -> review!
    r_conflict = route_segment(dict(base, multi_face_state="solo_target", diarizen_overlap_ratio=0.12))
    assert r_conflict["route"] == R3 and "cohost_overlap" in r_conflict["flags"]
    assert classify_segment_quality(r_conflict)["training_tier"] == "review"

    # Visual overlap (S3) -> R3 + cohost_overlap -> review (never clean)!
    r_ov = route_segment(dict(base, multi_face_state="overlap", visual_overlap_ratio=0.40))
    assert r_ov["route"] == R3 and "cohost_overlap" in r_ov["flags"]
    verdict = classify_segment_quality(r_ov)
    assert verdict["training_tier"] == "review" and "多人重叠·建议过滤" in verdict["hard_issues_zh"]


def test_asd_gate_cohost_block_and_competitive_speaker_rejection():
    # Target speaks [20..40), closed [40..80) while co-host speaks strongly [40..80)
    n_frames = 80
    n_samples = n_frames * FRAME
    t = np.arange(n_samples, dtype=np.float32) / SR
    audio = (0.12 * np.sin(2 * np.pi * 350.0 * t)).astype(np.float32)
    vis = np.ones(n_frames, dtype=np.bool_)
    scores = np.full(n_frames, -1.0, dtype=np.float32)
    scores[20:40] = 1.5
    cohost = np.full(n_frames, -1.5, dtype=np.float32)
    cohost[40:80] = 4.2

    # Without cohost_scores (old single-face behavior), collar + backtrack leaks deep into [40..60)
    gated_old, _ = apply_asd_soft_gate(
        audio, SR, vis, scores, collar_frames=6, backtrack_max_frames=15, backtrack_right_max_frames=15,
    )
    assert np.abs(gated_old[44 * FRAME:52 * FRAME]).max() > 0.05

    # With cohost_scores (new multi-face competitive gate), closed-mouth co-host frames [40..80) are hard-muted!
    gated_new, info = apply_asd_soft_gate(
        audio, SR, vis, scores, collar_frames=6, backtrack_max_frames=15, backtrack_right_max_frames=15,
        cohost_scores=cohost,
    )
    assert info["asd_gate_cohost_blocked_frames"] >= 6
    assert np.abs(gated_new[43 * FRAME:75 * FRAME]).max() < 1e-3
    assert np.abs(gated_new[25 * FRAME:35 * FRAME]).max() > 0.05

    # Competitive CAM++ margin: s1_xiaoyu_0025 (tgt=0.28, cohost=0.53) rejected; real target (tgt=0.68, cohost=0.35) kept
    assert should_reject_cohost_island(0.28, 0.53) == (True, "cohost_speaker_mismatch")
    assert should_reject_cohost_island(0.68, 0.35) == (False, "")
    assert should_reject_cohost_island(0.22, 0.25) == (False, "")  # low cohost confidence -> handled by standard rule

    # extend_truncated_boundary must stop at cohost_scores >= 0.0
    cln = audio.copy()
    cln[40 * FRAME:] = 0.0
    cand, _, off_add, _, _ = extend_truncated_boundary(
        cln, audio, scores, repair_onset=False, repair_offset=True, cohost_scores=cohost,
    )
    assert cand is None and off_add == 0

    # Zero-cut truncation guard (live_0057 profile): clean == ungated at onset -> False; real cut -> True
    assert not has_boundary_gate_cut(audio, audio, "onset")
    assert not has_boundary_gate_cut(audio, audio, "offset")
    cut_onset = audio.copy()
    cut_onset[:12 * FRAME] = 0.0
    assert has_boundary_gate_cut(cut_onset, audio, "onset")
    assert not has_boundary_gate_cut(cut_onset, audio, "offset")

    # Solo island extractor isolates pure solo runs cleanly
    solo = extract_pane_solo_islands(audio, vis, scores, [(vis, cohost)])
    assert len(solo) == 1 and solo[0]["start_frame"] == 20 and solo[0]["end_frame"] == 40


def test_low_speaker_sim_alert_exempts_brief_normal_interjections_only():
    base = dict(route=R2, asr={"clean_chars": 10}, clean={"ced_music": 0.01, "ced_singing": 0.0, "cal_lip_drop": 0.0})
    # s2_lanlan_0007 profile: 0.24 s '嗯' (sim=0.343) alongside strong 0.77 main island -> no false alert
    al_ok = evaluate_audit_alerts(dict(base, speaker={
        "post_min_sim": 0.3433,
        "islands": [
            {"dur_sec": 1.40, "sim": 0.773, "rejected": False},
            {"dur_sec": 0.24, "sim": 0.3433, "rejected": False},
        ],
    }))
    assert "low_speaker_sim" not in al_ok

    # Extreme short non-target blip (sim < 0.25) -> still flagged!
    al_blip = evaluate_audit_alerts(dict(base, speaker={
        "post_min_sim": 0.20,
        "islands": [
            {"dur_sec": 1.40, "sim": 0.85, "rejected": False},
            {"dur_sec": 0.32, "sim": 0.20, "rejected": False},
        ],
    }))
    assert "low_speaker_sim" in al_blip

    # Long island >= 0.45 s with sim < 0.35 (s5_sing_0064 profile) -> still flagged!
    al_long = evaluate_audit_alerts(dict(base, speaker={
        "post_min_sim": 0.30,
        "islands": [
            {"dur_sec": 1.40, "sim": 0.81, "rejected": False},
            {"dur_sec": 0.48, "sim": 0.30, "rejected": False},
        ],
    }))
    assert "low_speaker_sim" in al_long

    # Only short islands in entire segment (s1_xiaoyu_0028 profile) -> strict 0.35 applies!
    al_only_short = evaluate_audit_alerts(dict(base, speaker={
        "post_min_sim": 0.28,
        "islands": [{"dur_sec": 0.32, "sim": 0.28, "rejected": False}],
    }))
    assert "low_speaker_sim" in al_only_short


def test_bg_vocal_sep_selection_rms_match_and_anti_deletion_guard():
    rows = [
        dict(segment_id="s5_0027", route=R2, room_face_count=1, diarizen_est_speakers=2, ced_music=0.39, sv_has_bgm=True),
        dict(segment_id="s5_clean_r2", route=R2, room_face_count=1, diarizen_est_speakers=2, ced_music=0.40, sv_has_bgm=True),
        dict(segment_id="s5_r1", route=R1, room_face_count=1, diarizen_est_speakers=2, ced_music=0.35, sv_has_bgm=True),
        dict(segment_id="s1_mf", route=R2, room_face_count=3, diarizen_est_speakers=2, ced_music=0.40, sv_has_bgm=True),
        dict(segment_id="s5_1spk", route=R2, room_face_count=1, diarizen_est_speakers=1, ced_music=0.42, sv_has_bgm=True),
    ]
    spk = {r["segment_id"]: dict(all_muted=False) for r in rows}
    fine = {
        "s5_0027": dict(win_n=84, low_wins=21, low_ratio=0.25, mean_sim=0.47),
        "s5_clean_r2": dict(win_n=30, low_wins=2, low_ratio=0.07, mean_sim=0.55),
        "s5_r1": dict(win_n=40, low_wins=15, low_ratio=0.38, mean_sim=0.40),
        "s1_mf": dict(win_n=40, low_wins=15, low_ratio=0.38, mean_sim=0.40),
        "s5_1spk": dict(win_n=40, low_wins=15, low_ratio=0.38, mean_sim=0.40),
    }
    picked = bgsep.select_bg_vocal_sep_candidates(rows, spk, fine)
    assert [r["segment_id"] for r in picked] == ["s5_0027"]

    # RMS matching eliminates +8.5 dB USEF volume jump cleanly
    n_frames = 50
    t = np.arange(n_frames * FRAME, dtype=np.float32) / SR
    ref = (0.04 * np.sin(2 * np.pi * 300.0 * t)).astype(np.float32)
    louder = (0.11 * np.sin(2 * np.pi * 300.0 * t)).astype(np.float32)
    active = np.ones(n_frames, dtype=np.bool_)
    matched, scale = bgsep.match_active_rms(ref, louder, active)
    assert 0.30 < scale < 0.42
    assert abs(float(np.sqrt(np.mean(matched**2))) - float(np.sqrt(np.mean(ref**2)))) < 1e-3

    # Anti-deletion + purity acceptance guard
    old_st = dict(low_wins=21, mean_sim=0.47)
    good_st = dict(low_wins=5, mean_sim=0.53)
    assert bgsep.should_accept_bg_vocal_sep(old_st, good_st, 61, 61, has_signal=True) == (True, "accepted")
    # Rejects if target words were deleted (>15% char loss)
    acc, reason = bgsep.should_accept_bg_vocal_sep(old_st, good_st, 61, 45, has_signal=True)
    assert not acc and reason.startswith("asr_char_drop")
    # Rejects if purity did not improve
    assert bgsep.should_accept_bg_vocal_sep(old_st, dict(low_wins=21, mean_sim=0.53), 61, 61, has_signal=True)[0] is False
    # Rejects if mean_sim degraded noticeably
    assert bgsep.should_accept_bg_vocal_sep(old_st, dict(low_wins=10, mean_sim=0.42), 61, 61, has_signal=True)[0] is False
    # Rejects empty audio
    assert bgsep.should_accept_bg_vocal_sep(old_st, good_st, 61, 61, has_signal=False) == (False, "empty_output")

    # Quality tag maps cleanly to pass/clean
    verdict = classify_segment_quality(dict(route=R2, keep_for_training=True, flags=["bg_vocal_separated"]))
    assert verdict["training_tier"] == "clean" and "已做背景原唱分离" in verdict["info_notes_zh"]


def test_single_gpu_allocation_and_sequential_wave_timing():
    from src.pipeline import run_all5, stage2_denoise_pool as pool

    rows = [
        dict(segment_id="a1", route=R1, duration_sec=10.0, start_sample=0, end_sample=10 * SR, total_samples=43 * SR),
        dict(segment_id="a2", route=R2, duration_sec=20.0, start_sample=10 * SR, end_sample=30 * SR, total_samples=43 * SR),
        dict(segment_id="a3", route=R3, duration_sec=5.0, start_sample=30 * SR, end_sample=35 * SR, total_samples=43 * SR),
        dict(segment_id="a4", route=R4, duration_sec=8.0, start_sample=35 * SR, end_sample=43 * SR, total_samples=43 * SR),
    ]
    _, cards1 = pool.allocation(rows, gpus=(0,))
    assert cards1 == {R1: [0], R2: [0], R3: [0], R4: [0]}
    jobs1 = pool.worker_groups(rows, cards1, max_workers_per_gpu=1)
    assert [j[0] for j in jobs1] == [R1, R2, R3, R4]
    assert all(j[1] == 0 for j in jobs1)

    # Sequential multi-wave timing on 1 GPU must not mix inter-wave compute into cold or cold into active
    phase_v = [dict(kind="visual", gpu=0, launch=100.0, ready=102.0, start=102.0, end=112.0, result=[])]
    phase_a = [
        dict(kind="ced", gpu=0, launch=112.0, ready=115.0, start=115.0, end=120.0, result=[]),
        dict(kind="sense", gpu=0, launch=112.0, ready=116.0, start=116.0, end=122.0, result=[]),
        dict(kind="diarizen", gpu=0, launch=112.0, ready=114.0, start=114.0, end=119.0, result=[]),
    ]
    phase_b = [
        dict(kind=R1, gpu=0, launch=122.0, ready=125.0, start=125.0, end=135.0, result=[]),
        dict(kind=R2, gpu=0, launch=135.0, ready=140.0, start=140.0, end=160.0, result=[]),
    ]
    times = dict(segment=0.5, route=0.1)
    run_all5.timing(phase_a, phase_b, times, phase_v=phase_v)
    assert abs(times["stage2_cold"] - 8.0) < 1e-6   # 3.0 + 5.0 (not 40 - 22 = 18!)
    assert abs(times["stage2_active"] - 30.0) < 1e-6  # 10.0 + 20.0 (not 60 - 25 = 35!)
    assert abs(times["stage2_compute"] - 30.0) < 1e-6
    assert abs(times[R1] - 10.0) < 1e-6 and abs(times[R2] - 20.0) < 1e-6





