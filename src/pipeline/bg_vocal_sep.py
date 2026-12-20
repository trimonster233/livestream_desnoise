"""Stage 2c-bis: selective R2 -> USEF-TFGridNet -> MossFormer2 SR 48k background-vocal separation.

Only triggers on single-face R2_HEAVY_BGM_FLOW segments where DiariZen + fine 0.6 s CAM++
confirm residual non-target singing vocals, preserves exact speech RMS loudness, and enforces
a SenseVoice + CAM++ anti-deletion guard with automatic rollback.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

from src.denoise.asd_gate import _frame_masks, apply_asd_soft_gate, frame_rms_db, stabilize_crops
from src.denoise.contract import EVAL_16K_SR, resample_audio, validate_waveform
from .router import R0, R1, R2
from .segmenter import FPS, FRAME, SR, read_span

BG_VOCAL_WIN_FRAMES = 15        # 0.60 s fine CAM++ window
BG_VOCAL_HOP_FRAMES = 5         # 0.20 s hop
BG_VOCAL_WIN_SIM_THR = 0.35
BG_VOCAL_MIN_LOW_WINS = 6
BG_VOCAL_MIN_LOW_RATIO = 0.15
BG_VOCAL_MIN_CED_MUSIC = 0.25

ENROLL_TARGET_SEC = 8.0
ENROLL_MIN_SEC = 5.0
ENROLL_PRIMARY_MIN_SIM = 0.72
ENROLL_FALLBACK_MIN_SIM = 0.58
ENROLL_MIN_ISLAND_SEC = 0.80

RETENTION_MIN_CHAR_RATIO = 0.85
PURITY_MAX_MEAN_DROP = 0.02
RMS_SCALE_BOUNDS = (0.25, 4.0)


def select_bg_vocal_sep_candidates(
    rows: list[dict],
    speaker_map: dict[str, dict],
    fine_stats: dict[str, dict],
) -> list[dict]:
    """Select single-face R2 segments with confirmed heavy background singing vocal bleed."""
    selected = []
    for row in rows:
        cid = row['segment_id']
        if row.get('route') != R2 or row.get('room_face_count', 1) != 1:
            continue
        sp = speaker_map.get(cid)
        if not sp or sp.get('all_muted'):
            continue
        if int(row.get('diarizen_est_speakers') or 0) < 2:
            continue
        if float(row.get('ced_music') or 0.0) < BG_VOCAL_MIN_CED_MUSIC and not row.get('sv_has_bgm'):
            continue
        st = fine_stats.get(cid)
        if not st:
            continue
        if int(st.get('low_wins', 0)) >= BG_VOCAL_MIN_LOW_WINS and float(st.get('low_ratio', 0.0)) >= BG_VOCAL_MIN_LOW_RATIO:
            selected.append(row)
    return selected


def match_active_rms(
    reference_seg: np.ndarray,
    candidate_seg: np.ndarray,
    active_mask: np.ndarray,
    *,
    sr: int = SR,
    fps: int = FPS,
) -> tuple[np.ndarray, float]:
    """Scale candidate audio so its active-speech frame RMS matches reference_seg without volume jumps."""
    assert reference_seg.ndim == 1 and candidate_seg.shape == reference_seg.shape, (
        reference_seg.shape, candidate_seg.shape
    )
    step = sr // fps
    n_frames = math.ceil(len(reference_seg) / step)
    assert active_mask.shape == (n_frames,) and active_mask.dtype == np.bool_, (active_mask.shape, n_frames)

    ref_db = frame_rms_db(reference_seg, sr, fps)
    cand_db = frame_rms_db(candidate_seg, sr, fps)
    sel = active_mask & (ref_db > -55.0) & (cand_db > -65.0)
    if not sel.any():
        sel = (ref_db > -55.0) & (cand_db > -65.0)
    if not sel.any():
        return candidate_seg.astype(np.float32, copy=True), 1.0

    delta_db = float(np.median(ref_db[sel]) - np.median(cand_db[sel]))
    scale = float(np.clip(10.0 ** (delta_db / 20.0), RMS_SCALE_BOUNDS[0], RMS_SCALE_BOUNDS[1]))
    scaled = np.clip(candidate_seg * scale, -1.0, 1.0).astype(np.float32)
    assert np.isfinite(scaled).all()
    return scaled, scale


def should_accept_bg_vocal_sep(
    old_stats: dict,
    new_stats: dict,
    old_chars: int,
    new_chars: int,
    *,
    has_signal: bool,
) -> tuple[bool, str]:
    """Anti-over-deletion + purity acceptance gate for Stage 2c-bis USEF separation."""
    if not has_signal:
        return False, 'empty_output'
    old_low = int(old_stats.get('low_wins', 0))
    new_low = int(new_stats.get('low_wins', 0))
    old_mean = old_stats.get('mean_sim')
    new_mean = new_stats.get('mean_sim')
    if new_mean is None:
        return False, 'no_active_windows'
    if new_low >= old_low:
        return False, 'no_purity_gain'
    if old_mean is not None and new_mean < old_mean - PURITY_MAX_MEAN_DROP:
        return False, 'mean_sim_dropped'

    # Anti-deletion guard: never drop target streamer words!
    if old_chars == 0:
        if new_chars == 0:
            return False, 'still_empty_asr'
    elif old_chars >= 3:
        min_keep = max(1, int(math.floor(RETENTION_MIN_CHAR_RATIO * old_chars)))
        if new_chars < min_keep:
            return False, f'asr_char_drop({old_chars}->{new_chars})'
    else:
        if new_chars < old_chars:
            return False, f'short_asr_drop({old_chars}->{new_chars})'

    return True, 'accepted'


def build_video_enrollment_wav(
    vid: str,
    rows: list[dict],
    speaker_map: dict[str, dict],
    exclude_ids: set[str],
    out: Path,
    dest_path: Path,
) -> float:
    """Build a 5–8 s 16 kHz pure-streamer enrollment wav from the cleanest speech islands of vid."""
    from . import stage2_denoise_pool as pool

    def _collect(min_sim: float, skip_excluded: bool) -> list[tuple[float, np.ndarray]]:
        picked: list[tuple[float, np.ndarray]] = []
        for row in rows:
            if row['video_id'] != vid or row.get('route') not in (R0, R1, R2):
                continue
            cid = row['segment_id']
            if skip_excluded and cid in exclude_ids:
                continue
            sp = speaker_map.get(cid)
            if not sp or sp.get('all_muted'):
                continue
            clean_p = pool.clean_path(out, row)
            if not clean_p.is_file():
                continue
            mono = read_span(clean_p, 0, row['end_sample'] - row['start_sample']).mean(axis=1)
            for isl in sp.get('islands') or ():
                if isl.get('rejected') or float(isl.get('dur_sec', 0.0)) < ENROLL_MIN_ISLAND_SEC:
                    continue
                sim = float(isl.get('sim', 0.0))
                if sim < min_sim:
                    continue
                s0 = max(0, int(round(float(isl['start_sec']) * SR)))
                s1 = min(len(mono), int(round(float(isl['end_sec']) * SR)))
                if s1 - s0 >= int(ENROLL_MIN_ISLAND_SEC * SR):
                    picked.append((sim, mono[s0:s1]))
        picked.sort(key=lambda pair: -pair[0])
        return picked

    picked = _collect(ENROLL_PRIMARY_MIN_SIM, True)
    if sum(len(w) for _, w in picked) < int(ENROLL_MIN_SEC * SR):
        picked = _collect(ENROLL_FALLBACK_MIN_SIM, True)
    if sum(len(w) for _, w in picked) < int(ENROLL_MIN_SEC * SR):
        picked = _collect(ENROLL_FALLBACK_MIN_SIM, False)

    target_samples = int(ENROLL_TARGET_SEC * SR)
    pieces, total = [], 0
    for _, seg in picked:
        pieces.append(seg)
        total += len(seg)
        if total >= target_samples:
            break
    if total < int(ENROLL_MIN_SEC * SR):
        return 0.0

    anc48 = np.concatenate(pieces)[:target_samples]
    anc16 = resample_audio(anc48, SR, EVAL_16K_SR).astype(np.float32)
    peak = float(np.abs(anc16).max())
    if peak > 1e-6:
        anc16 = anc16 / peak * 0.5
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dest_path, anc16, EVAL_16K_SR, subtype='FLOAT')
    return float(len(anc16) / EVAL_16K_SR)


def run_usef_worker(rows: list[dict], out: Path) -> list[dict]:
    """Run 16 kHz USEF-TFGridNet on candidate R2 ungated_ctx waveforms using per-video clean enrollments."""
    import torch
    import yaml
    from src.denoise.runners import audio_tse_runner as atse
    from src.denoise.runners.clearervoice_runner import overlap_add
    from . import stage2_denoise_pool as pool

    sep_dir = out / 'work' / 'bg_vocal_sep'
    repo = atse.REPOS / 'USEF-Laura-TSE'
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from usef_laura_tse.front_end.build import build_front_end

    cfg = yaml.safe_load((repo / 'configs/front_end.yaml').read_text())
    ckpt = atse.WEIGHTS / 'usef_front_end.pth'

    def optimizer_dict(factory):
        assert factory is dict, (ckpt, factory)
        return {}

    allowed = [
        torch.optim.lr_scheduler.ReduceLROnPlateau,
        torch.optim.Adam,
        dict,
        (optimizer_dict, 'collections.defaultdict'),
    ]
    with torch.serialization.safe_globals(allowed):
        state = torch.load(ckpt, map_location='cpu', weights_only=True)['model_state_dict']
    model = build_front_end(cfg)
    model.load_state_dict(state)
    model.eval().cuda()

    ref_cache: dict[str, torch.Tensor] = {}
    from src.denoise.contract import is_zw_ppu
    cudnn_ok = not is_zw_ppu()
    results = []
    with torch.inference_mode():
        for row in rows:
            cid, vid = row['segment_id'], row['video_id']
            enroll_p = sep_dir / f'enroll_{vid}_16k.wav'
            if not enroll_p.is_file():
                continue
            if vid not in ref_cache:
                anc16, rate = sf.read(enroll_p, dtype='float32')
                assert rate == EVAL_16K_SR and anc16.ndim == 1, (enroll_p, rate, anc16.shape)
                ref_cache[vid] = torch.from_numpy(anc16[None]).cuda()
            ctx_lo, ctx_hi = pool.context_bounds(row)
            ug_ctx = read_span(pool.ungated_path(out, row), 0, ctx_hi - ctx_lo, 1)[:, 0]
            w16 = resample_audio(ug_ctx, SR, EVAL_16K_SR).astype(np.float32)
            peak = float(np.abs(w16).max())
            if peak <= 1e-6:
                continue
            ref = ref_cache[vid]

            def enhance(chunk):
                mix = torch.from_numpy((chunk / peak)[None]).cuda()
                with torch.backends.cudnn.flags(enabled=cudnn_ok):
                    y = model(mix, ref)
                assert y.shape == mix.shape, (cid, y.shape, mix.shape)
                return (y[0].cpu().numpy() * peak).astype(np.float32)

            out16 = overlap_add(w16, atse.CHUNK_SEC * EVAL_16K_SR, atse.OVERLAP_SEC * EVAL_16K_SR, enhance)
            up48 = resample_audio(out16, EVAL_16K_SR, SR).astype(np.float32)
            if len(up48) < len(ug_ctx):
                up48 = np.pad(up48, (0, len(ug_ctx) - len(up48)))
            else:
                up48 = up48[:len(ug_ctx)]
            assert up48.shape == ug_ctx.shape and np.isfinite(up48).all(), (cid, up48.shape)
            dest = sep_dir / f'{cid}_usef16up_ctx.wav'
            sf.write(dest, up48, SR, subtype='FLOAT')
            results.append(dict(segment_id=cid, samples=len(up48)))
    return results


def run_sr_worker(rows: list[dict], out: Path) -> list[dict]:
    """Restore 48 kHz high frequencies on USEF-TFGridNet outputs via MossFormer2 SR."""
    import torch
    from src.denoise.runners import sr48k_runner as sr48
    from src.denoise.runners.clearervoice_runner import overlap_add
    from . import stage2_denoise_pool as pool

    sep_dir = out / 'work' / 'bg_vocal_sep'
    results = []
    with torch.inference_mode():
        restore = sr48.load_moss({'input_peak_abs': 1.0})
        for row in rows:
            cid = row['segment_id']
            src = sep_dir / f'{cid}_usef16up_ctx.wav'
            if not src.is_file():
                continue
            ctx_lo, ctx_hi = pool.context_bounds(row)
            up = read_span(src, 0, ctx_hi - ctx_lo, 1)[:, 0]
            pk = float(np.abs(up).max())
            if pk <= 1e-6:
                continue
            restored = (overlap_add(up / pk, pool.WINDOW, pool.OVERLAP, restore) * pk).astype(np.float32)
            assert restored.shape == up.shape and np.isfinite(restored).all(), (cid, restored.shape)
            sf.write(sep_dir / f'{cid}_sr48_ctx.wav', restored, SR, subtype='FLOAT')
            results.append(dict(segment_id=cid, samples=len(restored)))
    return results


def run_gate_worker(rows: list[dict], out: Path) -> list[dict]:
    """Re-score USEF+SR48k outputs with Light-ASD, match active speech RMS, and apply tightened gating."""
    import torch
    from scripts.cigai77 import bench_phase1 as phase1
    from . import stage0_scan as scan, stage2_denoise_pool as pool

    sep_dir = out / 'work' / 'bg_vocal_sep'
    gate_cfg = dict(
        scan.GATE,
        backtrack_max_frames=15,
        backtrack_right_max_frames=10,
        backtrack_floor_db=-50.0,
        backtrack_drop_db=18.0,
        backtrack_score_guard=-0.5,
        backtrack_margin_frames=2,
    )
    results = []
    caches: dict[str, dict] = {}
    with torch.inference_mode():
        net = scan.load_light_asd()
        for row in rows:
            cid, vid = row['segment_id'], row['video_id']
            sr_path = sep_dir / f'{cid}_sr48_ctx.wav'
            if not sr_path.is_file():
                continue
            if vid not in caches:
                caches[vid] = scan.load_cache(out, vid)
            ctx_lo, ctx_hi = pool.context_bounds(row)
            sep_ctx = read_span(sr_path, 0, ctx_hi - ctx_lo, 1)[:, 0]
            total_frames = len(caches[vid]['visible'])
            seg_first = row['start_sample'] // FRAME
            seg_last = math.ceil(row['end_sample'] / FRAME)
            a_first = max(0, math.ceil(ctx_lo / FRAME))
            a_last = total_frames if ctx_hi == row['total_samples'] else min(total_frames, ctx_hi // FRAME)
            s0 = a_first * FRAME - ctx_lo
            s1 = min(ctx_hi, a_last * FRAME) - ctx_lo
            crops_h = stabilize_crops(pool.target_crops(out / 'work', vid, a_first, a_last))
            den_h = phase1.visual_scores(net, sep_ctx[s0:s1], crops_h, overlap=True)
            den_scores = den_h[seg_first - a_first:seg_last - a_first]

            span = scan.frame_slice(row)
            visible = caches[vid]['visible'][span]
            raw_scores = caches[vid]['scores'][span]
            _, _, valid_den = _frame_masks(
                visible, den_scores, scan.GATE['high_score'], scan.GATE['low_score'],
                scan.GATE['collar_frames'], scan.GATE['min_seed_frames'],
            )
            fallback = (not valid_den.any()) and row['valid_seed_frame_count'] >= scan.GATE['min_seed_frames']
            gate_scores = np.maximum(raw_scores, den_scores) if fallback else den_scores

            length = row['end_sample'] - row['start_sample']
            seg_sep = sep_ctx[row['start_sample'] - ctx_lo:row['end_sample'] - ctx_lo]
            ref_clean = read_span(pool.clean_path(out, row), 0, length).mean(axis=1)
            active_mask = visible & (gate_scores > scan.GATE['high_score'])
            matched_seg, scale = match_active_rms(ref_clean, seg_sep, active_mask)
            matched_ctx = np.clip(sep_ctx * scale, -1.0, 1.0).astype(np.float32)

            gated, info = apply_asd_soft_gate(matched_seg, SR, visible, gate_scores, **gate_cfg)
            assert validate_waveform(gated, SR, length / SR) == 0., cid
            sf.write(sep_dir / f'{cid}_sr48_matched_ctx.wav', matched_ctx, SR, subtype='FLOAT')
            sf.write(sep_dir / f'{cid}_cand.wav', gated, SR, subtype='PCM_16')
            np.savez(
                sep_dir / f'{cid}_asd.npz',
                visible=visible,
                raw_scores=raw_scores,
                denoised_scores=den_scores,
                gate_scores=gate_scores,
                fallback=np.bool_(fallback),
            )
            results.append(dict(
                segment_id=cid,
                rms_scale=round(scale, 4),
                asd_refine_fallback=bool(fallback),
                asd_gate_backtrack_added_frames=info['asd_gate_backtrack_added_frames'],
                has_signal=bool(gated.any()),
            ))
    return results
