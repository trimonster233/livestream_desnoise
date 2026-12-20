"""CAM++ speaker verification filter (Fix E) and independent SenseVoice+CAM++ audit gate."""
from difflib import SequenceMatcher
import math
import re
from time import monotonic

import numpy as np
import soundfile as sf

from src.denoise.asd_gate import _true_runs, frame_rms_db, smooth_mask_gain
from src.denoise.contract import EVAL_16K_SR, resample_audio, validate_waveform
from .quality_tags import (
    DROP_FLAGS,
    HARD_ALERTS,
    INFO_FLAGS,
    RISK_FLAGS,
    SOFT_ALERTS,
    TAG_META_ZH,
    TIER_META_ZH,
    classify_segment_quality,
    write_training_manifest,
)
from .segmenter import FPS, FRAME, SR, cohost_max_scores, cohost_panes, read_span, wav_path

ANCHOR_THR_DB = -58.0
ISLAND_MIN_THR_DB = -72.0
ISLAND_GAP_FRAMES = 6
ISLAND_MIN_FRAMES = 6
ISLAND_FADE_MS = 40.0
MIN_CAMP_SAMPLES = int(0.4 * EVAL_16K_SR)
CAMP_BATCH = 32

# Calibrated 3-branch island rejection thresholds (measured across all 5 livestream videos).
REJECT_SIM_STRONG = 0.34
REJECT_DUR_STRONG = 0.52
REJECT_SIM_QUIET = 0.40
REJECT_DUR_QUIET = 0.40
REJECT_QUIET_DROP_DB = 10.0
REJECT_SIM_BLIP = 0.25
REJECT_DUR_BLIP = 0.24
REJECT_BLIP_PEAK_DROP_DB = 8.0

ONSET_WINDOW_PRE_SEC = 0.80
ONSET_WINDOW_POST_SEC = 0.40

ALERT_SPEAKER_SIM = 0.35
ALERT_SPEAKER_MIN_DUR_SEC = 0.45
ALERT_SPEAKER_SHORT_SIM = 0.25
ALERT_MUSIC_RESIDUAL = 0.15
ALERT_SINGING_RESIDUAL = 0.015
ALERT_INSTRUMENT_RESIDUAL = 0.015
ALERT_LIP_DROP = 0.15
OMITTED_SPEECH_SIM = 0.50
OMITTED_SPEECH_DUR_SEC = 0.40
OMITTED_SPEECH_DROP_DB = 15.0

# Post-separation R4 singing verification thresholds (vocal-refined Light-ASD + CAM++ speech/singing anchors).
SING_CORE_MIN_DEN_ASD_MEAN = 0.85
SING_CORE_MIN_DEN_ASD_P90 = 2.0
SING_CORE_MIN_SPEECH_SIM = 0.18
SING_CORE_NO_SPEECH_DEN_ASD_MEAN = 1.20
SING_CORE_NO_SPEECH_DEN_ASD_P90 = 2.5
SING_ANCHOR_MIN_DEN_ASD_P90 = 1.0
SING_ANCHOR_MIN_SING_SIM = 0.55
SING_ANCHOR_MIN_SPEECH_SIM = 0.15

# Closed-loop SenseVoice+CAM++ boundary truncation auto-repair (Stage 2d, pre-stitch).
REPAIR_MAX_FRAMES = 20        # 0.80 s max onset/offset extension
REPAIR_MAX_GAP_FRAMES = 3     # bridge up to 120 ms consonant stop closures (e.g. '通宵')
REPAIR_SCORE_GUARD = -2.5     # block extreme closed-mouth frames while allowing lag on verified chopped words
REPAIR_MARGIN_FRAMES = 2      # 80 ms outer cushion
REPAIR_SPEECH_FLOOR_DB = -58.0
REPAIR_SPEECH_DROP_DB = 22.0
REPAIR_FADE_MS = 40.0
REPAIR_BOUNDARY_MIN_SIM = 0.38
REPAIR_LONG_SPAN_MIN_SIM = 0.28

# Multi-face full-room competitive CAM++ speaker attribution thresholds.
COHOST_SOLO_MIN_FRAMES = 15       # 0.60 s minimum pure-solo island for prototype building
COHOST_SOLO_MIN_TOTAL_SEC = 2.0   # minimum total pure-solo speech to build a co-host anchor
COHOST_SOLO_FLOOR_DB = -55.0
COHOST_REJECT_MARGIN = 0.0        # reject island if sim_target - max_cohost_sim < 0.0
COHOST_MIN_CONF_SIM = 0.40        # co-host anchor must match with >= 0.40 confidence
COHOST_SLIDE_MARGIN = -0.05       # sliding-window margin inside mixed long islands

# Boundary gate-cut verification to suppress zero-cut ASR jitter false positives (e.g. live_0057).
GATE_CUT_SPEECH_DB = -58.0
GATE_CUT_MIN_DROP_DB = 6.0


def detect_voiced_islands(
    audio: np.ndarray,
    sr: int = SR,
    *,
    fps: int = FPS,
    thr_db: float = ANCHOR_THR_DB,
    gap_frames: int = ISLAND_GAP_FRAMES,
    min_frames: int = ISLAND_MIN_FRAMES,
) -> list[dict]:
    """Segment active voiced bursts on the video frame clock, merging short pauses."""
    db = frame_rms_db(audio, sr, fps)
    active = db > thr_db
    edges = np.flatnonzero(np.diff(active, prepend=False, append=False)).reshape(-1, 2)
    merged = []
    for start, end in edges:
        if merged and int(start) - merged[-1][1] <= gap_frames:
            merged[-1] = (merged[-1][0], int(end))
        else:
            merged.append((int(start), int(end)))
    islands = []
    for start, end in merged:
        if end - start >= min_frames:
            sl = db[start:end]
            islands.append(dict(
                start_frame=start,
                end_frame=end,
                start_sec=start / fps,
                end_sec=end / fps,
                dur_sec=(end - start) / fps,
                peak_db=float(sl.max()),
                med_db=float(np.median(sl)),
            ))
    return islands


def build_speaker_anchor(embeddings: np.ndarray, meta: list[dict]) -> tuple[np.ndarray | None, float]:
    """Build a robust streamer anchor unit vector (medoid + trimmed duration-weighted mean)."""
    assert len(embeddings) == len(meta), (len(embeddings), len(meta))
    if len(embeddings) == 0:
        return None, -40.0
    assert embeddings.ndim == 2 and np.isfinite(embeddings).all(), embeddings.shape
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    unit = embeddings.astype(np.float64) / np.maximum(norms, 1e-8)

    cand = [
        i for i, m in enumerate(meta)
        if m['dur_sec'] >= 1.0 and m['peak_db'] > -40.0 and m.get('ced_speech', 1.0) >= 0.40
    ]
    if len(cand) < 3:
        cand = [i for i, m in enumerate(meta) if m['dur_sec'] >= 0.8 and m['peak_db'] > -45.0]
    if not cand:
        cand = list(range(len(meta)))

    ec = unit[cand]
    sim_mat = ec @ ec.T
    medoid = cand[int(np.argmax(sim_mat.mean(axis=1)))]
    sims0 = ec @ unit[medoid]
    thr = float(np.percentile(sims0, 30)) if len(cand) >= 3 else -1.0
    keep = [cand[k] for k in range(len(cand)) if sims0[k] >= thr]
    weights = np.array([max(0.1, meta[i]['dur_sec']) for i in keep], dtype=np.float64)
    anchor = (unit[keep] * weights[:, None]).sum(axis=0)
    norm = float(np.linalg.norm(anchor))
    assert norm > 0 and np.isfinite(anchor).all(), norm
    anchor = (anchor / norm).astype(np.float32)
    ref_med_db = float(np.median([meta[i]['med_db'] for i in keep]))
    return anchor, ref_med_db


def should_reject_island(
    dur_sec: float,
    sim: float,
    peak_db: float,
    med_db: float,
    ref_med_db: float,
) -> tuple[bool, str]:
    """Decide whether a voiced island is non-streamer background vocal/singing leakage."""
    if dur_sec >= REJECT_DUR_STRONG and sim < REJECT_SIM_STRONG:
        return True, 'speaker_mismatch'
    if dur_sec >= REJECT_DUR_QUIET and med_db < ref_med_db - REJECT_QUIET_DROP_DB and sim < REJECT_SIM_QUIET:
        return True, 'quiet_non_target_vocal'
    if dur_sec >= REJECT_DUR_BLIP and peak_db < ref_med_db - REJECT_BLIP_PEAK_DROP_DB and sim < REJECT_SIM_BLIP:
        return True, 'quiet_non_target_blip'
    return False, ''


def should_reject_cohost_island(
    sim_target: float,
    max_cohost_sim: float | None,
    *,
    margin_thr: float = COHOST_REJECT_MARGIN,
    min_cohost_sim: float = COHOST_MIN_CONF_SIM,
) -> tuple[bool, str]:
    """Reject a voiced island in a multi-face video when a co-host voiceprint beats the target."""
    if max_cohost_sim is None:
        return False, ''
    if max_cohost_sim >= min_cohost_sim and (sim_target - max_cohost_sim) < margin_thr:
        return True, 'cohost_speaker_mismatch'
    return False, ''


def extract_pane_solo_islands(
    raw_mono: np.ndarray,
    pane_vis: np.ndarray,
    pane_scores: np.ndarray,
    other_pairs: list[tuple[np.ndarray, np.ndarray]],
    *,
    sr: int = SR,
    fps: int = FPS,
    min_frames: int = COHOST_SOLO_MIN_FRAMES,
    floor_db: float = COHOST_SOLO_FLOOR_DB,
) -> list[dict]:
    """Extract pure solo-speaking islands for one face pane (active >= 0.5 while all other faces < 0.0)."""
    n_frames = len(pane_scores)
    db = frame_rms_db(raw_mono, sr, fps)
    assert len(db) == n_frames and len(pane_vis) == n_frames, (len(db), n_frames, len(pane_vis))
    mask = pane_vis & (pane_scores >= 0.5) & (db > floor_db)
    for o_vis, o_sc in other_pairs:
        mask &= (~o_vis) | (o_sc < 0.0)
    islands = []
    for s, e in _true_runs(mask):
        if int(e - s) >= min_frames:
            sl = db[s:e]
            islands.append(dict(
                start_frame=int(s),
                end_frame=int(e),
                start_sec=float(s) / fps,
                end_sec=float(e) / fps,
                dur_sec=float(e - s) / fps,
                peak_db=float(sl.max()),
                med_db=float(np.median(sl)),
                ced_speech=1.0,
            ))
    return islands


def build_multiface_speaker_bank(
    campp_model,
    vid: str,
    cache: dict,
) -> tuple[np.ndarray | None, float, dict[str, np.ndarray]]:
    """Build pure-solo target fallback anchor and per-pane co-host anchors directly from full-video raw audio."""
    panes = cohost_panes(cache)
    if not panes:
        return None, -40.0, {}
    total_samples = int(cache['reference_samples'].item())
    raw_mono = read_span(wav_path(vid), 0, total_samples, 2).mean(axis=1)
    all_panes = {'target': (cache['visible'], cache['scores'])}
    for p in panes:
        all_panes[p] = (cache[f'{p}_visible'], cache[f'{p}_scores'])

    raw_target_anchor, raw_ref_db = None, -40.0
    cohost_anchors: dict[str, np.ndarray] = {}
    for name, (vis, sc) in all_panes.items():
        others = [pair for k, pair in all_panes.items() if k != name]
        isls = extract_pane_solo_islands(raw_mono, vis, sc, others)
        if sum(x['dur_sec'] for x in isls) < COHOST_SOLO_MIN_TOTAL_SEC:
            continue
        embs = _embed_waves(campp_model, [_island_wave_16k(raw_mono, SR, isl) for isl in isls])
        anc, rdb = build_speaker_anchor(embs, isls)
        if anc is None:
            continue
        if name == 'target':
            raw_target_anchor, raw_ref_db = anc, rdb
        else:
            cohost_anchors[name] = anc
    return raw_target_anchor, raw_ref_db, cohost_anchors


def has_boundary_gate_cut(
    clean_mono: np.ndarray,
    ungated_mono: np.ndarray,
    side: str,
    *,
    sr: int = SR,
    fps: int = FPS,
    speech_db: float = GATE_CUT_SPEECH_DB,
    min_drop_db: float = GATE_CUT_MIN_DROP_DB,
) -> bool:
    """Return True if ASD gating visibly attenuated audible ungated speech at the onset/offset boundary."""
    assert side in ('onset', 'offset'), side
    if not clean_mono.any():
        return True
    cl_db = frame_rms_db(clean_mono, sr, fps)
    ug_db = frame_rms_db(ungated_mono, sr, fps)
    active = cl_db > -65.0
    if not active.any():
        return True
    n_frames = len(cl_db)
    if side == 'onset':
        f0 = int(np.flatnonzero(active)[0])
        lo, hi = max(0, f0 - REPAIR_MAX_FRAMES), min(n_frames, f0 + 2)
    else:
        f1 = int(np.flatnonzero(active)[-1]) + 1
        lo, hi = max(0, f1 - 2), min(n_frames, f1 + 15)
    if hi <= lo:
        return False
    return bool(((ug_db[lo:hi] > speech_db) & ((ug_db[lo:hi] - cl_db[lo:hi]) >= min_drop_db)).any())


def mute_rejected_islands(
    audio: np.ndarray,
    sr: int,
    islands: list[dict],
    rejected: list[bool],
    *,
    fps: int = FPS,
    fade_ms: float = ISLAND_FADE_MS,
) -> np.ndarray:
    """Zero rejected islands using a smooth raised-cosine envelope; exact zeros if all rejected."""
    assert len(islands) == len(rejected), (len(islands), len(rejected))
    if not any(rejected):
        return audio.astype(np.float32, copy=True)
    if all(rejected):
        return np.zeros_like(audio, dtype=np.float32)
    step = sr // fps
    n_samples = audio.shape[0]
    n_frames = math.ceil(n_samples / step)
    # Once CAM++ confirms non-target singing/vocal leakage in this segment, keep ONLY
    # verified target islands (+/- 120 ms cushion) so sub-threshold singing tails cannot bleed.
    keep_frames = np.zeros(n_frames, dtype=np.bool_)
    for isl, rej in zip(islands, rejected, strict=True):
        if not rej:
            lo = max(0, isl['start_frame'] - 3)
            hi = min(n_frames, isl['end_frame'] + 3)
            keep_frames[lo:hi] = True
    gain = smooth_mask_gain(keep_frames, n_samples, sr, fps=fps, fade_ms=fade_ms, floor_db=None)
    out = audio * gain[:, None] if audio.ndim == 2 else audio * gain
    assert out.shape == audio.shape and np.isfinite(out).all()
    return out.astype(np.float32, copy=False)


SLIDE_MIN_ISLAND_FRAMES = 60  # 2.4 s
SLIDE_WIN_FRAMES = 30         # 1.2 s
SLIDE_HOP_FRAMES = 10         # 0.4 s
SLIDE_GOOD_PEAK_SIM = 0.40
SLIDE_BAD_SIM = 0.30
SLIDE_MIN_BAD_FRAMES = 25     # 1.0 s contiguous non-target vocal
SLIDE_EDGE_QUIET_SIM = 0.36
SLIDE_EDGE_QUIET_DROP_DB = 12.0


def find_mixed_island_mute_spans(
    frame_max_sim: np.ndarray,
    frame_db: np.ndarray,
    ref_med_db: float,
    *,
    min_good_peak: float = SLIDE_GOOD_PEAK_SIM,
    bad_thr: float = SLIDE_BAD_SIM,
    min_bad_frames: int = SLIDE_MIN_BAD_FRAMES,
    edge_quiet_sim: float = SLIDE_EDGE_QUIET_SIM,
    edge_quiet_drop_db: float = SLIDE_EDGE_QUIET_DROP_DB,
) -> list[tuple[int, int]]:
    """Find >=1.0s non-target vocal spans inside a long island that also contains target speech.

    Solves seamlessly abutting singing-into-speech (e.g. live_0027, live_0029) where whole-island
    energy segmentation merges singer + streamer into a single island.
    """
    length = len(frame_max_sim)
    assert len(frame_db) == length, (length, len(frame_db))
    if length < SLIDE_MIN_ISLAND_FRAMES or float(frame_max_sim.max()) < min_good_peak:
        return []
    bad = frame_max_sim < bad_thr
    edges = np.flatnonzero(np.diff(bad, prepend=False, append=False)).reshape(-1, 2)
    spans = []
    for rs, re_ in edges:
        rs, re_ = int(rs), int(re_)
        if re_ - rs < min_bad_frames:
            continue
        if rs > 0 and bool((frame_max_sim[:rs] < edge_quiet_sim).all()) and (
            float(np.median(frame_db[:rs])) < ref_med_db - edge_quiet_drop_db
        ):
            rs = 0
        if re_ < length and bool((frame_max_sim[re_:] < edge_quiet_sim).all()) and (
            float(np.median(frame_db[re_:])) < ref_med_db - edge_quiet_drop_db
        ):
            re_ = length
        spans.append((rs, re_))
    return spans


def mute_frame_spans(
    audio: np.ndarray,
    sr: int,
    mute_spans: list[tuple[int, int]],
    *,
    fps: int = FPS,
    fade_ms: float = ISLAND_FADE_MS,
) -> np.ndarray:
    """Mute specific [start_frame, end_frame) spans using raised-cosine crossfades."""
    if not mute_spans:
        return audio.astype(np.float32, copy=True)
    step = sr // fps
    n_samples = audio.shape[0]
    n_frames = math.ceil(n_samples / step)
    keep_frames = np.ones(n_frames, dtype=np.bool_)
    for s, e in mute_spans:
        keep_frames[max(0, s):min(n_frames, e)] = False
    if not keep_frames.any():
        return np.zeros_like(audio, dtype=np.float32)
    gain = smooth_mask_gain(keep_frames, n_samples, sr, fps=fps, fade_ms=fade_ms, floor_db=None)
    out = audio * gain[:, None] if audio.ndim == 2 else audio * gain
    assert out.shape == audio.shape and np.isfinite(out).all()
    return out.astype(np.float32, copy=False)


def normalize_asr_text(text: str) -> str:
    """Keep only CJK + ASCII alphanumeric characters for deterministic truncation diffing."""
    return re.sub(r'[^\u4e00-\u9fff0-9a-zA-Z]+', '', text or '').lower()


def compute_boundary_truncation(window_text: str, clean_text: str) -> dict:
    """Compare onset-window ungated ASR vs final clean ASR to detect chopped start/end words."""
    win_norm = normalize_asr_text(window_text)
    cln_norm = normalize_asr_text(clean_text)
    if not win_norm:
        return dict(
            window_chars=0, clean_chars=len(cln_norm), del_chars=0, del_rate=0.0,
            onset_del_chars=0, onset_del_text='', offset_del_chars=0, offset_del_text='',
        )
    if not cln_norm:
        return dict(
            window_chars=len(win_norm), clean_chars=0, del_chars=len(win_norm), del_rate=1.0,
            onset_del_chars=len(win_norm), onset_del_text=win_norm,
            offset_del_chars=0, offset_del_text='',
        )
    matcher = SequenceMatcher(None, win_norm, cln_norm, autojunk=False)
    opcodes = matcher.get_opcodes()
    del_chars = sum(i2 - i1 for tag, i1, i2, _j1, _j2 in opcodes if tag == 'delete')
    equal_blocks = [(i1, i2, j1, j2) for tag, i1, i2, j1, j2 in opcodes if tag == 'equal']

    onset_del_chars = 0
    offset_del_chars = 0
    if equal_blocks:
        first_i1, _first_i2, first_j1, _first_j2 = equal_blocks[0]
        if first_i1 > 0 and first_j1 == 0:
            onset_del_chars = first_i1
        _last_i1, last_i2, _last_j1, last_j2 = equal_blocks[-1]
        if last_i2 < len(win_norm) and last_j2 == len(cln_norm):
            offset_del_chars = len(win_norm) - last_i2
    else:
        onset_del_chars = len(win_norm)

    return dict(
        window_chars=len(win_norm),
        clean_chars=len(cln_norm),
        del_chars=int(del_chars),
        del_rate=float(del_chars / len(win_norm)),
        onset_del_chars=int(onset_del_chars),
        onset_del_text=win_norm[:onset_del_chars],
        offset_del_chars=int(offset_del_chars),
        offset_del_text=win_norm[len(win_norm) - offset_del_chars:] if offset_del_chars else '',
    )


def evaluate_audit_alerts(record: dict) -> list[str]:
    """Compute independent, non-circular quality alerts for one kept segment."""
    alerts = []
    asr = record.get('asr') or {}
    spk = record.get('speaker') or {}
    clean = record.get('clean') or {}

    if asr.get('clean_chars', 0) == 0:
        alerts.append('empty_clean_asr')
    if asr.get('onset_del_chars', 0) >= 1:
        alerts.append('onset_truncation')
    if asr.get('offset_del_chars', 0) >= 2:
        alerts.append('offset_truncation')
    kept_islands = [isl for isl in (spk.get('islands') or ()) if not isl.get('rejected')]
    if kept_islands:
        has_long = any(float(isl.get('dur_sec', 0.0)) >= ALERT_SPEAKER_MIN_DUR_SEC for isl in kept_islands)
        if any(
            float(isl['sim']) < (
                ALERT_SPEAKER_SIM
                if (float(isl.get('dur_sec', 0.0)) >= ALERT_SPEAKER_MIN_DUR_SEC or not has_long)
                else ALERT_SPEAKER_SHORT_SIM
            )
            for isl in kept_islands
        ):
            alerts.append('low_speaker_sim')
    else:
        post_min_sim = spk.get('post_min_sim')
        if post_min_sim is not None and post_min_sim < ALERT_SPEAKER_SIM:
            alerts.append('low_speaker_sim')
    if record.get('route') == 'R4_SINGING_VOCAL':
        # Pure unaccompanied singing legitimately triggers AudioSet Music/Singing; audit instrument bleed instead.
        if clean.get('ced_instrument', 0.0) >= ALERT_INSTRUMENT_RESIDUAL:
            alerts.append('high_instrument_residual')
    else:
        if clean.get('ced_music', 0.0) >= ALERT_MUSIC_RESIDUAL:
            alerts.append('high_music_residual')
        if clean.get('ced_singing', 0.0) >= ALERT_SINGING_RESIDUAL:
            alerts.append('high_singing_residual')
    if clean.get('cal_lip_drop', 0.0) >= ALERT_LIP_DROP:
        alerts.append('high_lip_drop')
    if spk.get('omitted_target_islands'):
        alerts.append('omitted_streamer_speech')
    return alerts


def _island_wave_16k(audio_mono: np.ndarray, sr: int, island: dict) -> np.ndarray:
    step = sr // FPS
    seg = audio_mono[island['start_frame'] * step:min(len(audio_mono), island['end_frame'] * step)]
    w16 = resample_audio(seg, sr, EVAL_16K_SR)
    if len(w16) < MIN_CAMP_SAMPLES:
        w16 = np.pad(w16, (0, MIN_CAMP_SAMPLES - len(w16)))
    peak = float(np.abs(w16).max())
    if peak > 1e-6:
        w16 = w16 / peak * 0.5
    return w16.astype(np.float32)


def _embed_waves(campp_model, waves_16k: list[np.ndarray]) -> np.ndarray:
    import torch
    from funasr.models.campplus.utils import extract_feature

    if not waves_16k:
        return np.zeros((0, 192), dtype=np.float32)
    vectors = []
    with torch.inference_mode():
        for offset in range(0, len(waves_16k), CAMP_BATCH):
            batch = [torch.from_numpy(w) for w in waves_16k[offset:offset + CAMP_BATCH]]
            feats, _, _ = extract_feature(batch)
            assert feats.ndim == 3 and feats.shape[-1] == 80, feats.shape
            emb = campp_model(feats.float().cuda()).cpu().numpy()
            assert emb.shape == (len(batch), 192) and np.isfinite(emb).all(), emb.shape
            vectors.append(emb)
    out = np.concatenate(vectors, axis=0)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return (out / np.maximum(norms, 1e-8)).astype(np.float32)


def verify_r4_singing_decisions(
    r4_metrics: list[dict],
    embeddings: np.ndarray,
    speech_anchor: np.ndarray | None,
) -> dict[str, dict]:
    """Verify post-separation R4 vocals against vocal-refined Light-ASD and CAM++ speech/singing anchors.

    Separates genuine live singing from background pop vocals during eating/chewing (low refined ASD)
    or different-speaker/male BGM tracks (low CAM++ similarity), while rescuing soft song outros via
    self-consistency against the streamer's confirmed singing anchor.
    """
    n = len(r4_metrics)
    if n == 0:
        return {}
    assert embeddings.ndim == 2 and len(embeddings) == n and np.isfinite(embeddings).all(), (embeddings.shape, n)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    unit = embeddings.astype(np.float64) / np.maximum(norms, 1e-8)

    if speech_anchor is not None:
        sa = np.asarray(speech_anchor, dtype=np.float64)
        assert sa.shape == (unit.shape[1],) and np.isfinite(sa).all(), sa.shape
        sa_norm = float(np.linalg.norm(sa))
        assert sa_norm > 0
        speech_sims = (unit @ (sa / sa_norm)).tolist()
    else:
        speech_sims = [None] * n

    core_indices = []
    for i, meta in enumerate(r4_metrics):
        d_mean = float(meta['den_asd_mean'])
        d_p90 = float(meta['den_asd_p90'])
        sp_sim = speech_sims[i]
        if not meta.get('has_signal', True):
            continue
        if sp_sim is not None:
            is_core = (d_mean >= SING_CORE_MIN_DEN_ASD_MEAN or d_p90 >= SING_CORE_MIN_DEN_ASD_P90) and sp_sim >= SING_CORE_MIN_SPEECH_SIM
        else:
            is_core = d_mean >= SING_CORE_NO_SPEECH_DEN_ASD_MEAN and d_p90 >= SING_CORE_NO_SPEECH_DEN_ASD_P90
        if is_core:
            core_indices.append(i)

    sing_anchor = None
    if core_indices:
        weights = np.array([max(0.5, float(r4_metrics[i].get('duration_sec', 1.0))) for i in core_indices], dtype=np.float64)
        raw_anchor = (unit[core_indices] * weights[:, None]).sum(axis=0)
        norm = float(np.linalg.norm(raw_anchor))
        assert norm > 0 and np.isfinite(raw_anchor).all(), norm
        sing_anchor = raw_anchor / norm

    sing_sims = (unit @ sing_anchor).tolist() if sing_anchor is not None else [None] * n
    core_set = set(core_indices)
    decisions = {}
    for i, meta in enumerate(r4_metrics):
        cid = meta['segment_id']
        d_mean = float(meta['den_asd_mean'])
        d_p90 = float(meta['den_asd_p90'])
        sp_sim = speech_sims[i]
        sg_sim = sing_sims[i]
        if i in core_set:
            verified, mode = True, 'core'
        elif (
            meta.get('has_signal', True)
            and sg_sim is not None
            and d_p90 >= SING_ANCHOR_MIN_DEN_ASD_P90
            and sg_sim >= SING_ANCHOR_MIN_SING_SIM
            and (sp_sim is None or sp_sim >= SING_ANCHOR_MIN_SPEECH_SIM)
        ):
            verified, mode = True, 'singing_anchor'
        else:
            verified, mode = False, 'rejected'
        decisions[cid] = dict(
            verified=verified,
            mode=mode,
            speech_sim=round(float(sp_sim), 4) if sp_sim is not None else None,
            singing_sim=round(float(sg_sim), 4) if sg_sim is not None else None,
            den_asd_mean=round(d_mean, 4),
            den_asd_p90=round(d_p90, 4),
        )
    return decisions


def verify_all_speakers(campp_model, rows: list[dict], out) -> dict:
    """Run CAM++ verification per video on gated clean_segments (speech islands + multi-face bank + R4 anchor)."""
    from . import stage0_scan as scan, stage2_denoise_pool as pool
    from .router import R0, R4

    if not rows:
        return {}
    by_video = {}
    for row in rows:
        by_video.setdefault(row['video_id'], []).append(row)

    results = {}
    for vid, vrows in by_video.items():
        speech_rows = [r for r in vrows if r['route'] != R4]
        r4_rows = [r for r in vrows if r['route'] == R4]
        cache_file = out / 'light_asd' / f'{vid}.npz'
        cache = scan.load_cache(out, vid) if cache_file.is_file() else None
        is_multiface = bool(cache is not None and cohost_panes(cache))
        raw_target_anchor, raw_ref_db, cohost_anchors = (
            build_multiface_speaker_bank(campp_model, vid, cache) if is_multiface else (None, -40.0, {})
        )

        audio_map = {}
        anchor_meta, anchor_waves = [], []
        solo_anchor_meta, solo_anchor_waves = [], []
        for row in speech_rows:
            cid = row['segment_id']
            path = pool.clean_path(out, row)
            wav, rate = sf.read(path, dtype='float32', always_2d=True)
            assert rate == SR and len(wav) == row['end_sample'] - row['start_sample'], (path, wav.shape)
            mono = wav.mean(axis=1)
            audio_map[cid] = (path, wav, mono, row)
            for isl in detect_voiced_islands(mono, SR, thr_db=ANCHOR_THR_DB):
                meta_rec = dict(isl, segment_id=cid, ced_speech=row['ced_speech'])
                wave_16k = _island_wave_16k(mono, SR, isl)
                anchor_meta.append(meta_rec)
                anchor_waves.append(wave_16k)
                if is_multiface and row.get('multi_face_state') == 'solo_target':
                    solo_anchor_meta.append(meta_rec)
                    solo_anchor_waves.append(wave_16k)

        anchor, ref_med_db = None, -40.0
        if is_multiface and sum(m['dur_sec'] for m in solo_anchor_meta) >= COHOST_SOLO_MIN_TOTAL_SEC:
            anchor_embs = _embed_waves(campp_model, solo_anchor_waves)
            anchor, ref_med_db = build_speaker_anchor(anchor_embs, solo_anchor_meta)
        elif is_multiface and raw_target_anchor is not None:
            anchor, ref_med_db = raw_target_anchor, raw_ref_db
        elif anchor_waves:
            anchor_embs = _embed_waves(campp_model, anchor_waves)
            anchor, ref_med_db = build_speaker_anchor(anchor_embs, anchor_meta)

        if anchor is None:
            for row in speech_rows:
                results[row['segment_id']] = dict(
                    anchor_ref_db=-40.0, total_islands=0, muted_islands=0, cohost_muted_islands=0,
                    muted_ratio=0.0, pre_min_sim=None, post_min_sim=None, post_mean_sim=None,
                    post_min_margin=None, all_muted=not audio_map[row['segment_id']][2].any(),
                    islands=[], omitted_target_islands=[],
                )
        else:
            scan_thr_db = max(ISLAND_MIN_THR_DB, ref_med_db - 32.0)
            cohost_names = list(cohost_anchors.keys())
            cohost_mat = np.stack([cohost_anchors[k] for k in cohost_names], axis=0) if cohost_names else None

            # Second pass at adaptive low threshold to catch quiet leaked background singing / co-host speech.
            seg_islands = {}
            all_waves = []
            wave_slices = {}
            for row in speech_rows:
                cid = row['segment_id']
                mono = audio_map[cid][2]
                isls = detect_voiced_islands(mono, SR, thr_db=scan_thr_db)
                seg_islands[cid] = isls
                start_idx = len(all_waves)
                for isl in isls:
                    all_waves.append(_island_wave_16k(mono, SR, isl))
                wave_slices[cid] = (start_idx, len(all_waves))

            all_embs = _embed_waves(campp_model, all_waves)
            all_sims = (all_embs @ anchor).tolist() if len(all_embs) else []
            all_cohost_mat = (all_embs @ cohost_mat.T) if (len(all_embs) and cohost_mat is not None) else None

            # Precompute island-level rejections and batch sliding-window CAM++ for long kept islands.
            seg_decisions = {}
            slide_waves = []
            slide_jobs = []  # (cid, isl_start, isl_end, win_starts_ends, slice_s, slice_e, db_slice)
            slide_pk_thr = max(-65.0, ref_med_db - 28.0)

            for row in speech_rows:
                cid = row['segment_id']
                _, _, mono, _ = audio_map[cid]
                isls = seg_islands[cid]
                s_idx, e_idx = wave_slices[cid]
                sims = all_sims[s_idx:e_idx]
                c_slice = all_cohost_mat[s_idx:e_idx] if all_cohost_mat is not None else None
                rejected, island_records, margins = [], [], []
                for idx_i, (isl, sim) in enumerate(zip(isls, sims, strict=True)):
                    max_c, best_c, margin = None, '', None
                    if c_slice is not None:
                        c_row = c_slice[idx_i]
                        j_best = int(np.argmax(c_row))
                        max_c = float(c_row[j_best])
                        best_c = cohost_names[j_best]
                        margin = float(sim) - max_c
                    rej, reason = should_reject_cohost_island(float(sim), max_c)
                    if not rej:
                        rej, reason = should_reject_island(isl['dur_sec'], sim, isl['peak_db'], isl['med_db'], ref_med_db)
                    rejected.append(rej)
                    margins.append(margin)
                    rec_isl = dict(
                        start_sec=round(isl['start_sec'], 3), end_sec=round(isl['end_sec'], 3),
                        dur_sec=round(isl['dur_sec'], 3), peak_db=round(isl['peak_db'], 2),
                        med_db=round(isl['med_db'], 2), sim=round(float(sim), 4),
                        rejected=bool(rej), reason=reason,
                    )
                    if max_c is not None:
                        rec_isl['cohost_sim'] = round(max_c, 4)
                        rec_isl['cohost_pane'] = best_c
                        rec_isl['cohost_margin'] = round(margin, 4)
                    island_records.append(rec_isl)
                seg_decisions[cid] = (sims, margins, rejected, island_records)

                db_full = frame_rms_db(mono, SR)
                for isl, rej in zip(isls, rejected, strict=True):
                    if rej or (isl['end_frame'] - isl['start_frame']) < SLIDE_MIN_ISLAND_FRAMES:
                        continue
                    is0, is1 = isl['start_frame'], isl['end_frame']
                    starts = list(range(is0, max(is0 + 1, is1 - SLIDE_WIN_FRAMES + 1), SLIDE_HOP_FRAMES))
                    tail = max(is0, is1 - SLIDE_WIN_FRAMES)
                    if starts[-1] != tail:
                        starts.append(tail)
                    w_bounds = []
                    w_s0 = len(slide_waves)
                    for ws in starts:
                        we = min(is1, ws + SLIDE_WIN_FRAMES)
                        if float(db_full[ws:we].max()) > slide_pk_thr:
                            slide_waves.append(_island_wave_16k(mono, SR, dict(start_frame=ws, end_frame=we)))
                            w_bounds.append((ws - is0, we - is0))
                    if w_bounds:
                        slide_jobs.append((cid, is0, is1, w_bounds, w_s0, len(slide_waves), db_full[is0:is1]))

            slide_embs = _embed_waves(campp_model, slide_waves) if slide_waves else np.zeros((0, 192), dtype=np.float32)
            slide_sims_arr = (slide_embs @ anchor) if len(slide_embs) else np.zeros((0,), dtype=np.float32)
            if len(slide_embs) and cohost_mat is not None:
                slide_cohost_max = (slide_embs @ cohost_mat.T).max(axis=1)
                cohost_win_bad = (slide_cohost_max >= COHOST_MIN_CONF_SIM) & (
                    (slide_sims_arr - slide_cohost_max) < COHOST_SLIDE_MARGIN
                )
                slide_eff_sims = np.where(cohost_win_bad, -1.0, slide_sims_arr).tolist()
            else:
                slide_eff_sims = slide_sims_arr.tolist()
            sub_mutes_by_seg = {row['segment_id']: [] for row in speech_rows}
            for cid, is0, is1, w_bounds, w_s0, w_s1, db_slice in slide_jobs:
                fmax = np.full(is1 - is0, -1.0, dtype=np.float32)
                for (ls, le), s_val in zip(w_bounds, slide_eff_sims[w_s0:w_s1], strict=True):
                    fmax[ls:le] = np.maximum(fmax[ls:le], s_val)
                for rs, re_ in find_mixed_island_mute_spans(fmax, db_slice, ref_med_db):
                    sub_mutes_by_seg[cid].append((is0 + rs, is0 + re_))

            for row in speech_rows:
                cid = row['segment_id']
                path, wav, mono, _ = audio_map[cid]
                isls = seg_islands[cid]
                sims, margins, rejected, island_records = seg_decisions[cid]
                sub_mutes = sub_mutes_by_seg[cid]

                muted_frames = sum(
                    isl['end_frame'] - isl['start_frame']
                    for isl, rej in zip(isls, rejected, strict=True) if rej
                ) + sum(e - s for s, e in sub_mutes)
                total_frames = max(1, math.ceil(len(mono) / FRAME))
                t_write = monotonic()
                updated = wav if wav.shape[1] == 2 else mono
                changed = any(rejected) or bool(sub_mutes)
                if any(rejected):
                    updated = mute_rejected_islands(updated, SR, isls, rejected)
                if sub_mutes:
                    updated = mute_frame_spans(updated, SR, sub_mutes)
                has_signal = bool(updated.any())
                if not has_signal:
                    path.unlink(missing_ok=True)
                elif changed:
                    length = row['end_sample'] - row['start_sample']
                    assert validate_waveform(updated, SR, length / SR) == 0., cid
                    sf.write(path, updated, SR, subtype='PCM_16')
                    saved = read_span(path, 0, length, wav.shape[1])
                    assert sf.info(path).frames == length and sf.info(path).subtype == 'PCM_16', path
                    has_signal = bool(saved.any())
                    if not has_signal:
                        path.unlink(missing_ok=True)

                kept_sims = [float(sim) for sim, rej in zip(sims, rejected, strict=True) if not rej]
                kept_margins = [float(m) for m, rej in zip(margins, rejected, strict=True) if (not rej and m is not None)]
                cohost_muted = sum(1 for r_isl in island_records if r_isl['reason'] == 'cohost_speaker_mismatch')
                final_mono = updated.mean(axis=1) if updated.ndim == 2 else updated
                results[cid] = dict(
                    anchor_ref_db=round(ref_med_db, 2),
                    scan_thr_db=round(scan_thr_db, 2),
                    total_islands=len(isls),
                    muted_islands=int(sum(rejected)),
                    cohost_muted_islands=int(cohost_muted),
                    sub_muted_spans=[[round(s / FPS, 2), round(e / FPS, 2)] for s, e in sub_mutes],
                    muted_ratio=round(min(1.0, muted_frames / total_frames), 6),
                    pre_min_sim=round(min(sims), 4) if sims else None,
                    post_min_sim=round(min(kept_sims), 4) if kept_sims else None,
                    post_mean_sim=round(float(np.mean(kept_sims)), 4) if kept_sims else None,
                    post_min_margin=round(min(kept_margins), 4) if kept_margins else None,
                    all_muted=not has_signal,
                    write_start=t_write,
                    write_end=monotonic(),
                    islands=island_records,
                    omitted_target_islands=[],
                )
                audio_map[cid] = (path, wav, final_mono, row)

            # Read-only audit: flag single-person segments where an audible target-speaker island in
            # ungated audio was completely silenced by ASD gating (e.g., lip occlusion).
            omit_waves, omit_meta = [], []
            for row in speech_rows:
                cid = row['segment_id']
                if row.get('room_face_count', 1) != 1 or row.get('route') == R0 or results[cid]['all_muted']:
                    continue
                ug_path = pool.ungated_path(out, row)
                if not ug_path.is_file():
                    continue
                ctx_lo, ctx_hi = pool.context_bounds(row)
                ug_ctx = read_span(ug_path, 0, ctx_hi - ctx_lo, 1)[:, 0]
                seg_ug = ug_ctx[row['start_sample'] - ctx_lo:row['end_sample'] - ctx_lo]
                cl_db = frame_rms_db(audio_map[cid][2], SR, FPS)
                for isl in detect_voiced_islands(seg_ug, SR, thr_db=ANCHOR_THR_DB):
                    s_f, e_f = isl['start_frame'], isl['end_frame']
                    cl_active = float((cl_db[s_f:e_f] > -65.0).mean()) if e_f > s_f else 0.0
                    if (
                        cl_active < 0.25
                        and isl['dur_sec'] >= OMITTED_SPEECH_DUR_SEC
                        and isl['peak_db'] > ref_med_db - OMITTED_SPEECH_DROP_DB
                    ):
                        omit_waves.append(_island_wave_16k(seg_ug, SR, isl))
                        omit_meta.append((cid, isl))
            if omit_waves:
                omit_sims = (_embed_waves(campp_model, omit_waves) @ anchor).tolist()
                for (cid, isl), sim in zip(omit_meta, omit_sims, strict=True):
                    if sim >= OMITTED_SPEECH_SIM:
                        results[cid]['omitted_target_islands'].append(dict(
                            start_sec=round(isl['start_sec'], 2),
                            end_sec=round(isl['end_sec'], 2),
                            dur_sec=round(isl['dur_sec'], 2),
                            peak_db=round(isl['peak_db'], 2),
                            sim=round(float(sim), 4),
                        ))

        if r4_rows:
            r4_metrics, r4_waves, r4_paths = [], [], {}
            refined_dir = out / 'work' / 'refined_asd'
            for row in r4_rows:
                cid = row['segment_id']
                path = pool.clean_path(out, row)
                wav, rate = sf.read(path, dtype='float32', always_2d=True)
                assert rate == SR and len(wav) == row['end_sample'] - row['start_sample'], (path, wav.shape)
                mono = wav.mean(axis=1)
                r4_paths[cid] = path
                with np.load(refined_dir / f'{cid}.npz', allow_pickle=False) as z:
                    den_s = z['denoised_scores']
                    vis = z['visible']
                scores_v = den_s[vis] if vis.any() else den_s
                assert len(scores_v) > 0 and np.isfinite(scores_v).all(), cid
                r4_metrics.append(dict(
                    segment_id=cid,
                    duration_sec=float(row['duration_sec']),
                    den_asd_mean=float(scores_v.mean()),
                    den_asd_p90=float(np.percentile(scores_v, 90)),
                    has_signal=bool(mono.any()),
                ))
                n_frames = max(1, math.ceil(len(mono) / FRAME))
                r4_waves.append(_island_wave_16k(mono, SR, dict(start_frame=0, end_frame=n_frames)))
            r4_embs = _embed_waves(campp_model, r4_waves)
            r4_decisions = verify_r4_singing_decisions(r4_metrics, r4_embs, anchor)
            for row in r4_rows:
                cid = row['segment_id']
                dec = r4_decisions[cid]
                t_write = monotonic()
                if not dec['verified']:
                    r4_paths[cid].unlink(missing_ok=True)
                results[cid] = dict(
                    anchor_ref_db=round(ref_med_db, 2),
                    total_islands=0,
                    muted_islands=0,
                    sub_muted_spans=[],
                    muted_ratio=0.0 if dec['verified'] else 1.0,
                    pre_min_sim=None,
                    post_min_sim=None,
                    post_mean_sim=None,
                    all_muted=not dec['verified'],
                    singing_verified=bool(dec['verified']),
                    singing_verified_mode=dec['mode'],
                    singing_speech_sim=dec['speech_sim'],
                    singing_anchor_sim=dec['singing_sim'],
                    den_asd_mean=dec['den_asd_mean'],
                    den_asd_p90=dec['den_asd_p90'],
                    write_start=t_write,
                    write_end=monotonic(),
                    islands=[],
                    omitted_target_islands=[],
                )
    return results


def _onset_window_audio(ungated_seg: np.ndarray, clean_mono: np.ndarray, sr: int = SR) -> np.ndarray:
    """Keep ungated audio within [island - 0.8s, island + 0.4s] around every surviving clean island."""
    n_samples = len(clean_mono)
    n_frames = math.ceil(n_samples / FRAME)
    islands = detect_voiced_islands(clean_mono, sr, thr_db=ANCHOR_THR_DB, gap_frames=ISLAND_GAP_FRAMES, min_frames=3)
    if not islands:
        return ungated_seg
    pre = round(ONSET_WINDOW_PRE_SEC * FPS)
    post = round(ONSET_WINDOW_POST_SEC * FPS)
    mask = np.zeros(n_frames, dtype=np.bool_)
    for isl in islands:
        mask[max(0, isl['start_frame'] - pre):min(n_frames, isl['end_frame'] + post)] = True
    gain = smooth_mask_gain(mask, n_samples, sr, fps=FPS, fade_ms=20.0, floor_db=None)
    return (ungated_seg * gain).astype(np.float32, copy=False)


def extend_truncated_boundary(
    clean_mono: np.ndarray,
    ungated_mono: np.ndarray,
    den_scores: np.ndarray,
    *,
    repair_onset: bool,
    repair_offset: bool,
    cohost_scores: np.ndarray | None = None,
    sr: int = SR,
    fps: int = FPS,
) -> tuple[np.ndarray | None, int, int, int, int]:
    """Extend a gated segment's onset/offset along contiguous voiced ungated frames without altering internal mutes.

    Returns (candidate_mono | None, onset_added_frames, offset_added_frames, new_lo_frame, new_hi_frame).
    """
    assert clean_mono.ndim == 1 and ungated_mono.shape == clean_mono.shape, (clean_mono.shape, ungated_mono.shape)
    step = sr // fps
    n_samples = len(clean_mono)
    n_frames = math.ceil(n_samples / step)
    assert len(den_scores) == n_frames, (len(den_scores), n_frames)
    if cohost_scores is not None:
        assert len(cohost_scores) == n_frames and np.isfinite(cohost_scores).all(), cohost_scores.shape
    if not (repair_onset or repair_offset) or not clean_mono.any():
        return None, 0, 0, 0, 0

    cl_db = frame_rms_db(clean_mono, sr, fps)
    active = cl_db > -65.0
    if not active.any():
        return None, 0, 0, 0, 0
    f_first = int(np.flatnonzero(active)[0])
    f_last = int(np.flatnonzero(active)[-1]) + 1
    ug_db = frame_rms_db(ungated_mono, sr, fps)
    speech_thr = max(REPAIR_SPEECH_FLOOR_DB, float(np.median(cl_db[active])) - REPAIR_SPEECH_DROP_DB)

    new_lo, new_hi = f_first, f_last
    if repair_onset and f_first > 0:
        limit = max(0, f_first - REPAIR_MAX_FRAMES)
        gap = 0
        best = f_first
        for t in range(f_first - 1, limit - 1, -1):
            if float(den_scores[t]) <= REPAIR_SCORE_GUARD:
                break
            if cohost_scores is not None and float(cohost_scores[t]) >= 0.0:
                break
            if float(ug_db[t]) > speech_thr:
                best = t
                gap = 0
            else:
                gap += 1
                if gap > REPAIR_MAX_GAP_FRAMES:
                    break
        if best < f_first:
            new_lo = max(0, best - REPAIR_MARGIN_FRAMES)

    if repair_offset and f_last < n_frames:
        limit = min(n_frames, f_last + REPAIR_MAX_FRAMES)
        gap = 0
        best = f_last
        for t in range(f_last, limit):
            if float(den_scores[t]) <= REPAIR_SCORE_GUARD:
                break
            if cohost_scores is not None and float(cohost_scores[t]) >= 0.0:
                break
            if float(ug_db[t]) > speech_thr:
                best = t + 1
                gap = 0
            else:
                gap += 1
                if gap > REPAIR_MAX_GAP_FRAMES:
                    break
        if best > f_last:
            new_hi = min(n_frames, best + REPAIR_MARGIN_FRAMES)

    onset_added = f_first - new_lo
    offset_added = new_hi - f_last
    if onset_added == 0 and offset_added == 0:
        return None, 0, 0, f_first, f_last

    out = clean_mono.astype(np.float32, copy=True)
    fade_n = max(1, round(sr * REPAIR_FADE_MS / 1000.0))

    if onset_added > 0:
        # Splice ungated onset up to f_first + 2 frames (overwriting old gate fade-in) and crossfade into clean.
        splice_end = min(n_samples, (f_first + 2) * step)
        splice_start = new_lo * step
        seg = ungated_mono[splice_start:splice_end].astype(np.float32, copy=True)
        if new_lo > 0:
            fn = min(fade_n, len(seg))
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fn, dtype=np.float32)))
            seg[:fn] *= ramp
        blend_start = min(f_first * step, splice_end)
        blend_len = splice_end - blend_start
        if blend_len > 0:
            w = np.linspace(0.0, 1.0, blend_len, dtype=np.float32)
            seg[blend_start - splice_start:] = (1.0 - w) * seg[blend_start - splice_start:] + w * out[blend_start:splice_end]
        out[splice_start:splice_end] = seg

    if offset_added > 0:
        splice_start = max(0, (f_last - 2) * step)
        splice_end = min(n_samples, new_hi * step)
        seg = ungated_mono[splice_start:splice_end].astype(np.float32, copy=True)
        if new_hi < n_frames:
            fn = min(fade_n, len(seg))
            ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fn, dtype=np.float32)))
            seg[-fn:] *= ramp
        blend_end = min(f_last * step, splice_end)
        blend_len = blend_end - splice_start
        if blend_len > 0:
            w = np.linspace(0.0, 1.0, blend_len, dtype=np.float32)
            seg[:blend_len] = (1.0 - w) * out[splice_start:blend_end] + w * seg[:blend_len]
        out[splice_start:splice_end] = seg

    assert out.shape == clean_mono.shape and np.isfinite(out).all()
    return np.clip(out, -1.0, 1.0), onset_added, offset_added, new_lo, new_hi


def audit_and_repair_asr_truncation(sv_model, campp_model, rows: list[dict], out) -> dict:
    """Run SenseVoice boundary audit and safely auto-repair verified streamer onset/offset truncations pre-stitch."""
    from src.eval.eval_nvasr import parse_text
    from . import stage0_scan as scan, stage2_denoise_pool as pool
    from .router import R0, R3, R4

    results = audit_asr_truncation(sv_model, rows, out)
    if not rows:
        return results

    # Never blindly auto-extend R3 / multi-face overlap segments (risk of pulling co-host speech back in).
    flagged = [
        row for row in rows
        if row['route'] not in (R0, R3)
        and row.get('multi_face_state') != 'overlap'
        and (
            results[row['segment_id']]['onset_del_chars'] >= 1
            or results[row['segment_id']]['offset_del_chars'] >= 2
        )
    ]
    if not flagged:
        return results

    # Build per-video CAM++ speech anchors (plus co-host bank for multi-face videos) only for flagged speech videos.
    speech_vids = {r['video_id'] for r in flagged if r['route'] != R4}
    anchors: dict[str, np.ndarray | None] = {}
    cohost_banks: dict[str, dict[str, np.ndarray]] = {}
    caches: dict[str, dict | None] = {}
    for vid in speech_vids:
        cache_file = out / 'light_asd' / f'{vid}.npz'
        cache = scan.load_cache(out, vid) if cache_file.is_file() else None
        caches[vid] = cache
        is_mf = bool(cache is not None and cohost_panes(cache))
        raw_t_anc, _, c_ancs = build_multiface_speaker_bank(campp_model, vid, cache) if is_mf else (None, -40.0, {})
        cohost_banks[vid] = c_ancs
        anchor_meta, anchor_waves = [], []
        for row in rows:
            if row['video_id'] != vid or row['route'] == R4:
                continue
            if is_mf and row.get('multi_face_state') != 'solo_target':
                continue
            mono = read_span(pool.clean_path(out, row), 0, row['end_sample'] - row['start_sample']).mean(axis=1)
            for isl in detect_voiced_islands(mono, SR, thr_db=ANCHOR_THR_DB):
                anchor_meta.append(dict(isl, segment_id=row['segment_id'], ced_speech=row['ced_speech']))
                anchor_waves.append(_island_wave_16k(mono, SR, isl))
        if anchor_waves:
            anchor, _ = build_speaker_anchor(_embed_waves(campp_model, anchor_waves), anchor_meta)
            anchors[vid] = anchor
        else:
            anchors[vid] = raw_t_anc

    refined_dir = out / 'work' / 'refined_asd'
    for row in flagged:
        cid, vid = row['segment_id'], row['video_id']
        old = results[cid]
        length = row['end_sample'] - row['start_sample']
        clean_path = pool.clean_path(out, row)
        clean_mono = read_span(clean_path, 0, length, 1)[:, 0]
        ctx_lo, ctx_hi = pool.context_bounds(row)
        ungated_ctx = read_span(pool.ungated_path(out, row), 0, ctx_hi - ctx_lo, 1)[:, 0]
        ungated_mono = ungated_ctx[row['start_sample'] - ctx_lo:row['end_sample'] - ctx_lo]
        with np.load(refined_dir / f'{cid}.npz', allow_pickle=False) as z:
            den_scores = z['denoised_scores']
        cohost_sc = cohost_max_scores(caches[vid], scan.frame_slice(row)) if caches.get(vid) is not None else None

        cand, onset_add, offset_add, new_lo, new_hi = extend_truncated_boundary(
            clean_mono, ungated_mono, den_scores,
            repair_onset=old['onset_del_chars'] >= 1,
            repair_offset=old['offset_del_chars'] >= 2,
            cohost_scores=cohost_sc,
        )
        if cand is None:
            continue

        # CAM++ speaker safety gate for speech routes so non-target singers/guests are never pulled back in.
        if row['route'] != R4 and anchors.get(vid) is not None:
            anchor = anchors[vid]
            c_ancs = cohost_banks.get(vid) or {}
            c_mat = np.stack(list(c_ancs.values()), axis=0) if c_ancs else None
            n_frames = len(den_scores)
            f_first = new_lo + onset_add
            f_last = new_hi - offset_add
            checks = []
            if onset_add > 0:
                checks.append((new_lo, min(n_frames, f_first + 15), new_lo, f_first))
            if offset_add > 0:
                checks.append((max(0, f_last - 15), new_hi, f_last, new_hi))
            safe = True
            for b0, b1, s0, s1 in checks:
                b_emb = _embed_waves(campp_model, [_island_wave_16k(cand, SR, dict(start_frame=b0, end_frame=b1))])[0]
                b_sim = float(b_emb @ anchor)
                b_cmax = float((b_emb @ c_mat.T).max()) if c_mat is not None else None
                if b_sim < REPAIR_BOUNDARY_MIN_SIM or should_reject_cohost_island(b_sim, b_cmax)[0]:
                    safe = False
                    break
                if s1 - s0 >= 15:
                    s_emb = _embed_waves(campp_model, [_island_wave_16k(cand, SR, dict(start_frame=s0, end_frame=s1))])[0]
                    s_sim = float(s_emb @ anchor)
                    s_cmax = float((s_emb @ c_mat.T).max()) if c_mat is not None else None
                    if s_sim < REPAIR_LONG_SPAN_MIN_SIM or should_reject_cohost_island(s_sim, s_cmax)[0]:
                        safe = False
                        break
            if not safe:
                continue

        # Re-verify with SenseVoice: accept only if truncation strictly decreases without hurting the other edge.
        cand_16k = resample_audio(cand, SR, EVAL_16K_SR)
        pred_cand, = sv_model.generate(input=cand_16k, fs=EVAL_16K_SR, language='zh', use_itn=False, batch_size_s=0)
        parsed_cand = parse_text(cid, '', pred_cand['text'])
        new_diff = compute_boundary_truncation(old['sv_window_text'], parsed_cand['sv_clean_text'])
        if new_diff['onset_del_chars'] > 0 and not has_boundary_gate_cut(cand, ungated_mono, 'onset'):
            new_diff['onset_del_chars'], new_diff['onset_del_text'] = 0, ''
        if new_diff['offset_del_chars'] > 0 and not has_boundary_gate_cut(cand, ungated_mono, 'offset'):
            new_diff['offset_del_chars'], new_diff['offset_del_text'] = 0, ''
        improved = (
            new_diff['onset_del_chars'] <= old['onset_del_chars']
            and new_diff['offset_del_chars'] <= old['offset_del_chars']
            and (
                new_diff['onset_del_chars'] < old['onset_del_chars']
                or new_diff['offset_del_chars'] < old['offset_del_chars']
            )
        )
        if not improved:
            continue

        assert validate_waveform(cand, SR, length / SR) == 0., cid
        sf.write(clean_path, cand, SR, subtype='PCM_16')
        saved = read_span(clean_path, 0, length, 1)
        assert sf.info(clean_path).frames == length and sf.info(clean_path).subtype == 'PCM_16' and saved.any(), clean_path
        results[cid] = dict(
            sv_clean_text=parsed_cand['sv_clean_text'],
            sv_clean_events=parsed_cand['sv_events'],
            sv_window_text=old['sv_window_text'],
            truncation_repaired=True,
            repaired_onset_frames=int(onset_add),
            repaired_offset_frames=int(offset_add),
            **new_diff,
        )
    return results


def audit_asr_truncation(sv_model, rows: list[dict], out) -> dict:
    """Run independent SenseVoice comparison between onset-window ungated SE and final clean audio."""
    from src.eval.eval_nvasr import parse_text
    from . import stage2_denoise_pool as pool
    from .router import R0

    if not rows:
        return {}
    results = {}
    for row in rows:
        cid, vid = row['segment_id'], row['video_id']
        length = row['end_sample'] - row['start_sample']
        clean_wav = read_span(pool.clean_path(out, row), 0, length).mean(axis=1)

        if row['route'] == R0:
            ungated_seg = read_span(wav_path(vid), row['start_sample'], row['end_sample'], 2).mean(axis=1)
        else:
            ctx_lo, ctx_hi = pool.context_bounds(row)
            ungated_ctx = read_span(pool.ungated_path(out, row), 0, ctx_hi - ctx_lo, 1)[:, 0]
            ungated_seg = ungated_ctx[row['start_sample'] - ctx_lo:row['end_sample'] - ctx_lo]
        assert len(ungated_seg) == length, (cid, len(ungated_seg), length)

        win_audio = _onset_window_audio(ungated_seg, clean_wav, SR)
        clean_16k = resample_audio(clean_wav, SR, EVAL_16K_SR)
        win_16k = resample_audio(win_audio, SR, EVAL_16K_SR)

        pred_clean, = sv_model.generate(input=clean_16k, fs=EVAL_16K_SR, language='zh', use_itn=False, batch_size_s=0)
        pred_win, = sv_model.generate(input=win_16k, fs=EVAL_16K_SR, language='zh', use_itn=False, batch_size_s=0)
        parsed_clean = parse_text(cid, '', pred_clean['text'])
        parsed_win = parse_text(cid, '', pred_win['text'])
        diff = compute_boundary_truncation(parsed_win['sv_clean_text'], parsed_clean['sv_clean_text'])
        if diff['onset_del_chars'] > 0 and not has_boundary_gate_cut(clean_wav, ungated_seg, 'onset'):
            diff['onset_del_chars'], diff['onset_del_text'] = 0, ''
        if diff['offset_del_chars'] > 0 and not has_boundary_gate_cut(clean_wav, ungated_seg, 'offset'):
            diff['offset_del_chars'], diff['offset_del_text'] = 0, ''
        results[cid] = dict(
            sv_clean_text=parsed_clean['sv_clean_text'],
            sv_clean_events=parsed_clean['sv_events'],
            sv_window_text=parsed_win['sv_clean_text'],
            **diff,
        )
    return results


def scan_fine_speaker_purity(
    mono: np.ndarray,
    anchor: np.ndarray,
    ref_med_db: float,
    campp_model,
    *,
    sr: int = SR,
    fps: int = FPS,
) -> dict:
    """Measure fine 0.60 s sliding-window CAM++ similarity over active frames to detect background singing."""
    from .bg_vocal_sep import BG_VOCAL_HOP_FRAMES, BG_VOCAL_WIN_FRAMES, BG_VOCAL_WIN_SIM_THR

    if not mono.any():
        return dict(win_n=0, low_wins=0, low_ratio=0.0, mean_sim=None, p10_sim=None)
    db = frame_rms_db(mono, sr, fps)
    thr = max(-62.0, float(ref_med_db) - 26.0)
    n_f = len(db)
    w_waves = []
    for ws in range(0, max(1, n_f - BG_VOCAL_WIN_FRAMES + 1), BG_VOCAL_HOP_FRAMES):
        we = min(n_f, ws + BG_VOCAL_WIN_FRAMES)
        if float(db[ws:we].max()) > thr and float((db[ws:we] > thr - 6.0).mean()) >= 0.5:
            w_waves.append(_island_wave_16k(mono, sr, dict(start_frame=ws, end_frame=we)))
    if not w_waves:
        return dict(win_n=0, low_wins=0, low_ratio=0.0, mean_sim=None, p10_sim=None)
    sims = (_embed_waves(campp_model, w_waves) @ anchor).tolist()
    low_wins = sum(s < BG_VOCAL_WIN_SIM_THR for s in sims)
    return dict(
        win_n=len(sims),
        low_wins=int(low_wins),
        low_ratio=round(float(low_wins / len(sims)), 4),
        mean_sim=round(float(np.mean(sims)), 4),
        p10_sim=round(float(np.percentile(sims, 10)), 4),
    )


def plan_bg_vocal_sep(campp_model, payload: dict, out) -> dict:
    """Scan single-face R2 heavy-BGM segments for residual background vocals and build 8 s enrollments."""
    from . import bg_vocal_sep as bgs, stage2_denoise_pool as pool
    from .router import R0, R1, R2

    rows = payload['rows']
    speaker_map = payload['speaker_map']
    sep_dir = out / 'work' / 'bg_vocal_sep'
    sep_dir.mkdir(parents=True, exist_ok=True)

    # Pre-filter to videos that even have a single-face R2 diarizen>=2 BGM segment.
    pre_cands = [
        r for r in rows
        if r.get('route') == R2
        and r.get('room_face_count', 1) == 1
        and int(r.get('diarizen_est_speakers') or 0) >= 2
        and (float(r.get('ced_music') or 0.0) >= bgs.BG_VOCAL_MIN_CED_MUSIC or r.get('sv_has_bgm'))
        and not (speaker_map.get(r['segment_id']) or {}).get('all_muted', True)
    ]
    if not pre_cands:
        return dict(candidates=[], fine_before={}, enrolled_sec={})

    target_vids = sorted({r['video_id'] for r in pre_cands})
    anchors: dict[str, np.ndarray] = {}
    ref_dbs: dict[str, float] = {}
    for vid in target_vids:
        meta, waves = [], []
        for r in rows:
            if r['video_id'] != vid or r.get('route') not in (R0, R1, R2):
                continue
            if (speaker_map.get(r['segment_id']) or {}).get('all_muted', True):
                continue
            p = pool.clean_path(out, r)
            if not p.is_file():
                continue
            mono = read_span(p, 0, r['end_sample'] - r['start_sample']).mean(axis=1)
            for isl in detect_voiced_islands(mono, SR, thr_db=ANCHOR_THR_DB):
                meta.append(dict(isl, segment_id=r['segment_id'], ced_speech=r['ced_speech']))
                waves.append(_island_wave_16k(mono, SR, isl))
        if waves:
            anc, rdb = build_speaker_anchor(_embed_waves(campp_model, waves), meta)
            if anc is not None:
                anchors[vid], ref_dbs[vid] = anc, rdb

    fine_before: dict[str, dict] = {}
    for r in pre_cands:
        vid, cid = r['video_id'], r['segment_id']
        if vid not in anchors:
            continue
        mono = read_span(pool.clean_path(out, r), 0, r['end_sample'] - r['start_sample']).mean(axis=1)
        fine_before[cid] = scan_fine_speaker_purity(mono, anchors[vid], ref_dbs[vid], campp_model)

    selected = bgs.select_bg_vocal_sep_candidates(pre_cands, speaker_map, fine_before)
    if not selected:
        return dict(candidates=[], fine_before=fine_before, enrolled_sec={})

    exclude_ids = {r['segment_id'] for r in selected}
    enrolled_sec: dict[str, float] = {}
    for vid in sorted({r['video_id'] for r in selected}):
        dur = bgs.build_video_enrollment_wav(
            vid, rows, speaker_map, exclude_ids, out, sep_dir / f'enroll_{vid}_16k.wav',
        )
        enrolled_sec[vid] = round(dur, 2)
        np.savez(sep_dir / f'anchor_{vid}.npz', anchor=anchors[vid], ref_db=np.float32(ref_dbs[vid]))

    final_cands = [r for r in selected if enrolled_sec.get(r['video_id'], 0.0) >= bgs.ENROLL_MIN_SEC]
    return dict(candidates=final_cands, fine_before=fine_before, enrolled_sec=enrolled_sec)


def verify_and_commit_bg_vocal_sep(sv_model, campp_model, payload: dict, out) -> dict:
    """Verify USEF+SR48k candidates with SenseVoice+CAM++ anti-deletion guard; commit only strict improvements."""
    import shutil
    from src.eval.eval_nvasr import parse_text
    from . import bg_vocal_sep as bgs, stage2_denoise_pool as pool

    candidates = payload['candidates']
    fine_before = payload['fine_before']
    sep_dir = out / 'work' / 'bg_vocal_sep'
    decisions: dict[str, dict] = {}
    updated_speakers: dict[str, dict] = {}
    anchors: dict[str, tuple[np.ndarray, float]] = {}

    for row in candidates:
        cid, vid = row['segment_id'], row['video_id']
        cand_path = sep_dir / f'{cid}_cand.wav'
        matched_ctx_path = sep_dir / f'{cid}_sr48_matched_ctx.wav'
        asd_path = sep_dir / f'{cid}_asd.npz'
        if not (cand_path.is_file() and matched_ctx_path.is_file() and asd_path.is_file()):
            decisions[cid] = dict(accepted=False, reason='missing_candidate')
            continue

        if vid not in anchors:
            with np.load(sep_dir / f'anchor_{vid}.npz', allow_pickle=False) as z:
                anchors[vid] = (z['anchor'].astype(np.float32), float(z['ref_db'].item()))
        anchor, ref_med_db = anchors[vid]
        scan_thr_db = max(ISLAND_MIN_THR_DB, ref_med_db - 32.0)

        length = row['end_sample'] - row['start_sample']
        old_clean_path = pool.clean_path(out, row)
        old_mono = read_span(old_clean_path, 0, length).mean(axis=1)
        cand_mono = read_span(cand_path, 0, length, 1)[:, 0]

        # Run the same Stage 2c island filter on cand_mono so residual isolated singing bursts are muted too.
        isls = detect_voiced_islands(cand_mono, SR, thr_db=scan_thr_db)
        embs = _embed_waves(campp_model, [_island_wave_16k(cand_mono, SR, isl) for isl in isls]) if isls else np.zeros((0, 192), dtype=np.float32)
        sims = (embs @ anchor).tolist() if len(embs) else []
        rejected, island_records = [], []
        for isl, sim in zip(isls, sims, strict=True):
            rej, reason = should_reject_island(isl['dur_sec'], sim, isl['peak_db'], isl['med_db'], ref_med_db)
            rejected.append(rej)
            island_records.append(dict(
                start_sec=round(isl['start_sec'], 3), end_sec=round(isl['end_sec'], 3),
                dur_sec=round(isl['dur_sec'], 3), peak_db=round(isl['peak_db'], 2),
                med_db=round(isl['med_db'], 2), sim=round(float(sim), 4),
                rejected=bool(rej), reason=reason,
            ))
        final_cand = mute_rejected_islands(cand_mono, SR, isls, rejected) if any(rejected) else cand_mono
        fine_after = scan_fine_speaker_purity(final_cand, anchor, ref_med_db, campp_model)

        # Anti-deletion SenseVoice check comparing pre-USEF clean vs post-USEF candidate.
        old_16k = resample_audio(old_mono, SR, EVAL_16K_SR)
        new_16k = resample_audio(final_cand, SR, EVAL_16K_SR)
        pred_old, = sv_model.generate(input=old_16k, fs=EVAL_16K_SR, language='zh', use_itn=False, batch_size_s=0)
        pred_new, = sv_model.generate(input=new_16k, fs=EVAL_16K_SR, language='zh', use_itn=False, batch_size_s=0)
        old_chars = len(normalize_asr_text(parse_text(cid, '', pred_old['text'])['sv_clean_text']))
        new_chars = len(normalize_asr_text(parse_text(cid, '', pred_new['text'])['sv_clean_text']))

        accepted, reason = bgs.should_accept_bg_vocal_sep(
            fine_before[cid], fine_after, old_chars, new_chars, has_signal=bool(final_cand.any()),
        )
        decisions[cid] = dict(
            accepted=bool(accepted),
            reason=reason,
            old_low_wins=fine_before[cid]['low_wins'],
            new_low_wins=fine_after['low_wins'],
            old_mean_sim=fine_before[cid]['mean_sim'],
            new_mean_sim=fine_after['mean_sim'],
            old_chars=int(old_chars),
            new_chars=int(new_chars),
        )
        if not accepted:
            continue

        assert validate_waveform(final_cand, SR, length / SR) == 0., cid
        t_write = monotonic()
        sf.write(old_clean_path, final_cand, SR, subtype='PCM_16')
        saved = read_span(old_clean_path, 0, length, 1)
        assert sf.info(old_clean_path).frames == length and sf.info(old_clean_path).subtype == 'PCM_16' and saved.any(), old_clean_path
        shutil.copyfile(matched_ctx_path, pool.ungated_path(out, row))
        shutil.copyfile(asd_path, out / 'work' / 'refined_asd' / f'{cid}.npz')

        kept_sims = [float(sim) for sim, rej in zip(sims, rejected, strict=True) if not rej]
        muted_frames = sum(
            isl['end_frame'] - isl['start_frame']
            for isl, rej in zip(isls, rejected, strict=True) if rej
        )
        total_frames = max(1, math.ceil(len(final_cand) / FRAME))
        updated_speakers[cid] = dict(
            anchor_ref_db=round(ref_med_db, 2),
            scan_thr_db=round(scan_thr_db, 2),
            total_islands=len(isls),
            muted_islands=int(sum(rejected)),
            cohost_muted_islands=0,
            sub_muted_spans=[],
            muted_ratio=round(min(1.0, muted_frames / total_frames), 6),
            pre_min_sim=round(min(sims), 4) if sims else None,
            post_min_sim=round(min(kept_sims), 4) if kept_sims else None,
            post_mean_sim=round(float(np.mean(kept_sims)), 4) if kept_sims else None,
            post_min_margin=None,
            all_muted=False,
            write_start=t_write,
            write_end=monotonic(),
            islands=island_records,
            omitted_target_islands=[],
        )
    return dict(decisions=decisions, updated_speakers=updated_speakers)
