"""Weighted GPU placement and sample-locked, batched enhancement for the kept routes."""
import argparse
from importlib.resources import files
import math
from time import monotonic

import numpy as np
import soundfile as sf

from scripts.cigai77 import bench_phase1 as phase1
from src.denoise.asd_gate import apply_asd_soft_gate
from src.denoise.contract import EVAL_16K_SR, resample_audio, validate_waveform
from src.denoise.runners import av_tse_runner as av, sr48k_runner as sr48
from src.denoise.runners.clearervoice_runner import overlap_add
from src.denoise.runners.urgent26_runner import OVERLAP_SEC, FLOW_STEPS
from .router import R0, R1, R2, R3, R4
from .segmenter import FRAME, SR, cohost_max_scores, read_span, wav_path
from .stage0_scan import (
    BACKTRACK_GATE,
    BLOCK_FRAMES,
    GATE,
    MULTI_FACE_OVERLAP_GATE,
    MULTI_FACE_SOLO_GATE,
    frame_slice,
    load_cache,
)

SPEED = {R1: 14.16, R2: 2.35, R3: 1.5, R4: 16.0}
WORKERS = {R1: 4, R2: 3, R3: 1, R4: 2}
BATCH = 8
CONTEXT = SR // 2
WINDOW = phase1.CHUNK
OVERLAP = OVERLAP_SEC * SR
HOP = WINDOW - OVERLAP


def allocation(rows, *, gpus=phase1.GPUS):
    seconds = {key: sum(r['duration_sec'] for r in rows if r['route'] == key) / speed
               for key, speed in SPEED.items()}
    cards = {key: [] for key in SPEED}
    active = [key for key in SPEED if seconds[key]]
    if len(gpus) < len(active):
        for key in active:
            cards[key] = list(gpus)
        return seconds, cards
    free = list(gpus)
    max_r3 = max(1, len(gpus) // 4)
    for key in active:
        if free:
            cards[key].append(free.pop(0))
    while free and active:
        # Cap R3 cards (1 on 4-GPU, 2 on 8-GPU) and divide remaining cards by projected finish time.
        eligible = [k for k in active if k != R3 or len(cards[R3]) < max_r3] or active
        key = max(eligible, key=lambda k: seconds[k] / len(cards[k]))
        cards[key].append(free.pop(0))
    return seconds, cards


def context_bounds(row):
    start, end, total = row['start_sample'], row['end_sample'], row['total_samples']
    assert 0 <= start < end <= total, row['segment_id']
    return max(0, start - CONTEXT), min(total, end + CONTEXT)


def offsets(length):
    assert length > 0, length
    return range(0, max(0, math.ceil((length - WINDOW) / HOP)) * HOP + 1, HOP)


def worker_groups(rows, cards, *, max_workers_per_gpu=None):
    groups = []
    for kind, devices in cards.items():
        w_per_gpu = WORKERS[kind] if max_workers_per_gpu is None else min(WORKERS[kind], max_workers_per_gpu)
        jobs = [(kind, gpu, []) for gpu in devices * max(1, w_per_gpu)]
        loads = [0] * len(jobs)
        subset = [row for row in rows if row['route'] == kind]

        def cost(row):
            lo, hi = context_bounds(row)
            return len(offsets(hi - lo)) if kind not in (R3, R4) else hi - lo

        for row in sorted(subset, key=cost, reverse=True):
            index = int(np.argmin(loads))
            jobs[index][2].append(row)
            loads[index] += cost(row)
        groups.extend(job for job in jobs if job[2])
    return groups


def clean_path(out, row):
    return out / 'clean_segments' / row['video_id'] / (row['segment_id'] + '.wav')


def ungated_path(out, row):
    return out / 'work' / 'ungated' / row['video_id'] / (row['segment_id'] + '.wav')


def load_cascade():
    import torch
    import yaml
    from clearvoice.models.av_mossformer2_tse.av_mossformer2 import AV_MossFormer2_TSE_16K

    config = files('clearvoice').joinpath('config/inference/AV_MossFormer2_TSE_16K.yaml')
    params = argparse.Namespace(**yaml.safe_load(config.read_text()))
    params.network_audio = argparse.Namespace(**params.network_audio)
    params.network_reference = argparse.Namespace(**params.network_reference)
    params.device = 'cuda:0'
    assert params.sampling_rate == EVAL_16K_SR and params.network_reference.cue == 'lip', params
    model = AV_MossFormer2_TSE_16K(params).model
    state = torch.load(av.WEIGHTS / 'av_mossformer2.pt', map_location='cpu', weights_only=True)['model']
    model.load_state_dict({key.removeprefix('module.'): val for key, val in state.items()})
    # Use a reversible per-clip gain with the resident SR model's 0.95 training peak.
    return model.eval().cuda(), params, sr48.load_moss({'input_peak_abs': 1.0})


def target_crops(work, vid, first, last):
    pieces = []
    for offset in range(first // BLOCK_FRAMES * BLOCK_FRAMES, last, BLOCK_FRAMES):
        path = work / f'{vid}_target_{offset}.npy'
        crops = np.load(path, mmap_mode='r', allow_pickle=False)
        pieces.append(crops[max(0, first - offset):last - offset])
    result = np.concatenate(pieces)
    assert result.shape == (last - first, av.FACE_SIZE, av.FACE_SIZE) and result.dtype == np.uint8, (vid, result.shape)
    return result


def separate(cascade, audio, row, work):
    from clearvoice.utils.decode import decode_one_audio_AV_MossFormer2_TSE_16K

    model, params, restore = cascade
    start, end = context_bounds(row)
    first, last = start // FRAME, math.ceil(end / FRAME)
    assert audio.shape == (end - start,), (row['segment_id'], audio.shape)
    crops = target_crops(work, row['video_id'], first, last)
    visual = (crops.astype(np.float32) / 255 - av.VISUAL_MEAN) / av.VISUAL_STD
    # The extra 0.5 s is 12.5 frames. Pad to the containing frames, undo this offset after TSE.
    aligned = np.pad(audio, (start - first * FRAME, last * FRAME - end))
    wave = resample_audio(aligned, SR, EVAL_16K_SR)
    peak = np.abs(wave).max()
    assert peak > 0 and wave.shape == (len(crops) * av.FRAME_SAMPLES,), (row['segment_id'], peak, wave.shape)
    tse = decode_one_audio_AV_MossFormer2_TSE_16K(model, ((wave / peak)[None], visual[None]), params)
    assert tse.shape == wave.shape and np.isfinite(tse).all(), (row['segment_id'], tse.shape)
    up = resample_audio(tse.astype(np.float32) * peak, EVAL_16K_SR, SR)
    up = up[start - first * FRAME:end - first * FRAME]
    peak = np.abs(up).max()
    assert up.shape == audio.shape and peak > 0 and np.isfinite(peak), (row['segment_id'], up.shape, peak)
    return overlap_add(up / peak, WINDOW, OVERLAP, restore) * peak


def batch_enhance(infer, rows, *, batch_size=BATCH):
    """Pack the Phase 1 eight-second windows across segments, then reproduce runner OLA."""
    chunks, seeds, spans = [], [], []
    for row in rows:
        start, end = context_bounds(row)
        audio = read_span(wav_path(row['video_id']), start, end, 2).mean(axis=1)
        begin = len(chunks)
        for i, offset in enumerate(offsets(len(audio))):
            chunk = audio[offset:offset + WINDOW]
            chunks.append(np.pad(chunk, (0, WINDOW - len(chunk))))
            seeds.append((row['ordinal'] << 16) + i)
        spans.append((audio, begin, len(chunks)))
    outputs = [None] * len(chunks)
    active = [i for i, chunk in enumerate(chunks) if chunk.any()]
    for start in range(0, len(active), batch_size):
        indices = active[start:start + batch_size]
        batch = np.stack([chunks[i] for i in indices])
        assert (batch.std(axis=1) > 0).all(), (indices, [row['segment_id'] for row in rows])
        enhanced = infer(batch, [seeds[i] for i in indices], steps=FLOW_STEPS)
        for i, value in zip(indices, enhanced, strict=True):
            outputs[i] = value
    for audio, begin, end in spans:
        stream = iter(chunks[i] if outputs[i] is None else outputs[i] for i in range(begin, end))
        result = overlap_add(audio, WINDOW, OVERLAP, lambda _: next(stream))
        assert next(stream, None) is None, (begin, end)
        yield result, seeds[begin:end]


def save_gated(out, row, audio, cache):
    cid = row['segment_id']
    span = frame_slice(row)
    length = row['end_sample'] - row['start_sample']
    assert audio.dtype == np.float32 and len(audio) == length and np.isfinite(audio).all(), (cid, audio.shape)
    cohost_sc = cohost_max_scores(cache, span)
    is_mf_overlap = cohost_sc is not None and (row.get('route') == R3 or row.get('multi_face_state') == 'overlap')
    gate_cfg = (
        MULTI_FACE_OVERLAP_GATE if is_mf_overlap
        else (MULTI_FACE_SOLO_GATE if cohost_sc is not None else BACKTRACK_GATE)
    )
    gated, info = apply_asd_soft_gate(audio, SR, cache['visible'][span], cache['scores'][span],
                                      cohost_scores=cohost_sc, **gate_cfg)
    assert info['valid_seed_frame_count'] == row['valid_seed_frame_count'], (cid, info)
    assert validate_waveform(gated, SR, length / SR) == 0., (cid, gated.shape)
    path = clean_path(out, row)
    start = monotonic()
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, gated, SR, subtype='PCM_16')
    saved = read_span(path, 0, length)
    assert sf.info(path).frames == length and sf.info(path).subtype == 'PCM_16', path
    assert (saved.any() or row.get('route') == R3) and saved.size == gated.size, (path, saved.shape)
    return dict(segment_id=cid, duration_diff_ms=0., samples=length, channels=saved.shape[1],
                write_start=start, write_end=monotonic(), **info)


def save_ungated(out, row, audio):
    cid = row['segment_id']
    ctx_lo, ctx_hi = context_bounds(row)
    expected = ctx_hi - ctx_lo
    assert audio.dtype == np.float32 and audio.shape == (expected,) and np.isfinite(audio).all(), (cid, audio.shape)
    path = ungated_path(out, row)
    start = monotonic()
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, SR, subtype='FLOAT')
    assert sf.info(path).frames == expected and sf.info(path).samplerate == SR, path
    return dict(segment_id=cid, duration_diff_ms=0., samples=row['end_sample'] - row['start_sample'],
                ctx_samples=expected, channels=1, write_start=start, write_end=monotonic())


def load_singing_vocal():
    import sys
    from src.denoise.runners import roformer_runner as rr

    msst = str(rr.MSST)
    if msst not in sys.path:
        sys.path.insert(0, msst)
    from models.bs_roformer import MelBandRoformer

    return rr.load_msst('big_beta6', MelBandRoformer)


def separate_singing_vocal(model_and_cfg, audio_stereo: np.ndarray) -> np.ndarray:
    """Extract 48 kHz dry acapella mono vocal from stereo 48 kHz live-singing audio."""
    from src.denoise.runners import roformer_runner as rr

    model, cfg = model_and_cfg
    assert audio_stereo.ndim == 2 and audio_stereo.shape[1] == 2 and np.isfinite(audio_stereo).all(), audio_stereo.shape
    expected = audio_stereo.shape[0]
    mix44 = np.stack([
        resample_audio(audio_stereo[:, 0], SR, rr.NATIVE_SR),
        resample_audio(audio_stereo[:, 1], SR, rr.NATIVE_SR),
    ], axis=0).astype(np.float32, copy=False)
    v44 = rr.separate_msst(mix44, model, cfg, bs_roformer=False)
    mono44 = v44.mean(axis=0).astype(np.float32, copy=False)
    mono48 = resample_audio(mono44, rr.NATIVE_SR, SR)
    assert abs(len(mono48) - expected) <= 4, (len(mono48), expected)
    if len(mono48) < expected:
        mono48 = np.pad(mono48, (0, expected - len(mono48)))
    else:
        mono48 = mono48[:expected]
    assert mono48.shape == (expected,) and np.isfinite(mono48).all(), mono48.shape
    return mono48.astype(np.float32, copy=False)


def denoise(kind, models, rows, out, *, batch_size=BATCH):
    cache, results = {}, []
    if kind == R0:
        waves = ((read_span(wav_path(r['video_id']), r['start_sample'], r['end_sample'], 2), []) for r in rows)
    elif kind == R4:
        waves = (
            (separate_singing_vocal(models, read_span(wav_path(r['video_id']), *context_bounds(r), 2)), [])
            for r in rows
        )
    else:
        infer, cascade = models
        waves = batch_enhance(infer, rows, batch_size=batch_size)
    for row, (audio, seeds) in zip(rows, waves, strict=True):
        vid = row['video_id']
        if kind == R0:
            if vid not in cache:
                cache[vid] = load_cache(out, vid)
            results.append(dict(save_gated(out, row, audio, cache[vid]), chunk_seeds=seeds))
            continue
        if kind == R3:
            audio = separate(cascade, audio, row, out / 'work')
        results.append(dict(save_ungated(out, row, audio), chunk_seeds=seeds))
    return results
