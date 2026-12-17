"""Low-VRAM (<5 GiB/GPU) validation runner for key spotcheck + regression cases reusing all5 S3FD crops."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic

import numpy as np
import soundfile as sf

from scripts.cigai77 import bench_phase1 as phase1
from src.denoise.asd_gate import apply_asd_soft_gate, stabilize_crops
from src.denoise.contract import get_git_commit
from src.eval.audio_metrics import read_rows
from . import (
    build_spotcheck_page as page,
    run_all5 as run,
    speaker_verify as verify,
    stage0_scan as scan,
    stage2_denoise_pool as pool,
)
from .router import KEEP, R0, R1, R2, R3, ROUTES, SINGING, route_segment
from .segmenter import FPS, FRAME, ROOT, SR, VIDEOS, read_span, video_path, wav_path

EXTRA_RISK_IDS = ('s3_xinyi_0002', 'live_0027', 'live_0029')
LOW_VRAM_BATCH = 2


def _run_sub(env_key: str, step: str, out: Path, base: Path, gpu: int):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(gpu),
        PYTHONDONTWRITEBYTECODE='1',
        PYTHONHASHSEED=str(run.SEED),
        OMP_NUM_THREADS='2',
        MKL_NUM_THREADS='2',
        OPENBLAS_NUM_THREADS='1',
        HF_HUB_OFFLINE='1',
        MODELSCOPE_OFFLINE='1',
    )
    py = str(run.ENVS[env_key] / 'bin/python')
    cmd = [py, '-Bu', '-m', 'src.pipeline.run_key_cases_v2',
           '--worker', step, '--out', str(out), '--base', str(base), '--gpu', str(gpu)]
    t0 = monotonic()
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    return monotonic() - t0


def _write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def _worker_stage0_visual(out: Path, base: Path, gpu: int):
    """Step 1: Re-score key cases with Fixes A+D (exposure-stabilized 50%-overlapping Light-ASD) + Fix F router."""
    import torch
    run.validate_gpu(gpu)
    torch.backends.cudnn.enabled = True
    net = scan.load_light_asd()

    all_rows = read_rows(base / 'stage0_routed.jsonl')
    by_id = {r['segment_id']: r for r in all_rows}
    spot_ids = [r['segment_id'] for r in read_rows(base / 'spotcheck_pack/manifest.jsonl')]
    selected_ids = []
    for cid in (*run.REGRESSION_IDS, *spot_ids, *EXTRA_RISK_IDS):
        if cid in by_id and cid not in selected_ids:
            selected_ids.append(cid)

    # Copy base light_asd caches into out/light_asd and patch updated scores on selected spans.
    asd_dir = out / 'light_asd'
    asd_dir.mkdir(parents=True, exist_ok=True)
    caches = {}
    for vid in VIDEOS:
        caches[vid] = dict(scan.load_cache(base, vid))
        caches[vid]['scores'] = caches[vid]['scores'].astype(np.float64).copy()

    routed = []
    with torch.inference_mode():
        for cid in selected_ids:
            base_row = by_id[cid]
            vid = base_row['video_id']
            cache = caches[vid]
            total_frames = len(cache['visible'])
            s_f = base_row['start_sample'] // FRAME
            e_f = math.ceil(base_row['end_sample'] / FRAME)
            h_first = max(0, s_f - scan.ASD_HALO_FRAMES)
            h_last = min(total_frames, e_f + scan.ASD_HALO_FRAMES)
            crops_h = pool.target_crops(base / 'work', vid, h_first, h_last)
            raw_h = read_span(wav_path(vid), h_first * FRAME, min(h_last * FRAME, base_row['total_samples']), 2)
            scores_h = phase1.visual_scores(net, raw_h.mean(axis=1), stabilize_crops(crops_h), overlap=True)
            seg_scores = scores_h[s_f - h_first:e_f - h_first]
            cache['scores'][s_f:e_f] = seg_scores

            # Recompute visual features and Fix F route cleanly.
            clean_base = {k: v for k, v in base_row.items()
                          if k not in ('route', 'flags', 'borderline_singing', 'low_face_coverage', 'keep_for_training')}
            clean_base.update(scan.visual_features(clean_base, cache))
            routed.append(route_segment(clean_base))

    for vid, data in caches.items():
        np.savez(asd_dir / f'{vid}.npz', **data)
    _write_jsonl(out / 'stage0_routed.jsonl', routed)
    print(f'[stage0_visual] Re-scored {len(routed)} key cases: {dict(Counter(r["route"] for r in routed))}', flush=True)


def _worker_denoise(kind: str, out: Path, base: Path, gpu: int):
    """Step 2a: Low-VRAM single-worker enhancement for one route (R1/R2/R3)."""
    import torch
    run.validate_gpu(gpu)
    torch.backends.cudnn.enabled = False
    torch.manual_seed(run.SEED)
    routed = read_rows(out / 'stage0_routed.jsonl')
    rows = [r for r in routed if r['route'] == kind]
    if not rows:
        print(f'[denoise:{kind}] 0 segments, skipping.', flush=True)
        return
    with torch.inference_mode():
        infer = phase1.load_enhancer('flow' if kind == R2 else 'tfgridnet')
        cascade = pool.load_cascade() if kind == R3 else None
        waves = pool.batch_enhance(infer, rows, batch_size=LOW_VRAM_BATCH)
        for row, (audio, _seeds) in zip(rows, waves, strict=True):
            if kind == R3:
                audio = pool.separate(cascade, audio, row, base / 'work')
            pool.save_ungated(out, row, audio)
    print(f'[denoise:{kind}] Enhanced {len(rows)} segments (peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB).', flush=True)


def _worker_refine_asd(out: Path, base: Path, gpu: int):
    """Step 2b: Fixes B+C (denoised-audio overlapping Light-ASD + continuous speech backtrack gating)."""
    import torch
    run.validate_gpu(gpu)
    torch.backends.cudnn.enabled = True
    routed = read_rows(out / 'stage0_routed.jsonl')

    # Handle R0 on CPU with backtrack gating.
    r0_rows = [r for r in routed if r['route'] == R0]
    cache_r0 = {}
    r0_res = []
    for row in r0_rows:
        vid = row['video_id']
        if vid not in cache_r0:
            cache_r0[vid] = scan.load_cache(out, vid)
        raw = read_span(wav_path(vid), row['start_sample'], row['end_sample'], 2)
        r0_res.append(pool.save_gated(out, row, raw, cache_r0[vid]))

    # Handle R1/R2/R3 with denoised-audio Light-ASD + backtrack gating.
    r123 = [r for r in routed if r['route'] in (R1, R2, R3)]
    with torch.inference_mode():
        net = scan.load_light_asd()
        res = scan.refine_visual_and_gate(net, r123, out, crops_dir=base / 'work', cache_root=out)
    for r, info in zip(r123, res, strict=True):
        if not info['has_signal']:
            pool.clean_path(out, r).unlink(missing_ok=True)
    _write_jsonl(out / 'work/refine_results.jsonl', r0_res + res)
    print(f'[refine_asd] Gated {len(r0_res)+len(res)} segments (peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB).', flush=True)


def _worker_verify_and_asr(out: Path, base: Path, gpu: int):
    """Step 2c + Independent SenseVoice audit: Fix E (CAM++ with full-video anchor) + onset truncation audit."""
    import torch
    from .osd import _campplus

    run.validate_gpu(gpu)
    torch.backends.cudnn.enabled = False
    routed = read_rows(out / 'stage0_routed.jsonl')
    refine_map = {r['segment_id']: r for r in read_rows(out / 'work/refine_results.jsonl')}
    all_base_kept = [r for r in read_rows(base / 'stage0_routed.jsonl') if r['route'] in KEEP]
    key_kept = [r for r in routed if r['route'] in KEEP and refine_map.get(r['segment_id'], {}).get('has_signal', True)]
    key_kept_ids = {r['segment_id'] for r in key_kept}

    campp = _campplus(gpu)
    speaker_map = {}

    # Build full-video anchors using ALL kept segments from base (substituting v2 audio for key cases!),
    # then apply CAM++ muting strictly to our v2 key cases in `out/clean_segments`.
    by_vid_key = {}
    for r in key_kept:
        by_vid_key.setdefault(r['video_id'], []).append(r)

    for vid, vrows in by_vid_key.items():
        anchor_meta, anchor_waves = [], []
        seen_ids = set()
        for r in [x for x in all_base_kept if x['video_id'] == vid] + vrows:
            cid = r['segment_id']
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            p = pool.clean_path(out, r) if cid in key_kept_ids else pool.clean_path(base, r)
            if not p.exists():
                continue
            wav, rate = sf.read(p, dtype='float32', always_2d=True)
            assert rate == SR
            mono = wav.mean(axis=1)
            for isl in verify.detect_voiced_islands(mono, SR, thr_db=verify.ANCHOR_THR_DB):
                anchor_meta.append(dict(isl, segment_id=cid, ced_speech=r['ced_speech']))
                anchor_waves.append(verify._island_wave_16k(mono, SR, isl))

        anchor_embs = verify._embed_waves(campp, anchor_waves)
        anchor, ref_med_db = verify.build_speaker_anchor(anchor_embs, anchor_meta)
        scan_thr_db = max(verify.ISLAND_MIN_THR_DB, ref_med_db - 32.0)

        seg_islands, all_waves, wave_slices, audio_map = {}, [], {}, {}
        for r in vrows:
            cid = r['segment_id']
            p = pool.clean_path(out, r)
            wav, rate = sf.read(p, dtype='float32', always_2d=True)
            mono = wav.mean(axis=1)
            audio_map[cid] = (p, wav, mono)
            isls = verify.detect_voiced_islands(mono, SR, thr_db=scan_thr_db)
            seg_islands[cid] = isls
            s0 = len(all_waves)
            for isl in isls:
                all_waves.append(verify._island_wave_16k(mono, SR, isl))
            wave_slices[cid] = (s0, len(all_waves))

        all_embs = verify._embed_waves(campp, all_waves)
        all_sims = (all_embs @ anchor).tolist() if len(all_embs) else []

        for r in vrows:
            cid = r['segment_id']
            p, wav, mono = audio_map[cid]
            isls = seg_islands[cid]
            s0, s1 = wave_slices[cid]
            sims = all_sims[s0:s1]
            rejected, isl_recs = [], []
            for isl, sim in zip(isls, sims, strict=True):
                rej, reason = verify.should_reject_island(isl['dur_sec'], sim, isl['peak_db'], isl['med_db'], ref_med_db)
                rejected.append(rej)
                isl_recs.append(dict(
                    start_sec=round(isl['start_sec'], 3), end_sec=round(isl['end_sec'], 3),
                    dur_sec=round(isl['dur_sec'], 3), peak_db=round(isl['peak_db'], 2),
                    med_db=round(isl['med_db'], 2), sim=round(float(sim), 4),
                    rejected=bool(rej), reason=reason,
                ))
            muted_frames = sum(isl['end_frame'] - isl['start_frame'] for isl, rej in zip(isls, rejected, strict=True) if rej)
            total_frames = max(1, math.ceil(len(mono) / FRAME))
            updated = wav if wav.shape[1] == 2 else mono
            if any(rejected):
                updated = verify.mute_rejected_islands(updated, SR, isls, rejected)
            has_signal = bool(updated.any())
            if not has_signal:
                p.unlink(missing_ok=True)
            elif any(rejected):
                length = r['end_sample'] - r['start_sample']
                sf.write(p, updated, SR, subtype='PCM_16')
                saved = read_span(p, 0, length, wav.shape[1])
                has_signal = bool(saved.any())
                if not has_signal:
                    p.unlink(missing_ok=True)
            kept_sims = [float(sim) for sim, rej in zip(sims, rejected, strict=True) if not rej]
            speaker_map[cid] = dict(
                anchor_ref_db=round(ref_med_db, 2), scan_thr_db=round(scan_thr_db, 2),
                total_islands=len(isls), muted_islands=int(sum(rejected)),
                muted_ratio=round(muted_frames / total_frames, 6),
                pre_min_sim=round(min(sims), 4) if sims else None,
                post_min_sim=round(min(kept_sims), 4) if kept_sims else None,
                post_mean_sim=round(float(np.mean(kept_sims)), 4) if kept_sims else None,
                all_muted=not has_signal, islands=isl_recs,
            )

    # Finalize routing.
    final_routed = []
    for r in routed:
        cid = r['segment_id']
        u = dict(r, stage0_route=r['route'], flags=list(r.get('flags') or []))
        if cid in refine_map:
            u['asd_refine_fallback'] = refine_map[cid].get('asd_refine_fallback', False)
            u['asd_backtrack_added_frames'] = refine_map[cid].get('asd_gate_backtrack_added_frames', 0)
        if cid in refine_map and not refine_map[cid].get('has_signal', True):
            u['route'] = SINGING
            u['keep_for_training'] = False
            u['flags'].append('refined_asd_empty')
        elif cid in speaker_map:
            sp = speaker_map[cid]
            u['campp_muted_islands'] = sp['muted_islands']
            u['campp_muted_ratio'] = sp['muted_ratio']
            u['campp_post_min_sim'] = sp['post_min_sim']
            if sp['all_muted']:
                u['route'] = SINGING
                u['keep_for_training'] = False
                u['flags'].append('speaker_mismatch_dropped')
            elif sp['muted_islands'] > 0:
                u['flags'].append('campp_partial_mute')
        final_routed.append(u)
    _write_jsonl(out / 'final_routed.jsonl', final_routed)

    # Independent SenseVoice onset-window truncation audit on all final kept key cases.
    final_kept = [r for r in final_routed if r['route'] in KEEP]
    sv_model = scan.load_sense()
    asr_map = verify.audit_asr_truncation(sv_model, final_kept, out)
    phase1.save(out / 'work/verify_and_asr.json', dict(speaker=speaker_map, asr=asr_map))
    print(f'[verify+asr] Checked {len(final_kept)} kept cases (peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB).', flush=True)


def _worker_audit_ced(out: Path, base: Path, gpu: int):
    """Step 3: CED + Audiobox Aesthetics + frame audit + alert fusion."""
    import torch
    run.validate_gpu(gpu)
    torch.backends.cudnn.enabled = False
    final_routed = read_rows(out / 'final_routed.jsonl')
    final_kept = [r for r in final_routed if r['route'] in KEEP]
    extra = phase1.read(out / 'work/verify_and_asr.json')
    speaker_map, asr_map = extra['speaker'], extra['asr']

    with torch.inference_mode():
        listeners = scan.load_listeners()
        aud_res = scan.audit_listeners(listeners, final_kept, out)
    calibration, audit = scan.audit_frames(final_kept, out, aud_res)
    for entry in audit:
        cid = entry['segment_id']
        entry['asr'] = asr_map[cid]
        entry['speaker'] = speaker_map.get(cid, {})
        entry['alerts'] = verify.evaluate_audit_alerts(entry)
    _write_jsonl(out / 'quality_audit.jsonl', audit)
    phase1.save(out / 'work/calibration.json', calibration)
    print(f'[audit_ced] Audited {len(audit)} kept cases (peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB).', flush=True)


def _build_pack_and_report(out: Path, base: Path, times: dict):
    """Step 4: Build synced video+audio spotcheck_pack (FLAC + MP4 + HTML) and summary report."""
    final_routed = read_rows(out / 'final_routed.jsonl')
    final_kept = [r for r in final_routed if r['route'] in KEEP]
    audit = read_rows(out / 'quality_audit.jsonl')
    calibration = phase1.read(out / 'work/calibration.json')
    base_report = phase1.read(base / 'pipeline_report.json')

    pack = out / 'spotcheck_pack'
    pack.mkdir(parents=True, exist_ok=True)
    samples = []
    for row in final_routed:
        cid, vid = row['segment_id'], row['video_id']
        dest = pack / cid
        dest.mkdir(parents=True, exist_ok=True)
        start, end = row['start_sample'], row['end_sample']
        length = end - start
        raw = read_span(wav_path(vid), start, end, 2)
        if row['route'] in KEEP:
            cln_wav = read_span(pool.clean_path(out, row), 0, length)
            clean = np.repeat(cln_wav, 2, axis=1) if cln_wav.shape[1] == 1 else cln_wav
        else:
            clean = np.zeros((length, 2), dtype=np.float32)

        for key, wave in [('raw', raw), ('routed_clean', clean)]:
            sf.write(dest / f'{key}.flac', wave, SR, subtype='PCM_16')

        frames = math.ceil(length / FRAME)
        video = dest / 'video.mp4'
        base_video = base / 'spotcheck_pack' / cid / 'video.mp4'
        if base_video.exists():
            shutil.copy2(base_video, video)
        else:
            subprocess.run([
                'ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-y', '-threads', '2',
                '-ss', str(start / SR), '-i', str(video_path(vid)), '-map', '0:v:0', '-an',
                '-frames:v', str(frames), '-c:v', 'libx264', '-threads', '2', '-preset', 'veryfast',
                '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(video),
            ], check=True)
        samples.append(dict(
            row, raw=f'{cid}/raw.flac', routed_clean=f'{cid}/routed_clean.flac',
            video=f'{cid}/video.mp4', video_frames=frames, audio_samples=length, duration_diff_ms=0.0,
        ))
    _write_jsonl(pack / 'manifest.jsonl', samples)

    alerts = run.summarize_alerts(audit)
    quality = run.summarize_audit(audit)
    # Use full-run baseline steady/cold numbers for header context while noting key-case validation mode.
    report = dict(
        mode='key_cases_low_vram_v2',
        git_commit=get_git_commit(ROOT),
        base_run=str(base),
        duration_sec=sum(r['duration_sec'] for r in final_routed),
        segments=len(final_routed),
        kept=len(final_kept),
        training=sum(r['keep_for_training'] for r in final_kept),
        routes=dict(Counter(r['route'] for r in final_routed)),
        quality=quality,
        alerts=alerts,
        calibration=calibration,
        seconds=dict(
            steady_compute=base_report['seconds']['steady_compute'],
            through_stitch=base_report['seconds']['through_stitch'],
            key_cases_wall=sum(times.values()),
            **times,
        ),
        completed_utc=datetime.now(timezone.utc).isoformat(),
    )
    phase1.save(out / 'pipeline_report.json', report)
    page.build_spotcheck_page(out)
    print(f'[done] Built {out / "spotcheck_pack/index.html"} ({len(samples)} clips). Alerts: {alerts["alerted_segments"]}/{alerts["total_checked"]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', default='all5_v2_keycases')
    parser.add_argument('--base-name', default='all5')
    parser.add_argument('--gpu', type=int, default=0, choices=(0, 1, 2, 3))
    parser.add_argument('--worker', default=None)
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--base', type=Path, default=None)
    args = parser.parse_args()

    out = args.out or (phase1.OUT / args.run_name)
    base = args.base or (phase1.OUT / args.base_name)

    if args.worker == 'stage0_visual':
        _worker_stage0_visual(out, base, args.gpu)
    elif args.worker in (R1, R2, R3):
        _worker_denoise(args.worker, out, base, args.gpu)
    elif args.worker == 'refine_asd':
        _worker_refine_asd(out, base, args.gpu)
    elif args.worker == 'verify_and_asr':
        _worker_verify_and_asr(out, base, args.gpu)
    elif args.worker == 'audit_ced':
        _worker_audit_ced(out, base, args.gpu)
    else:
        if out.exists():
            shutil.rmtree(out)
        (out / 'work').mkdir(parents=True)
        times = {}
        times['stage0_visual'] = _run_sub('visual', 'stage0_visual', out, base, args.gpu)
        for route in (R1, R2, R3):
            times[route] = _run_sub(route, route, out, base, args.gpu)
        times['refine_asd'] = _run_sub('refine_asd', 'refine_asd', out, base, args.gpu)
        times['verify_and_asr'] = _run_sub('sense', 'verify_and_asr', out, base, args.gpu)
        times['audit_ced'] = _run_sub('ced', 'audit_ced', out, base, args.gpu)
        t0 = monotonic()
        _build_pack_and_report(out, base, times)
        times['pack'] = monotonic() - t0


if __name__ == '__main__':
    main()
