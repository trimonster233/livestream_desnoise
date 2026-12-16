"""Create a bit-preserving Raw reference, profile all spans, then publish the manifest once."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
import time
import traceback

import numpy as np
import soundfile as sf

from src.denoise.contract import get_git_commit, save_denoised_outputs, write_run_meta
from .audio_metrics import (BUCKETS, CANONICAL_SR, MAX_SEC, MIN_SEC, OUTPUTS, ROOT, SEED,
                            identifier, read_rows, validate_segments, wav_path, write_rows)
from .eval_omni import DEFAULT_URL, validate_omni
from .run_all_eval import digest, run_stages


TARGET_SEC = 11.5
SEARCH_SEC = 1.8
STEP_MS = 10
PAUSE_MS = 160
MUSIC_HIGH = 0.35
MUSIC_LOW = 0.15
SINGING_HIGH = 0.35
LAUGHTER_HIGH = 0.25
PARA_EVENTS = {'Laughter', 'Cry', 'Cough', 'Sneeze'}


def split_timeline(audio, audio_id):
    frames = len(audio)
    assert audio.ndim == 2 and audio.shape[1] == 2 and audio.dtype == np.float32, audio.shape
    assert frames >= MIN_SEC * CANONICAL_SR and np.isfinite(audio).all(), (audio_id, frames)
    step = CANONICAL_SR * STEP_MS // 1000
    block = audio[:frames // step * step].reshape(-1, step, 2)
    energy = np.mean(np.square(block), axis=(1, 2), dtype=np.float64)
    half = PAUSE_MS // (2 * STEP_MS)
    cumulative = np.r_[0., energy.cumsum()]
    count = max(1, round(frames / (TARGET_SEC * CANONICAL_SR)))
    search = round(SEARCH_SEC * CANONICAL_SR)
    edges = [0]
    for index in range(1, count):
        center = round(index * frames / count)
        remaining = count - index
        low = max(center - search, edges[-1] + MIN_SEC * CANONICAL_SR,
                  frames - remaining * MAX_SEC * CANONICAL_SR)
        high = min(center + search, edges[-1] + MAX_SEC * CANONICAL_SR,
                   frames - remaining * MIN_SEC * CANONICAL_SR)
        candidates = np.arange((low + step - 1) // step, high // step + 1)
        assert len(candidates) and candidates[0] >= half and candidates[-1] + half <= len(energy), index
        scores = cumulative[candidates + half] - cumulative[candidates - half]
        edges.append(int(candidates[np.argmin(scores)]) * step)
    edges.append(frames)
    segments = [dict(segment_id=f'{audio_id}_{index:04d}', audio_id=audio_id,
                     start_sec=start / CANONICAL_SR, end_sec=end / CANONICAL_SR,
                     duration_sec=(end - start) / CANONICAL_SR)
                for index, (start, end) in enumerate(zip(edges, edges[1:]), 1)]
    return validate_segments(segments, audio_id, frames)


def has_paralinguistics(nv, activity):
    return bool(nv['nvasr_tags'] or PARA_EVENTS.intersection(nv['sv_events']) or
                activity['ced_laughter_mean'] >= LAUGHTER_HIGH)


def bucket_for(nv, asr, activity, omni):
    kind = omni['activity_type']
    music = activity['ced_music_mean']
    if kind in ('singing', 'speech_and_singing') or activity['ced_singing_mean'] >= SINGING_HIGH:
        return BUCKETS[4]
    para = has_paralinguistics(nv, activity)
    if kind in ('bgm_only', 'silence') or (music >= MUSIC_HIGH and asr['qwen_char_count'] <= 2
                                         and activity['ced_speech_mean'] < MUSIC_LOW and not para):
        return BUCKETS[2]
    if music < MUSIC_LOW and 'BGM' not in nv['sv_events'] and not omni['has_bgm']:
        return BUCKETS[3]
    return BUCKETS[1] if para else BUCKETS[0]


def enrich(segments, directory):
    data = [read_rows(directory / f'{name}.jsonl', segments) for name in ('nvasr', 'asr', 'activity', 'omni')]
    rows = []
    for segment, nv, asr, activity, omni in zip(segments, *data, strict=True):
        validate_omni(omni, segment['segment_id'])
        ced = {'raw_ced_' + key: activity[f'ced_{key}_mean']
               for key in ('music', 'instrument', 'singing', 'speech', 'laughter')}
        rows.append(dict(segment, bucket=bucket_for(nv, asr, activity, omni), raw_rms_dbfs=activity['rms_dbfs'],
                         raw_sensevoice_events=nv['sv_events'], raw_nvasr_tags=nv['nvasr_tags'],
                         raw_asr_text=asr['qwen_asr_text'], raw_omni_activity_type=omni['activity_type'],
                         raw_omni_has_bgm=omni['has_bgm'], **ced))
    return rows


def prepare_raw(path, audio_id, work):
    begin = time.monotonic()
    info = sf.info(path)
    assert (info.format, info.subtype, info.channels, info.samplerate) == ('WAV', 'PCM_16', 2, CANONICAL_SR), (path, info)
    audio, rate = sf.read(path, dtype='float32')
    segments = split_timeline(audio, audio_id)
    folder = wav_path(audio_id, 'raw').parent
    checksum = digest(path)
    if folder.exists():
        meta = json.loads((folder / 'run_meta.json').read_text())
        assert meta['status'] == 'ok' and meta['input_sha256'] == checksum, (folder, path)
        assert meta['wav_sha256'] == digest(folder / 'full.wav'), folder
        assert meta['mono_sha256'] == digest(folder / 'full_16k_mono.wav'), folder
        return segments
    stage = work / 'raw'
    saved = save_denoised_outputs(audio, rate, stage, info.duration)
    check, rate = sf.read(stage / 'full.wav', dtype='float32')
    assert rate == CANONICAL_SR and np.array_equal(check, audio), path
    elapsed = time.monotonic() - begin
    saved.update(full_wav=str(folder / 'full.wav'), full_16k_mono_wav=str(folder / 'full_16k_mono.wav'),
                 audio_id=audio_id, model_id='raw', model_source=str(path), status='ok', fallback_used=None,
                 input_sha256=checksum, wav_sha256=digest(stage / 'full.wav'),
                 mono_sha256=digest(stage / 'full_16k_mono.wav'), native_sr=rate, input_duration_sec=info.duration,
                 elapsed_sec=elapsed, rtf=elapsed/info.duration, peak_vram_gb=0, device='cpu', seed=SEED,
                 git_commit=get_git_commit(ROOT), command=shlex.join(sys.orig_argv), profile_dir=str(work),
                 segmentation=dict(target_sec=TARGET_SEC, search_sec=SEARCH_SEC, step_ms=STEP_MS, pause_ms=PAUSE_MS))
    write_run_meta(stage, saved)
    folder.parent.mkdir(exist_ok=True, parents=True)
    stage.rename(folder)
    return segments


def main():
    options = argparse.ArgumentParser()
    options.add_argument('--audio-id', type=identifier, default='live')
    options.add_argument('--input-audio', type=Path)
    options.add_argument('--omni-url', default=DEFAULT_URL)
    args = options.parse_args()
    path = args.input_audio or ROOT / 'data/audio' / f'{args.audio_id}_48k_stereo.wav'
    manifest = OUTPUTS / 'manifest' / args.audio_id / 'segments.jsonl'
    if manifest.exists():
        raise FileExistsError(f'Refusing to overwrite frozen manifest: {manifest}')
    parent = ROOT / 'runs/lane3'
    parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f'{args.audio_id}-profile-', dir=parent))
    try:
        segments = prepare_raw(path.resolve(), args.audio_id, work)
        write_rows(work / 'timeline.jsonl', segments, segments)
        run_stages(args.audio_id, 'raw', args.omni_url, segments, work)
        rows = enrich(segments, work)
        write_rows(work / 'segments.jsonl', segments, rows)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        os.link(work / 'segments.jsonl', manifest)
        print(manifest, digest(manifest), Counter(row['bucket'] for row in rows))
    except BaseException:
        meta_path = work / 'run_meta.json'
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        write_run_meta(work, dict(meta, status='failed', traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
