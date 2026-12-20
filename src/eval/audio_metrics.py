"""Shared sample clock, validation, signal metrics and character errors."""

import argparse
import json
import os
from pathlib import Path
import re
import unicodedata

import numpy as np
import soundfile as sf

from src.denoise.contract import CANONICAL_SR, EVAL_16K_SR


ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / 'outputs'
_DEFAULT_MODELS = Path('/mnt/storage/ysl/models')
MODELS = (
    Path(os.environ['DENOISE_MODELS_DIR'])
    if os.environ.get('DENOISE_MODELS_DIR')
    else (_DEFAULT_MODELS if _DEFAULT_MODELS.is_dir() else ROOT / 'models')
)
EXTRA = (
    Path(os.environ['DENOISE_EVAL_EXTRA_DIR'])
    if os.environ.get('DENOISE_EVAL_EXTRA_DIR')
    else (
        ROOT / '.venv-eval-extra'
        if (ROOT / '.venv-eval-extra' / 'models').is_dir()
        else (ROOT if (ROOT / 'models').is_dir() else ROOT / '.venv-eval-extra')
    )
)
BUCKETS = ('B1_speech_bgm', 'B2_paralinguistic_bgm', 'B3_pure_bgm',
           'B4_clean_speech', 'B5_singing_bgm')
MIN_SEC, MAX_SEC = 5, 18
SEED = 0
LAG_LIMIT_MS = 200
ACTIVE_DBFS = -45
TRUNCATION_DROP_DB = 20
FRAME_MS = 20


def identifier(value):
    if not re.fullmatch(r'[\w][\w.-]*', value):
        raise ValueError(f'Invalid audio/model ID: {value!r}')
    return value


def parser():
    result = argparse.ArgumentParser()
    result.add_argument('--audio-id', type=identifier, default='live')
    result.add_argument('--model-id', type=identifier, default='raw')
    result.add_argument('--profile-dir', type=Path, help=argparse.SUPPRESS)
    return result


def eval_dir(audio_id, model_id):
    return OUTPUTS / 'eval' / identifier(audio_id) / identifier(model_id)


def wav_path(audio_id, model_id, sr=EVAL_16K_SR):
    assert sr in (CANONICAL_SR, EVAL_16K_SR), sr
    name = 'full.wav' if sr == CANONICAL_SR else 'full_16k_mono.wav'
    return OUTPUTS / 'denoised' / identifier(audio_id) / identifier(model_id) / name


def encode(record):
    return json.dumps(record, ensure_ascii=False, allow_nan=False)


def validate_rows(segments, rows, source):
    expected = [item['segment_id'] for item in segments]
    actual = [item['segment_id'] for item in rows]
    assert len(rows) == len(segments) > 0, (source, len(rows), len(segments))
    assert len(set(actual)) == len(actual) and actual == expected, (source, actual, expected)
    for row in rows:
        try:
            encode(row)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{source}: invalid value in {row['segment_id']}: {error}") from error
    return rows


def read_rows(path, segments=None):
    rows = []
    with path.open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                encode(row)
                assert isinstance(row, dict), (path, number)
            except ValueError as error:
                raise ValueError(f'{path}:{number}: {error}') from error
            rows.append(row)
    return rows if segments is None else validate_rows(segments, rows, path)


def write_rows(path, segments, rows):
    validate_rows(segments, rows, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(''.join(encode(row) + '\n' for row in rows), encoding='utf-8')
    temp.replace(path)
    print(f'{path}: {len(rows)}/{len(segments)} IDs verified', flush=True)


def validate_segments(segments, audio_id, frames):
    validate_rows(segments, segments, audio_id)
    previous = 0
    for segment in segments:
        start, end = bounds(segment, CANONICAL_SR)
        assert segment['audio_id'] == audio_id and start == previous, (segment, previous)
        assert MIN_SEC * CANONICAL_SR <= end - start <= MAX_SEC * CANONICAL_SR, segment
        assert round(segment['duration_sec'] * CANONICAL_SR) == end - start, segment
        previous = end
    assert previous == frames, (audio_id, previous, frames)
    return segments


def load_segments(audio_id):
    path = OUTPUTS / 'manifest' / identifier(audio_id) / 'segments.jsonl'
    rows = read_rows(path)
    assert all(row['bucket'] in BUCKETS for row in rows), path
    return validate_segments(rows, audio_id, sf.info(wav_path(audio_id, 'raw', CANONICAL_SR)).frames)


def evaluation_inputs(args):
    if args.profile_dir is None:
        return load_segments(args.audio_id), eval_dir(args.audio_id, args.model_id)
    assert args.model_id == 'raw' and args.profile_dir.resolve().is_relative_to(ROOT / 'runs/lane3'), args
    rows = read_rows(args.profile_dir / 'timeline.jsonl')
    frames = sf.info(wav_path(args.audio_id, 'raw', CANONICAL_SR)).frames
    return validate_segments(rows, args.audio_id, frames), args.profile_dir


def bounds(segment, sr):
    return round(segment['start_sec'] * sr), round(segment['end_sec'] * sr)


def read_audio(audio_id, model_id, segments, sr=EVAL_16K_SR):
    path = wav_path(audio_id, model_id, sr)
    info = sf.info(path)
    assert info.samplerate == sr and info.subtype == 'PCM_16', (path, info)
    assert info.channels in ((1,) if sr == EVAL_16K_SR else (1, 2)), (path, info)
    expected = bounds(segments[-1], sr)[1]
    assert expected <= info.frames <= expected + (sr == EVAL_16K_SR), (path, expected, info.frames)
    audio, rate = sf.read(path, dtype='float32')
    assert rate == sr and np.isfinite(audio).all() and np.any(audio), (path, audio.shape)
    return audio


def clip(audio, segment, sr=EVAL_16K_SR):
    start, end = bounds(segment, sr)
    assert 0 <= start < end <= len(audio), (segment, audio.shape, sr)
    return audio[start:end]


def mono(audio):
    assert audio.ndim == 1 and audio.size and audio.dtype.kind == 'f', (audio.shape, audio.dtype)
    assert np.isfinite(audio).all(), audio.shape
    return audio.astype(np.float64, copy=False)


def rms_dbfs(audio):
    return float(10 * np.log10(max(np.mean(mono(audio) ** 2), 1e-24)))


def envelope(audio, sr, frame_ms):
    assert sr > 0 and sr % 1000 == 0, sr
    size = sr // 1000 * frame_ms
    assert len(audio) >= size, (audio.shape, sr, frame_ms)
    frames = mono(audio)[:len(audio) // size * size].reshape(-1, size)
    return np.sqrt(np.mean(frames ** 2, axis=1))


def sync_metrics(raw, candidate, sr=EVAL_16K_SR):
    """Positive lag means the candidate trails raw. Flat envelopes have no timing evidence."""
    from scipy.signal import correlate

    assert raw.shape == candidate.shape, (raw.shape, candidate.shape)
    reference, output = (envelope(audio, sr, 1) for audio in (raw, candidate))
    reference -= reference.mean()
    output -= output.mean()
    norm = np.linalg.norm(reference) * np.linalg.norm(output)
    lag, peak = 0, 0.0
    if norm > 1e-12:
        center = len(reference) - 1
        limit = min(LAG_LIMIT_MS, center)
        correlation = correlate(output, reference, method='fft')[center-limit:center+limit+1] / norm
        lag = int(np.argmax(correlation)) - limit
        peak = float(np.clip(correlation[lag + limit], -1, 1))
    before, after = (envelope(audio, sr, FRAME_MS) for audio in (raw, candidate))
    active = before >= 10 ** (ACTIVE_DBFS / 20)
    truncated = active & (after <= before * 10 ** (-TRUNCATION_DROP_DB / 20))
    rate = float(truncated.sum() / max(1, active.sum()))
    return dict(sync_lag_ms=lag, sync_corr_peak=peak, active_frame_truncation_rate=rate)


def normalize_text(text):
    return ''.join(char for char in unicodedata.normalize('NFKC', text).casefold() if char.isalnum())


def char_errors(reference, hypothesis):
    """Levenshtein with diagonal-first ties. Empty reference uses denominator 1."""
    reference, hypothesis = map(normalize_text, (reference, hypothesis))
    previous = [(index, 0, index) for index in range(len(hypothesis) + 1)]
    for index, char in enumerate(reference, 1):
        current = [(index, index, 0)]
        for column, other in enumerate(hypothesis, 1):
            cost, deleted, inserted = previous[column - 1]
            diagonal = (cost + (char != other), deleted, inserted)
            cost, deleted, inserted = previous[column]
            deletion = (cost + 1, deleted + 1, inserted)
            cost, deleted, inserted = current[-1]
            insertion = (cost + 1, deleted, inserted + 1)
            current.append(min(diagonal, deletion, insertion, key=lambda item: item[0]))
        previous = current
    return tuple(value / max(1, len(reference)) for value in previous[-1])
