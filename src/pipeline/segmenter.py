"""Sample-exact segmentation on the 25 fps clock, independent of any manifest."""
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from src.denoise.contract import CANONICAL_SR as SR

ROOT = Path(__file__).resolve().parents[2]
VIDEOS = ('live', 's1_xiaoyu', 's2_lanlan', 's3_xinyi', 's4_llm')
FPS = 25
FRAME = SR // FPS
MIN_SAMPLES, MAX_SAMPLES = 8 * SR, 14 * SR
TARGET_SEC, SEARCH_SEC, PAUSE_MS = 11.5, 1.8, 160


def wav_path(video_id):
    return ROOT / 'data/audio' / f'{video_id}_48k_stereo.wav'


def video_path(video_id, *, panorama=False):
    suffix = '_left' if video_id == 's1_xiaoyu' and not panorama else ''
    return ROOT / 'data/all5_video' / f'{video_id}{suffix}.mp4'


def read_span(path, start, end, channels=None):
    with sf.SoundFile(path) as stream:
        if stream.samplerate != SR or stream.channels not in (1, 2) or (
                channels is not None and stream.channels != channels) or not 0 <= start < end <= len(stream):
            raise ValueError(f'{path}: [{start}:{end}] / {len(stream)}, {stream.samplerate} Hz, {stream.channels} ch')
        stream.seek(start)
        wave = stream.read(end - start, dtype='float32', always_2d=True)
        assert wave.shape == (end - start, stream.channels) and np.isfinite(wave).all(), (path, start, wave.shape)
        return wave


def split_timeline(audio, video_id, sr=SR):
    """Minimize local RMS while reserving a feasible length for every remaining segment."""
    if sr != SR or audio.ndim not in (1, 2) or (audio.ndim == 2 and audio.shape[1] not in (1, 2)):
        raise ValueError(f'{video_id}: expected 48 kHz mono/stereo, got {sr} Hz {audio.shape}')
    if audio.dtype.kind not in 'fi' or not np.isfinite(audio).all():
        raise ValueError(f'{video_id}: invalid waveform {audio.shape} {audio.dtype}')
    total = len(audio)
    least, most = math.ceil(total / MAX_SAMPLES), total // MIN_SAMPLES
    if most < max(1, least):
        raise ValueError(f'{video_id}: cannot partition {total} samples into 8–14 s intervals')
    count = min(most, max(least, round(total / (TARGET_SEC * SR))))
    blocks = audio[:total // FRAME * FRAME].reshape(total // FRAME, -1)
    power = np.einsum('ij,ij->i', blocks, blocks, dtype=np.float64)
    half = PAUSE_MS * FPS // 2000
    energy = np.convolve(power, np.ones(2 * half), mode='valid')
    edges = [0]
    for i in range(1, count):
        remaining = count - i
        lo = max(edges[-1] + MIN_SAMPLES, total - remaining * MAX_SAMPLES)
        hi = min(edges[-1] + MAX_SAMPLES, total - remaining * MIN_SAMPLES)
        candidates = np.arange(math.ceil(lo / FRAME), hi // FRAME + 1)
        assert candidates.size, (video_id, i, lo, hi)
        distance = np.abs(candidates * FRAME - i * total / count)
        nearby = candidates[distance <= max(SEARCH_SEC * SR, distance.min())]
        # On flat pauses, prefer the valley nearest the nominal boundary.
        order = np.lexsort((np.abs(nearby * FRAME - i * total / count), energy[nearby - half]))
        edges.append(int(nearby[order[0]]) * FRAME)
    edges.append(total)
    rows = []
    for i, (start, end) in enumerate(zip(edges, edges[1:]), 1):
        assert MIN_SAMPLES <= end - start <= MAX_SAMPLES and start % FRAME == 0, (video_id, i, start, end)
        rows.append(dict(video_id=video_id, segment_id=f'{video_id}_{i:04d}', start_sample=start,
                         end_sample=end, total_samples=total, start_sec=start / SR, end_sec=end / SR,
                         duration_sec=(end - start) / SR))
    return rows


def segment_video(video_id):
    path = wav_path(video_id)
    return split_timeline(read_span(path, 0, sf.info(path).frames, 2), video_id)
