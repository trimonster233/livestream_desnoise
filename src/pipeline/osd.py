"""Audio-only, segment-local OSD. CAM++ measures speaker changes, not frame labels."""

from functools import lru_cache
from itertools import combinations
import math
import os
from pathlib import Path
import sys
import tomllib

import numpy as np
import soundfile as sf

from src.denoise.contract import resample_audio

WEIGHTS = Path(__file__).resolve().parents[2] / 'weights/r3_osd'
RATE = 16_000
DIAR_WINDOW = 16 * RATE
RECEPTIVE_FIELD = 400
FRAME_HOP = 320
MEDIAN_FRAMES = 11
LOCAL_SPEAKERS = 4
POWERSET = tuple(group for size in range(3) for group in combinations(range(LOCAL_SPEAKERS), size))
MEMBERSHIP = np.array([[speaker in group for speaker in range(LOCAL_SPEAKERS)] for group in POWERSET])
CAMP_BATCH = 64
CAMP_SAME_SPEAKER = 0.31
DEFAULT_THRESHOLDS = {'diarizen': 0.10, 'campplus': 0.25}


def _device(gpu):
    if type(gpu) is not int or gpu not in (0, 1, 2, 3):
        raise ValueError(f'Only physical GPU 0..3 is permitted, got {gpu!r}')
    mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    if mask is not None and (str(gpu) not in mask.split(',') or not set(mask.split(',')) <= set('0123')):
        raise ValueError(f'GPU {gpu} conflicts with CUDA_VISIBLE_DEVICES={mask!r}')
    if 'torch' in sys.modules and sys.modules['torch'].cuda.is_initialized() and mask != str(gpu):
        raise RuntimeError(f'Use a dedicated process for GPU {gpu}; initialized mask={mask}')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError(f'GPU {gpu}: expected one visible device, got {torch.cuda.device_count()}')
    return torch


def _clips(wav_path, segments):
    rows = list(segments)
    seen = set()
    clips = []
    with sf.SoundFile(wav_path) as stream:
        if stream.samplerate not in (RATE, 48_000) or stream.channels not in (1, 2):
            raise ValueError(f'{wav_path}: unexpected format {stream.samplerate} Hz, {stream.channels} channels')
        for row in rows:
            cid = row['segment_id']
            start, end = (round(row[key] * stream.samplerate) for key in ('start_sec', 'end_sec'))
            if not isinstance(cid, str) or not cid or cid in seen or not 0 <= start < end <= len(stream):
                raise ValueError(f'{wav_path}: invalid or duplicate {cid!r} [{start}:{end}] / {len(stream)}')
            seen.add(cid)
            stream.seek(start)
            data = stream.read(end - start, dtype='float32', always_2d=True)
            if data.shape != (end - start, stream.channels) or not np.isfinite(data).all():
                raise ValueError(f'{wav_path}: corrupt segment {cid}: {data.shape}')
            wave = resample_audio(data.mean(axis=1), stream.samplerate, RATE)
            assert wave.dtype == np.float32 and wave.ndim == 1 and np.isfinite(wave).all(), (cid, wave.shape)
            clips.append((cid, wave))
    return clips


def _record(cid, backend, ratio, score, count):
    assert 0 <= ratio <= 1 and 0 <= score <= 1 and count >= 0, (cid, backend, ratio, score, count)
    return dict(segment_id=cid, osd_backend=backend, overlap_ratio=float(ratio), multi_spk_score=float(score),
                est_speakers=int(count), is_multi_speaker=bool(score >= DEFAULT_THRESHOLDS[backend]))


@lru_cache(maxsize=1)
def _diarizen(gpu):
    torch = _device(gpu)
    from diarizen.models.module.conformer import ConformerEncoder
    from diarizen.models.module.wav2vec2.model import wav2vec2_model
    from diarizen.models.module.wavlm_config import get_config

    root = WEIGHTS / 'diarizen_s80'
    config = tomllib.loads((root / 'config.toml').read_text())['model']['args']
    assert config['chunk_size'] * RATE == DIAR_WINDOW and config['wavlm_src'] == 'wavlm_base_s80_md', config
    attention = config['attention_in']
    conformer = {key: config[key] for key in ('attention_in', 'ffn_hidden', 'num_head', 'num_layer',
                                             'dropout', 'use_posi', 'output_activate_function')}
    network = torch.nn.ModuleDict(dict(
        wavlm_model=wav2vec2_model(**get_config(config['wavlm_src'])),
        weight_sum=torch.nn.Linear(config['wavlm_layer_num'], 1, bias=False),
        proj=torch.nn.Linear(config['wavlm_feat_dim'], attention), lnorm=torch.nn.LayerNorm(attention),
        conformer=ConformerEncoder(**conformer), classifier=torch.nn.Linear(attention, len(POWERSET))))
    network.load_state_dict(torch.load(root / 'pytorch_model.bin', map_location='cpu', weights_only=True), strict=True)
    return network.eval().cuda()


def _powerset_scores(probabilities):
    from scipy.ndimage import median_filter

    assert probabilities.ndim == 2 and probabilities.shape[1] == len(POWERSET) and len(probabilities), probabilities.shape
    assert np.isfinite(probabilities).all() and (probabilities >= 0).all(), probabilities.shape
    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-5), probabilities.shape
    active = median_filter(MEMBERSHIP[probabilities.argmax(axis=1)], size=(MEDIAN_FRAMES, 1), mode='reflect')
    overlap = float((active.sum(axis=1) >= 2).mean())
    count = int((active.sum(axis=0) >= min(MEDIAN_FRAMES, len(active))).sum())
    posterior = probabilities.astype(np.float64).mean(axis=0)
    single = posterior[1:1 + LOCAL_SPEAKERS]
    secondary = single.sum() - single.max() + posterior[1 + LOCAL_SPEAKERS:].sum()
    return overlap, float(np.clip(secondary, 0, 1)), count


def detect_overlap_diarizen(wav_path, segments, *, gpu, batch_size=8) -> list[dict]:
    """Score powerset overlap plus posterior evidence for non-dominant speakers."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError(f'Unexpected batch size: {batch_size}')
    torch = _device(gpu)
    clips = _clips(wav_path, segments)
    network = _diarizen(gpu)
    windows = [(cid, wave[start:start + DIAR_WINDOW]) for cid, wave in clips
               for start in range(0, len(wave), DIAR_WINDOW)]
    scores = {cid: [] for cid, _ in clips}
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            group = windows[start:start + batch_size]
            batch = np.stack([np.pad(wave, (0, DIAR_WINDOW - len(wave))) for _, wave in group])
            layers, _ = network['wavlm_model'].extract_features(torch.from_numpy(batch).cuda())
            features = network['weight_sum'](torch.stack(layers, dim=-1)).squeeze(-1)
            hidden = network['lnorm'](network['proj'](features))
            logits = network['classifier'](network['conformer'](hidden))
            expected = (DIAR_WINDOW - RECEPTIVE_FIELD) // FRAME_HOP + 1
            assert logits.shape == (len(group), expected, len(POWERSET)), (wav_path, start, logits.shape)
            probabilities = logits.softmax(dim=-1).cpu().numpy()
            for (cid, wave), posterior in zip(group, probabilities, strict=True):
                valid = max(1, (len(wave) - RECEPTIVE_FIELD) // FRAME_HOP + 1)
                scores[cid].append((len(wave), *_powerset_scores(posterior[:valid])))
    results = []
    for cid, wave in clips:
        length, ratio, score, count = zip(*scores[cid])
        assert sum(length) == len(wave), cid
        results.append(_record(cid, 'diarizen', np.average(ratio, weights=length),
                               np.average(score, weights=length), max(count)))
    return results


@lru_cache(maxsize=1)
def _campplus(gpu):
    torch = _device(gpu)
    from funasr.models.campplus.model import CAMPPlus
    import yaml

    root = WEIGHTS / 'campplus'
    config = yaml.safe_load((root / 'config.yaml').read_text())
    assert config['model'] == 'CAMPPlus' and config['frontend_conf']['fs'] == RATE, root
    network = CAMPPlus(**config['model_conf'])
    state = torch.load(root / 'campplus_cn_common.bin', map_location='cpu', weights_only=True)
    network.load_state_dict(state, strict=True)
    return network.eval().cuda()


def _speaker_changes(cid, embeddings):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    assert embeddings.ndim == 2 and len(embeddings) and np.isfinite(embeddings).all(), (cid, embeddings.shape)
    norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
    assert (norm > 0).all(), (cid, norm.shape)
    if len(embeddings) == 1:
        return _record(cid, 'campplus', 0.0, 0.0, 1)
    unit = embeddings.astype(np.float64) / norm
    cosine = np.clip(np.sum(unit[:-1] * unit[1:], axis=1), -1, 1)
    distances = np.clip(pdist(unit, metric='cosine'), 0, 2)
    labels = fcluster(linkage(distances, method='average'), 1 - CAMP_SAME_SPEAKER, criterion='distance')
    counts = np.bincount(labels)[1:]
    minority = 1 - counts.max() / len(embeddings)
    transitions = float((labels[:-1] != labels[1:]).mean())
    score = (minority + transitions + min(1.0, math.sqrt(float(cosine.var())))) / 3
    return _record(cid, 'campplus', transitions, score, len(counts))


def detect_overlap_campplus(wav_path, segments, *, gpu, win_sec=1.5, hop_sec=0.5) -> list[dict]:
    """Return a transition-rate proxy for overlap from adjacent speaker windows."""
    window, hop = round(win_sec * RATE), round(hop_sec * RATE)
    if not 0 < hop <= window or window < RATE // 2:
        raise ValueError(f'Invalid CAM++ window/hop: {win_sec}/{hop_sec}')
    torch = _device(gpu)
    from funasr.models.campplus.utils import extract_feature

    clips = _clips(wav_path, segments)
    model = _campplus(gpu)
    results = []
    with torch.inference_mode():
        for cid, wave in clips:
            if not wave.any():
                results.append(_record(cid, 'campplus', 0.0, 0.0, 0))
                continue
            padded = np.pad(wave, (0, max(0, window - len(wave))))
            starts = list(range(0, len(padded) - window + 1, hop))
            if starts[-1] != len(padded) - window:
                starts.append(len(padded) - window)
            vectors = []
            for offset in range(0, len(starts), CAMP_BATCH):
                group = starts[offset:offset + CAMP_BATCH]
                samples = [torch.from_numpy(padded[start:start + window]) for start in group]
                features, _, _ = extract_feature(samples)
                assert features.ndim == 3 and features.shape[-1] == 80, (cid, features.shape)
                embeddings = model(features.float().cuda()).cpu().numpy()
                assert embeddings.shape == (len(group), 192), (cid, embeddings.shape)
                vectors.append(embeddings)
            results.append(_speaker_changes(cid, np.concatenate(vectors)))
    return results
