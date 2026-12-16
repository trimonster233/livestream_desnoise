"""Score one target pane with Light-ASD on original audio, then audit candidate energy."""

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

from src.denoise.contract import CANONICAL_SR, EVAL_16K_SR, get_git_commit, resample_audio, write_run_meta
from src.denoise.runners.audio_tse_runner import REPOS, SEED, WEIGHTS, activate_gpu
from src.denoise.runners.av_tse_runner import FPS, FRAME_SAMPLES, MIN_FACE_RATIO, read_video_audio, video_features
from src.denoise.runners.clearervoice_runner import ROOT, sha256

INACTIVE_SCORE = 0.0
ACTIVE_SCORE = 0.5
AUDIBLE_DBFS = -42.0
DROPPED_DBFS = -55.0
CONTEXT_SECONDS = (1, 2, 3, 4, 5, 6)
MFCC_PER_FRAME = 4
MFCC_DIM = 13


def frame_dbfs(path, reference_samples):
    """Measure all channels, including a partial last frame, without peak normalization."""
    audio, rate = sf.read(path, dtype='float32', always_2d=True)
    assert rate in (CANONICAL_SR, EVAL_16K_SR) and audio.shape[1] in (1, 2), (path, rate, audio.shape)
    expected = math.ceil(reference_samples * rate / CANONICAL_SR)
    if len(audio) != expected or not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f'{path}: need {expected} finite samples at {rate} Hz, got {audio.shape}')
    step = rate // FPS
    power = np.mean(np.square(audio, dtype=np.float64), axis=1)
    starts = np.arange(0, len(power), step)
    average = np.add.reduceat(power, starts) / np.minimum(step, len(power) - starts)
    return 10 * np.log10(np.maximum(average, np.finfo(np.float64).tiny))


def metrics(segment_id, visible, scores, energy):
    """Ratios use all frames; scores average visible frames only (zero for an empty mask)."""
    assert segment_id and visible.dtype == np.bool_ and visible.ndim == 1 and visible.size, segment_id
    assert scores.shape == energy.shape == visible.shape, (segment_id, visible.shape, scores.shape, energy.shape)
    assert np.isfinite(scores).all() and np.isfinite(energy).all(), f'{segment_id}: non-finite ASD or dBFS'
    voiced = visible & (energy > AUDIBLE_DBFS)
    active = visible & (scores > ACTIVE_SCORE)
    return dict(
        segment_id=segment_id, face_present_ratio=float(visible.mean()), lip_active_ratio=float(active.mean()),
        asd_score_mean=float(scores[visible].mean()) if visible.any() else 0.0,
        asd_score_on_voiced=float(scores[voiced].mean()) if voiced.any() else 0.0,
        non_lip_audio_leak_ratio=float((voiced & (scores < INACTIVE_SCORE)).mean()),
        lip_active_audio_drop_ratio=float((active & (energy < DROPPED_DBFS)).mean()),
        video_lip_usable=bool(visible.mean() >= MIN_FACE_RATIO),
    )


def score_video(raw, crops, checkpoint):
    import python_speech_features
    import torch

    sys.path.insert(0, str(REPOS / 'Light-ASD'))
    from loss import lossAV, lossV
    from model.Model import ASD_Model

    network = torch.nn.ModuleDict({'model': ASD_Model(), 'lossAV': lossAV(), 'lossV': lossV()})
    network.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    network.cuda().eval()
    original = resample_audio(raw, CANONICAL_SR, EVAL_16K_SR)
    missing = len(crops) * FRAME_SAMPLES - len(original)
    assert 0 <= missing < FRAME_SAMPLES, (len(crops), original.shape)
    pcm = np.rint(np.pad(original, (0, missing)) * 32768).clip(-32768, 32767).astype(np.int16)
    features = python_speech_features.mfcc(pcm, EVAL_16K_SR, numcep=MFCC_DIM, winlen=0.025, winstep=0.010)
    count = len(crops) * MFCC_PER_FRAME
    assert features.shape == (count - 1, MFCC_DIM) and np.isfinite(features).all(), (crops.shape, features.shape)
    features = np.pad(features, ((0, 1), (0, 0)), mode='edge')
    sound = torch.from_numpy(features).float().cuda()
    visual = torch.from_numpy(crops).float().cuda()
    scores = []
    for seconds in CONTEXT_SECONDS:
        window = seconds * FPS
        logits = []
        for start in range(0, len(crops), window):
            end = min(start + window, len(crops))
            audio_chunk = sound[None, start * MFCC_PER_FRAME:end * MFCC_PER_FRAME]
            sound_features = network['model'].forward_audio_frontend(audio_chunk)
            face_features = network['model'].forward_visual_frontend(visual[None, start:end])
            assert sound_features.shape == face_features.shape, (start, sound_features.shape, face_features.shape)
            with torch.backends.cudnn.flags(enabled=False):
                joint = network['model'].forward_audio_visual_backend(sound_features, face_features)
            score = network['lossAV'](joint)
            assert score.shape == (end - start,), (checkpoint, start, end, score.shape)
            logits.append(score)
        scores.append(np.concatenate(logits))
    return np.mean(scores, axis=0, dtype=np.float64)


def evaluate(args):
    start = time.perf_counter()
    output = args.output_dir / 'video_asd.jsonl'
    if (args.output_dir / 'full.wav').exists():
        raise ValueError(f'{args.output_dir}: use a separate ASD directory, not a denoiser output')
    meta = dict(model_id='light_asd', model_source='Junhua-Liao/Light-ASD', segment_id=args.segment_id,
                video=str(args.video), audio=str(args.audio), gpu=args.gpu, seed=SEED, device='cuda:0',
                git_commit=get_git_commit(ROOT), command=sys.orig_argv, context_seconds=CONTEXT_SECONDS,
                inactive_score=INACTIVE_SCORE, active_score=ACTIVE_SCORE, audible_dbfs=AUDIBLE_DBFS,
                dropped_dbfs=DROPPED_DBFS, asd_audio_source='original_video', recurrent_backend='torch_native')
    try:
        torch = activate_gpu(args.gpu)
        raw = read_video_audio(args.video)
        energy = frame_dbfs(args.audio, len(raw))
        checkpoint = WEIGHTS / 'light_asd.model'
        duration = len(raw) / CANONICAL_SR
        meta.update(ppu=torch.cuda.get_device_name(0), video_sha256=sha256(args.video), audio_sha256=sha256(args.audio),
                    checkpoint_path=str(checkpoint), checkpoint_sha256=sha256(checkpoint), input_duration_sec=duration)
        with torch.inference_mode():
            crops, visible = video_features(args.video, len(energy), meta)
            scores = score_video(raw, crops, checkpoint)
        torch.cuda.synchronize()
        record = metrics(args.segment_id, visible, scores, energy)
        encoded = json.dumps(record, ensure_ascii=False, allow_nan=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(encoded + '\n', encoding='utf-8')
        elapsed = time.perf_counter() - start
        meta.update(status='ok', elapsed_sec=round(elapsed, 4), rtf=round(elapsed / duration, 6),
                    peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 4), output_sha256=sha256(output),
                    duration_diff_ms=round(1000 * abs(sf.info(args.audio).duration - duration), 6))
    except Exception as error:
        meta.update(status='failed', error=str(error), traceback=traceback.format_exc(),
                    elapsed_sec=round(time.perf_counter() - start, 4))
        write_run_meta(args.output_dir, meta)
        raise
    write_run_meta(args.output_dir, meta)
    print(encoded)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--audio', '--denoised', type=Path, required=True)
    parser.add_argument('--segment-id')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--gpu', type=int, choices=(2, 3), required=True)
    options = parser.parse_args()
    if options.segment_id is None:
        options.segment_id = options.video.stem
    evaluate(options)
