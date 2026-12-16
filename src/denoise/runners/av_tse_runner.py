"""N7: ClearerVoice AV-MossFormer2 on a single target pane, with a shared ASD clock."""

import argparse
import json
import math
import subprocess
from fractions import Fraction
from importlib.resources import files

import numpy as np

from pathlib import Path
from src.denoise.contract import CANONICAL_SR, EVAL_16K_SR
from src.denoise.runners.audio_tse_runner import WEIGHTS, read_wav, run, runner_parser
from src.denoise.runners.clearervoice_runner import MAX_LAG_MS, sha256

MODEL = 'av_mossformer2_tse_16k'
SOURCE = 'alibabasglab/AV_MossFormer2_TSE_16K'
FPS = 25
FRAME_SAMPLES = EVAL_16K_SR // FPS
FACE_CONFIDENCE = 0.9
FACE_BATCH = 8
CROP_SCALE = 0.4
SMOOTH_FRAMES = 13
FACE_SIZE = 112
MIN_FACE_RATIO = 0.5
VISUAL_MEAN, VISUAL_STD = 0.4161, 0.1688


def read_video_audio(path):
    """Use the MP4 audio edit list, not the container duration or trailing AAC padding."""
    streams = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type,start_time,duration_ts,time_base',
        '-of', 'json', str(path),
    ]))['streams']
    audio, = [stream for stream in streams if stream['codec_type'] == 'audio']
    video, = [stream for stream in streams if stream['codec_type'] == 'video']
    offset = float(audio['start_time']) - float(video['start_time'])
    if abs(offset) * 1000 > MAX_LAG_MS:
        raise ValueError(f'{path}: unsynchronized video/audio starts ({offset:.6f} s)')
    length = round(audio['duration_ts'] * Fraction(audio['time_base']) * CANONICAL_SR)
    raw = subprocess.check_output([
        'ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-i', str(path), '-map', '0:a:0',
        '-ac', '1', '-ar', str(CANONICAL_SR), '-af', f'aresample={CANONICAL_SR},atrim=end_sample={length}',
        '-f', 'f32le', '-',
    ])
    wave = np.frombuffer(raw, dtype='<f4')
    assert len(wave) == length > 0 and np.isfinite(wave).all(), (path, length, wave.shape)
    return wave


def detect_faces(frames, detector, path, start):
    import torch
    from clearvoice.models.av_mossformer2_tse.faceDetector.s3fd import img_mean, nms_

    height, width = frames.shape[1:3]
    batch = frames.transpose(0, 3, 1, 2).astype(np.float32) - img_mean
    predictions = detector(torch.from_numpy(batch[:, ::-1].copy()).cuda())[:, 1].cpu().numpy()
    assert np.isfinite(predictions).all(), (path, start, predictions.shape)
    for index, candidates in enumerate(predictions):
        faces = candidates[candidates[:, 0] > FACE_CONFIDENCE][:, [1, 2, 3, 4, 0]]
        if not len(faces):
            yield None
            continue
        faces[:, :4] *= [width, height, width, height]
        faces = faces[nms_(faces, 0.1)]
        if len(faces) != 1:
            raise ValueError(f'{path}: frame {start + index} has {len(faces)} faces; crop the target pane first')
        left, top, right, bottom, _ = faces[0]
        assert right > left and bottom > top, (path, start + index, faces)
        yield ((left + right) / 2, (top + bottom) / 2, max(right - left, bottom - top) / 2)


def crop_faces(gray, detections):
    """Interpolate crop coordinates only; never turn a missing detection into a visible face."""
    import cv2
    from scipy.ndimage import median_filter

    assert len(gray) == len(detections) > 0, (len(gray), len(detections))
    visible = np.array([box is not None for box in detections], dtype=bool)
    crops = np.zeros((len(gray), FACE_SIZE, FACE_SIZE), dtype=np.uint8)
    if not visible.any():
        return crops, visible
    observed = np.asarray([box for box in detections if box is not None])
    coordinates = np.stack([np.interp(np.arange(len(gray)), np.flatnonzero(visible), values)
                            for values in observed.T], axis=1)
    coordinates = median_filter(coordinates, size=(SMOOTH_FRAMES, 1), mode='nearest')
    for index, (center_x, center_y, radius) in enumerate(coordinates):
        pad = math.ceil(radius * (1 + 2 * CROP_SCALE))
        image = cv2.copyMakeBorder(gray[index], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=110)
        left = int(center_x + pad - radius * (1 + CROP_SCALE))
        top = int(center_y + pad - radius)
        side = round(2 * radius * (1 + CROP_SCALE))
        assert left >= 0 and top >= 0 and side > 0, (index, left, top, side)
        face = cv2.resize(image[top:top + side, left:left + side], (2 * FACE_SIZE, 2 * FACE_SIZE))
        margin = FACE_SIZE // 2
        crops[index] = face[margin:margin + FACE_SIZE, margin:margin + FACE_SIZE]
    return crops, visible


def video_features(path, frames, meta):
    import cv2
    import torch
    from clearvoice.models.av_mossformer2_tse.faceDetector.s3fd import S3FDNet

    checkpoint = WEIGHTS / 'sfd_face.pth'
    detector = S3FDNet(device='cuda:0')
    detector.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    detector.eval().cuda()
    detector.detect.conf_thresh = FACE_CONFIDENCE
    cv2.setNumThreads(1)
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened(), f'Cannot open {path}'
        width, height = (int(capture.get(prop)) for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    assert width > 0 and height > 0 and frames > 0, (path, width, height, frames)
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-threads', '2', '-i', str(path), '-map', '0:v:0',
               '-vf', f'setpts=PTS-STARTPTS,fps={FPS}:round=up', '-frames:v', str(frames),
               '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
    gray, detections = [], []
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        for start in range(0, frames, FACE_BATCH):
            count = min(FACE_BATCH, frames - start)
            size = count * height * width * 3
            buffer = process.stdout.read(size)
            if len(buffer) != size:
                raise ValueError(f'{path}: short video at frame {start} of {frames}: {len(buffer)}/{size} bytes')
            batch = np.frombuffer(buffer, dtype=np.uint8).reshape(count, height, width, 3)
            detections.extend(detect_faces(batch, detector, path, start))
            gray.extend(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in batch)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    crops, visible = crop_faces(gray, detections)
    meta.update(face_detector='iic/ClearerVoice-Studio/sfd_face.pth', face_sha256=sha256(checkpoint),
                face_present_ratio=float(visible.mean()), face_threshold=FACE_CONFIDENCE, fps=FPS,
                frame_count=frames, crop_scale=CROP_SCALE, smooth_frames=SMOOTH_FRAMES, min_face_ratio=MIN_FACE_RATIO)
    return crops, visible


def extract(args, audio, meta):
    import torch
    import yaml
    from clearvoice.models.av_mossformer2_tse.av_mossformer2 import AV_MossFormer2_TSE_16K
    from clearvoice.utils.decode import decode_one_audio_AV_MossFormer2_TSE_16K

    crops, visible = video_features(args.input, math.ceil(len(audio) / FRAME_SAMPLES), meta)
    if visible.mean() < MIN_FACE_RATIO:
        raise ValueError(f'{args.input}: insufficient target face coverage {visible.mean():.3f}')
    assert np.max(np.abs(audio)) > 1e-5, f'{args.input}: silent audio track'
    config = files('clearvoice').joinpath('config/inference/AV_MossFormer2_TSE_16K.yaml')
    params = argparse.Namespace(**yaml.safe_load(config.read_text()))
    params.network_audio = argparse.Namespace(**params.network_audio)
    params.network_reference = argparse.Namespace(**params.network_reference)
    params.device = 'cuda:0'
    assert params.sampling_rate == EVAL_16K_SR and params.network_reference.cue == 'lip', params
    checkpoint = WEIGHTS / 'av_mossformer2.pt'
    meta.update(checkpoint_path=str(checkpoint), checkpoint_sha256=sha256(checkpoint), chunk_sec=params.decode_window)
    model = AV_MossFormer2_TSE_16K(params).model
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)['model']
    model.load_state_dict({key.removeprefix('module.'): value for key, value in state.items()})
    model.eval().cuda()
    visual = (crops.astype(np.float32) / 255 - VISUAL_MEAN) / VISUAL_STD
    peak = np.max(np.abs(audio))
    padded = np.pad(audio / peak, (0, len(crops) * FRAME_SAMPLES - len(audio)))
    result = decode_one_audio_AV_MossFormer2_TSE_16K(model, (padded[None], visual[None]), params)
    assert result.shape == padded.shape, (args.input, result.shape, padded.shape)
    return result[:len(audio)].astype(np.float32) * peak


if __name__ == '__main__':
    parser = runner_parser(MODEL, video=True)
    parser.add_argument('--audio', type=Path, default=None,
                        help='Optional lossless pre-denoised WAV overriding the MP4 audio stream.')
    options = parser.parse_args()
    if options.audio is not None:
        def _read_override(_video_path):
            video_wave = read_video_audio(options.input)
            override_wave = read_wav(options.audio, CANONICAL_SR)
            assert abs(len(override_wave) - len(video_wave)) <= 48, (len(override_wave), len(video_wave))
            if len(override_wave) > len(video_wave):
                return override_wave[:len(video_wave)]
            if len(override_wave) < len(video_wave):
                return np.pad(override_wave, (0, len(video_wave) - len(override_wave)))
            return override_wave
        run(options, SOURCE, EVAL_16K_SR, extract, _read_override)
    else:
        run(options, SOURCE, EVAL_16K_SR, extract, read_video_audio)
