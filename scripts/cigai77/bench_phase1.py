"""Phase 1: isolated single-device workers and synchronized multi-device trials."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import shlex
import socket
import subprocess
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(os.environ['DENOISE_OUT_DIR']) if os.environ.get('DENOISE_OUT_DIR') else ROOT / 'outputs/pipeline'
LIVE = ROOT / 'data/audio/live_48k_stereo.wav'
V2 = ROOT / 'data/bench_v2'
CACHE = ROOT / 'outputs/eval/bench_v2/_light_asd_cache'
_DEFAULT_NONVERBAL = Path('/mnt/storage/ysl/project/audiobook/audiobook-dataset/.venv-nonverbal')
NONVERBAL = (
    Path(os.environ['DENOISE_NONVERBAL_VENV'])
    if os.environ.get('DENOISE_NONVERBAL_VENV')
    else (_DEFAULT_NONVERBAL if _DEFAULT_NONVERBAL.is_dir() else ROOT / '.venv-nonverbal')
)
ENVS = {'tfgridnet': ROOT / '.venv-se', 'flow': ROOT / '.venv-r2-audio',
        'euler': ROOT / '.venv-r2-audio', 'quality': ROOT / '.venv-eval-extra',
        'visual': ROOT / '.venv-r2-av', 'ced': ROOT / '.venv-eval-extra',
        'sense': NONVERBAL, 'campplus': NONVERBAL, 'diarizen': ROOT / '.venv-osd'}
GPUS = (0, 1, 2, 3)
SEED = 0
SR = 48_000
CHUNK = 8 * SR
MIN_AUDIO = 240
COMPARE_CHUNKS = 8
MAX_DIFF = 1e-4
STEPS = (6, 8, 10, 15)
CORE = (5, 6, 7, 8, 9, 20)
SILENT = (1, 2, 3, 4, 10, 11, 12, 18)
MULTI = (10, 11, 12, 13, 17)
TIMEOUT = 3600


def parse_gpus(value):
    parts = value.split(',')
    if any(part not in ('0', '1', '2', '3') for part in parts) or len(set(parts)) != len(parts):
        raise argparse.ArgumentTypeError(f'Expected unique physical GPUs in 0..3, got {value!r}')
    return tuple(map(int, parts))


def save(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    temporary.write_text(text + '\n', encoding='utf-8')
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def manifest(name):
    path = ROOT / 'outputs/manifest' / name / 'segments.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == len({row['segment_id'] for row in rows}) == {
        'bench_v2': 20, 's1_xiaoyu': 25, 'live': 83}[name], path
    for number, row in enumerate(rows, 1):
        assert row['audio_id'] == name and row['start_sec'] < row['end_sec'], row
        assert abs(row['end_sec'] - row['start_sec'] - row['duration_sec']) < 1 / SR, row
        if name == 'bench_v2':
            assert row['segment_id'].startswith(f'v2_{number:02d}_'), row
        if number > 1:
            assert abs(rows[number - 2]['end_sec'] - row['start_sec']) < 1 / SR, row
    return rows


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def compare(output, reference):
    assert output.shape == reference.shape and output.ndim == 1, (output.shape, reference.shape)
    assert np.isfinite(output).all() and np.isfinite(reference).all(), output.shape
    candidate, target = output.astype(np.float64), reference.astype(np.float64)
    norm = np.linalg.norm(candidate) * np.linalg.norm(target)
    assert norm > 0, (output.shape, norm)
    cosine = float(np.clip(np.dot(candidate, target) / norm, -1, 1))
    signal = target * (np.dot(candidate, target) / np.dot(target, target))
    residual = candidate - signal
    eps = np.finfo(np.float64).eps
    return dict(max_abs_diff=float(np.max(np.abs(candidate - target))), cos_sim=cosine,
                si_sdr_db=10 * math.log10((np.dot(signal, signal) + eps) / (np.dot(residual, residual) + eps)))


def load_enhancer(kind):
    import torch
    from src.denoise.contract import is_zw_ppu
    from src.denoise.runners import flowsep_runner, urgent26_runner

    use_flow_fp16 = (kind == 'flow') and (not is_zw_ppu()) and os.environ.get('ALL5_FLOW_FP16', '1') != '0'
    if not is_zw_ppu():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if kind == 'flow':
        predict = urgent26_runner.load_urgent({'model_id': urgent26_runner.FLOW})
        network = inspect.getclosurevars(predict).nonlocals['network']
        prior = network.ode.prior_sampling

        def seeded_prior(shape, features):
            assert shape == features.shape and shape[0] == len(seeds), (shape, seeds)
            samples = []
            for seed, feature in zip(seeds, features.split(1), strict=True):
                torch.cuda.manual_seed(seed)
                samples.append(prior(feature.shape, feature)[0])
            return torch.cat(samples), None

        network.ode.prior_sampling = seeded_prior
    else:
        modules = inspect.getclosurevars(flowsep_runner.load_tfgridnet({})).nonlocals

    def infer(audio, chunk_ids, steps=15):
        seeds[:] = [SEED + index for index in chunk_ids]
        assert audio.shape == (len(seeds), CHUNK) and audio.dtype == np.float32, (seeds, audio.shape)
        wave = torch.from_numpy(audio).cuda()
        lengths = torch.full((len(seeds),), CHUNK, device='cuda', dtype=torch.long)
        if kind == 'flow':
            if use_flow_fp16:
                with torch.autocast('cuda', dtype=torch.float16):
                    result = network.enhance(wave, SR, lengths, N=steps)
                result = result.float()
            else:
                result = network.enhance(wave, SR, lengths, N=steps)
        else:
            scale = wave.std(dim=1, keepdim=True)
            spectrum, frames = modules['encoder'](wave / scale, lengths, fs=SR)
            estimates, _, _ = modules['separator'](spectrum, frames)
            decoded, _ = modules['decoder'](estimates[0], lengths, fs=SR)
            result = decoded * scale
        assert result.shape == wave.shape and result.dtype == wave.dtype, (seeds, result.shape, result.dtype)
        values = result.cpu().numpy()
        assert np.isfinite(values).all(), (kind, seeds, values.shape)
        return values

    seeds = []
    return infer


def prepare_audio(job):
    import soundfile as sf

    infer = load_enhancer(job['kind'])
    batch, rank = job['batch'], job['rank']
    blocks = math.ceil(job['min_chunks'] / (job['workers'] * batch))
    samples = blocks * batch * CHUNK
    with sf.SoundFile(LIVE) as stream:
        assert stream.samplerate == SR and stream.channels == 2, LIVE
        offset = rank * blocks * batch % (len(stream) // CHUNK)
        stream.seek(offset * CHUNK)
        audio = stream.read(samples, dtype='float32')
        if len(audio) < samples:
            stream.seek(0)
            audio = np.concatenate([audio, stream.read(samples - len(audio), dtype='float32')])
    audio = audio.mean(axis=1).reshape(blocks, batch, CHUNK)
    assert np.isfinite(audio).all() and (audio.std(axis=-1) > 0).all(), (LIVE, audio.shape)
    infer(audio[0], range(offset, offset + batch))

    def measure():
        outputs = []
        for index, block in enumerate(audio):
            start = offset + index * batch
            enhanced = infer(block, range(start, start + batch))
            if job['trial'] == 'batch' and index * batch < COMPARE_CHUNKS:
                outputs.append(enhanced)
        return samples / SR, dict(first_chunk=offset, chunks=batch * blocks, batches=blocks), outputs

    return measure


def worker(job):
    gpu = job['gpu']
    if type(gpu) is not int or gpu not in GPUS or os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise RuntimeError(f'Unsafe worker GPU assignment: {gpu}')
    directory = Path(job['directory'])
    rank = job['rank']
    import torch

    from src.denoise.contract import is_zw_ppu

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1, gpu
    torch.backends.cudnn.enabled = (not is_zw_ppu()) or (job['kind'] in ('visual', 'diarizen', 'campplus'))
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    kind = job['kind']
    if kind in ('euler', 'quality'):
        with torch.inference_mode():
            result = run_euler(job) if kind == 'euler' else run_quality(job)
        save(directory / f'{rank}.json', result)
        return
    with torch.inference_mode():
        if kind in ('tfgridnet', 'flow'):
            measure = prepare_audio(job)
        elif kind == 'visual':
            measure = prepare_visual(job)
        elif kind in ('sense', 'ced'):
            measure = prepare_listener(job)
        else:
            measure = prepare_osd(job)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ready = time.monotonic()
        (directory / f'{rank}.ready').touch()
        while not (directory / 'go').exists():
            if time.monotonic() - ready > TIMEOUT:
                raise TimeoutError(directory)
            if (directory / 'abort').exists():
                raise RuntimeError(f'Peer failed: {directory}')
            time.sleep(0.005)
        start = time.monotonic()
        seconds, details, samples = measure()
        torch.cuda.synchronize()
        end = time.monotonic()
        peak = torch.cuda.max_memory_allocated() / 2**30
        assert seconds > 0 and peak > 0 and end > start, (job, seconds, peak)
        if samples:
            np.save(directory / 'reference.npy', np.concatenate(samples)[:COMPARE_CHUNKS], allow_pickle=False)
        save(directory / f'{rank}.json', dict(gpu=gpu, start=start, end=end, audio_sec=seconds,
             peak_vram_gb=peak, torch=torch.__version__, device=torch.cuda.get_device_name(0),
             cudnn_enabled=torch.backends.cudnn.enabled, **details))


def launch(directory, kind, gpus, workers_per_gpu, trial, **options):
    assignments = list(gpus) * workers_per_gpu
    if not assignments or any(type(gpu) is not int or gpu not in GPUS for gpu in gpus) or len(set(gpus)) != len(gpus):
        raise ValueError(f'Invalid GPUs: {gpus}')
    directory.mkdir(parents=True, exist_ok=False)
    config = dict(kind=kind, gpus=list(gpus), workers_per_gpu=workers_per_gpu, trial=trial,
                  workers=len(assignments), directory=str(directory), **options)
    save(directory / 'job.json', config)
    processes = []
    before = time.monotonic()
    try:
        for rank, gpu in enumerate(assignments):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
                       MKL_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', MODELSCOPE_OFFLINE='1',
                       PHASE1_WORK=json.dumps(dict(config, rank=rank, gpu=gpu)), PYTHONHASHSEED=str(SEED),
                       TMPDIR=str(directory), XDG_CACHE_HOME=str(directory / f'cache-{rank}'))
            with (directory / f'{rank}.log').open('w') as log:
                processes.append(subprocess.Popen([str(ENVS[kind] / 'bin/python'), '-Bu', str(Path(__file__).resolve())],
                                                  cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT))
        while kind not in ('euler', 'quality') and not all(
                (directory / f'{rank}.ready').exists() for rank in range(len(assignments))):
            if any(proc.poll() is not None for proc in processes):
                break
            if time.monotonic() - before > TIMEOUT:
                raise TimeoutError(directory)
            time.sleep(0.025)
        cold = time.monotonic() - before
        if any(proc.poll() not in (None, 0) for proc in processes):
            (directory / 'abort').touch()
        elif kind not in ('euler', 'quality'):
            (directory / 'go').touch()
        codes = [proc.wait(timeout=TIMEOUT) for proc in processes]
        if any(codes):
            errors = {rank: (directory / f'{rank}.log').read_text(errors='replace')[-1800:]
                      for rank, code in enumerate(codes) if code}
            raise RuntimeError(f'exit={codes}, logs={errors}')
        records = [read(directory / f'{rank}.json') for rank in range(len(assignments))]
        if kind in ('euler', 'quality'):
            return dict(config, status='ok', **records[0])
        wall = max(row['end'] for row in records) - min(row['start'] for row in records)
        audio = sum(row['audio_sec'] for row in records)
        peaks = {gpu: sum(row['peak_vram_gb'] for row in records if row['gpu'] == gpu) for gpu in gpus}
        return dict(config, status='ok', cold_sec=cold, audio_sec=audio, wall_sec=wall, rtf=wall / audio,
                    throughput=audio / wall, peak_vram_gb=max(peaks.values()), gpu_peaks=peaks, records=records)
    except Exception as error:
        (directory / 'abort').touch()
        for proc in processes:
            if proc.poll() is None:
                proc.wait(timeout=TIMEOUT)
        return dict(config, status='oom_or_error', error=str(error), traceback=traceback.format_exc())


def record(directory, rows, row):
    rows.append(row)
    save(directory / 'trials.json', rows)
    print(directory.name, {key: value for key, value in row.items() if key not in (
        'records', 'traceback', 'directory', 'gpu_peaks', 'comparisons')}, flush=True)


def fastest(rows):
    valid = [row for row in rows if row['status'] == 'ok' and row.get('passed', True)]
    return max(valid, key=lambda row: row['throughput']) if valid else None


def audio_sweep(run, kind):
    directory = run / kind
    gpu = 0 if kind == 'tfgridnet' else 1
    rows = []
    for batch in (1, 2, 4, 8):
        minimum = MIN_AUDIO // 8 if kind == 'tfgridnet' else max(COMPARE_CHUNKS, 2 * batch)
        row = launch(directory / f'b{batch}', kind, [gpu], 1, 'batch', batch=batch, min_chunks=minimum)
        if row['status'] == 'ok':
            try:
                reference = np.load(directory / 'b1/reference.npy', allow_pickle=False)
                candidate = np.load(directory / f'b{batch}/reference.npy', allow_pickle=False)
                assert reference.shape == candidate.shape == (COMPARE_CHUNKS, CHUNK), candidate.shape
                pairs = [compare(output, target) for output, target in zip(candidate, reference, strict=True)]
                diff = max(pair['max_abs_diff'] for pair in pairs)
                row.update(max_abs_diff=diff, cos_sim=min(pair['cos_sim'] for pair in pairs),
                           comparisons=pairs, passed=diff < MAX_DIFF)
            except Exception as error:
                row.update(status='oom_or_error', error=str(error), traceback=traceback.format_exc())
        record(directory, rows, row)
    best = fastest(rows)
    if best is None:
        return rows
    for count in ((1, 2, 4, 6) if kind == 'tfgridnet' else (1, 2, 3, 4)):
        if count == 1 and best['audio_sec'] >= MIN_AUDIO:
            row = dict(best, trial='workers', reused='batch')
        else:
            row = launch(directory / f'w{count}', kind, [gpu], count, 'workers',
                         batch=best['batch'], min_chunks=MIN_AUDIO // 8)
        record(directory, rows, row)
    return rows


def scale(run, kind, gpus):
    directory = run / kind
    rows = read(directory / 'trials.json')
    best = fastest([row for row in rows if row['trial'] == 'workers'])
    if not best:
        return rows
    for count in ((4,) if kind == 'visual' else (1, 2, 4)):
        if count > len(gpus):
            continue
        if any(row['trial'] == 'scale' and row['gpus'] == list(gpus[:count]) for row in rows):
            continue
        if list(gpus[:count]) == best['gpus']:
            row = dict(best, trial='scale', reused='workers')
        else:
            options = dict(stride=best['stride']) if kind == 'visual' else dict(min_chunks=MIN_AUDIO // 8)
            row = launch(directory / f'g{count}', kind, gpus[:count], best['workers_per_gpu'], 'scale',
                         batch=best['batch'], **options)
        if kind == 'visual':
            audit_visual(row, {item['batch']: masks(item) for item in rows if item['trial'] == 'grid'
                               and item['stride'] == 1 and item['status'] == 'ok'})
        record(directory, rows, row)
    return rows


def prepare_osd(job):
    import torch
    from src.eval.audio_metrics import wav_path
    from src.pipeline.osd import detect_overlap_campplus, detect_overlap_diarizen

    detect = {'diarizen': detect_overlap_diarizen, 'campplus': detect_overlap_campplus}[job['kind']]
    inputs = {name: [{key: row[key] for key in ('segment_id', 'start_sec', 'end_sec')} for row in manifest(name)]
              for name in ('s1_xiaoyu', 'live', 'bench_v2')}
    for member, segments in inputs.items():
        detect(wav_path(member, 'raw'), segments, gpu=job['gpu'])

    def measure():
        totals = []
        for name, members in [('test1', ('s1_xiaoyu', 'live')), ('test2', ('bench_v2',))]:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            predictions = []
            for member in members:
                predictions.extend(detect(wav_path(member, 'raw'), inputs[member], gpu=job['gpu']))
            torch.cuda.synchronize()
            wall = time.monotonic() - start
            audio = sum(row['end_sec'] - row['start_sec'] for member in members for row in inputs[member])
            peak = torch.cuda.max_memory_allocated() / 2**30
            totals.append(dict(dataset=name, audio_sec=audio, wall_sec=wall, rtf=wall / audio,
                               peak_vram_gb=peak, predictions=predictions))
        return sum(row['audio_sec'] for row in totals), dict(datasets=totals), None

    return measure


def binary_metrics(truth, predicted):
    assert truth.dtype == predicted.dtype == np.bool_ and truth.shape == predicted.shape, (truth.shape, predicted.shape)
    assert truth.ndim == 1 and truth.size, truth.shape
    tp = int(np.count_nonzero(truth & predicted))
    fp = int(np.count_nonzero(~truth & predicted))
    tn = int(np.count_nonzero(~truth & ~predicted))
    fn = int(np.count_nonzero(truth & ~predicted))
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
                f1=2 * tp / max(1, 2 * tp + fp + fn), fpr=fp / max(1, fp + tn))


def threshold_scan(truth, scores):
    assert np.unique(truth).size == 2 and truth.shape == scores.shape, (truth, scores.shape)
    assert np.all((0 <= scores) & (scores <= 1)), scores
    thresholds = [math.nextafter(float(scores.max()), math.inf), *map(float, np.unique(scores)[::-1])]
    sweep = [dict(threshold=value, **binary_metrics(truth, scores >= value)) for value in thresholds]
    auc = sum((right['fpr'] - left['fpr']) * (right['recall'] + left['recall']) / 2
              for left, right in zip(sweep, sweep[1:]))
    return dict(roc_auc=auc, best=max(sweep, key=lambda point: (point['f1'], -point['fpr'])), sweep=sweep)


def score_osd(row):
    from src.pipeline.osd import DEFAULT_THRESHOLDS

    first = manifest('s1_xiaoyu') + manifest('live')
    second = manifest('bench_v2')
    truth1 = {item['segment_id']: item['raw_omni_activity_type'] == 'multi_speaker' for item in first}
    truth2 = {item['segment_id']: number in MULTI for number, item in enumerate(second, 1)}
    assert (len(truth1), sum(truth1.values()), len(truth2), sum(truth2.values())) == (108, 6, 20, 5)
    assert not any(truth1[item['segment_id']] for item in first[25:])
    datasets = row['records'][0]['datasets']
    for data, labels in zip(datasets, (truth1, truth2), strict=True):
        predictions = data['predictions']
        assert [item['segment_id'] for item in predictions] == list(labels), data['dataset']
        truth = np.array(list(labels.values()))
        scores = np.array([item['multi_spk_score'] for item in predictions])
        decisions = np.array([item['is_multi_speaker'] for item in predictions])
        threshold = DEFAULT_THRESHOLDS[row['kind']]
        assert np.array_equal(decisions, scores >= threshold), row['kind']
        data.update(threshold_scan(truth, scores), default=dict(threshold=threshold, **binary_metrics(truth, decisions)))
        for item in predictions:
            item['label'] = labels[item['segment_id']]
        if data['dataset'] == 'test1':
            data['live_fp'] = int(decisions[25:].sum())
            data['live_fp_at_best'] = int((scores[25:] >= data['best']['threshold']).sum())
        else:
            locked = datasets[0]['best']['threshold']
            data['test1_threshold'] = dict(threshold=locked, **binary_metrics(truth, scores >= locked))
    row['peak_vram_gb'] = max(data['peak_vram_gb'] for data in datasets)
    row['records'][0]['peak_vram_gb'] = row['peak_vram_gb']
    row['gpu_peaks'] = {row['gpus'][0]: row['peak_vram_gb']}


def osd_sweep(run, gpu):
    directory = run / 'osd_steady'
    rows = []
    for kind in ('diarizen', 'campplus'):
        row = launch(directory / kind, kind, [gpu], 1, 'osd')
        if row['status'] == 'ok':
            try:
                score_osd(row)
            except Exception as error:
                row.update(status='oom_or_error', error=str(error), traceback=traceback.format_exc())
        record(directory, rows, row)
    return rows


def prepare_listener(job):
    import torch
    from src.eval.audio_metrics import EXTRA, MODELS, clip, read_audio
    from src.eval.eval_activity import WINDOW, HOP

    segments = manifest('live')
    audio = read_audio('live', 'raw', segments)
    duration = len(audio) / 16_000
    assert abs(duration - segments[-1]['end_sec']) < 1 / 16_000, duration
    if job['kind'] == 'sense':
        from funasr import AutoModel

        model = AutoModel(model=str(MODELS / 'SenseVoiceSmall'), device='cuda:0', disable_update=True,
                          disable_pbar=True, disable_log=True)
        assert next(model.model.parameters()).is_cuda

        def transcribe(row):
            result, = model.generate(input=clip(audio, row).copy(), fs=16_000, language='zh',
                                     use_itn=False, batch_size_s=0)
            assert isinstance(result['text'], str), row['segment_id']
            return result['text']

        transcribe(segments[0])

        def measure():
            texts = [transcribe(row) for row in segments]
            assert len(texts) == 83 and any(texts), len(texts)
            return duration, dict(segments=len(texts), characters=sum(map(len, texts)),
                                  text_sha256=hashlib.sha256(json.dumps(texts).encode()).hexdigest()), None
    else:
        from safetensors.torch import load_file
        from transformers import AutoFeatureExtractor, PretrainedConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        base = EXTRA / 'models/mispeech/ced-base'
        config = PretrainedConfig.from_dict(read(base / 'config.json'))
        extractor = AutoFeatureExtractor.from_pretrained(base, trust_remote_code=True, local_files_only=True)
        model_class = get_class_from_dynamic_module(config.auto_map['AutoModelForAudioClassification'],
                                                   base, local_files_only=True)
        with torch.device('meta'):
            model = model_class(config)
        model.load_state_dict(load_file(base / 'model.safetensors'), strict=True, assign=True)
        model.eval().cuda()
        batch = job['batch']
        assert extractor.sampling_rate == 16_000 and config.outputdim == 527, base

        def predict(windows):
            features = extractor(windows.copy(), sampling_rate=16_000, return_tensors='pt')
            scores = model(features.input_values.cuda()).logits.float().cpu().numpy()
            assert scores.shape == (len(windows), config.outputdim) and np.all((0 <= scores) & (scores <= 1)), scores.shape
            return scores[:, config.label2id['Music']]

        predict(np.lib.stride_tricks.sliding_window_view(audio, WINDOW)[::HOP][:batch])

        def measure():
            padded = np.pad(audio, (0, (WINDOW - len(audio)) % HOP))
            windows = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[::HOP]
            scores = np.concatenate([predict(windows[start:start + batch]) for start in range(0, len(windows), batch)])
            assert len(scores) == len(windows) and len(padded) - len(audio) < HOP, scores.shape
            return duration, dict(windows=len(windows), pad_samples=len(padded) - len(audio),
                                  ced_music_mean=float(scores.mean())), None

    return measure


def listeners(run, gpu):
    directory = run / 'listeners'
    rows = []
    for kind, batches in [('ced', (1, 8, 16, 32)), ('sense', (1,))]:
        for batch in batches:
            row = launch(directory / f'{kind}{batch}', kind, [gpu], 1, 'listener', batch=batch)
            record(directory, rows, row)
    return rows


def interpolate_boxes(count, indices, boxes):
    assert len(indices) == len(boxes) and indices[0] == 0 and indices[-1] < count, (count, indices)
    assert (np.diff(indices) > 0).all(), indices
    observed = np.asarray([box is not None for box in boxes])
    if not observed.any():
        return [None] * count
    coordinates = np.asarray([box for box in boxes if box is not None])
    assert np.isfinite(coordinates).all() and coordinates.shape[1] == 3, coordinates.shape
    frames = np.arange(count)
    interpolated = np.stack([np.interp(frames, indices[observed], column) for column in coordinates.T], axis=1)
    nearest = np.searchsorted((indices[1:] + indices[:-1]) / 2, frames)
    return [tuple(box) if visible else None for box, visible in zip(interpolated, observed[nearest], strict=True)]


def video_crops(path, count, detector, stride, batch):
    import cv2
    from src.denoise.runners.av_tse_runner import FPS, crop_faces, detect_faces

    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened(), path
        width, height = (int(capture.get(prop)) for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    assert min(width, height, count, stride, batch) > 0, (path, width, height, count)
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-threads', '2', '-i', str(path), '-map', '0:v:0',
               '-vf', f'setpts=PTS-STARTPTS,fps={FPS}:round=up', '-frames:v', str(count),
               '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
    gray, boxes, selected = [], [], []
    indices = np.arange(0, count, stride)
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        for frame in range(count):
            buffer = process.stdout.read(height * width * 3)
            if len(buffer) != height * width * 3:
                raise ValueError(f'{path}: short frame {frame}/{count}: {len(buffer)} bytes')
            image = np.frombuffer(buffer, dtype=np.uint8).reshape(height, width, 3)
            gray.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            if frame % stride == 0:
                selected.append(image)
                if len(selected) == batch or frame == indices[-1]:
                    boxes.extend(detect_faces(np.stack(selected), detector, path, int(indices[len(boxes)])))
                    selected.clear()
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    return crop_faces(gray, interpolate_boxes(count, indices, boxes))


def visual_scores(network, raw, crops, *, overlap=False):
    import python_speech_features
    import torch
    from src.denoise.contract import is_zw_ppu
    from src.eval import eval_video_asd as asd

    cudnn_rnn_enabled = not is_zw_ppu()

    original = asd.resample_audio(raw, SR, asd.EVAL_16K_SR)
    missing = len(crops) * asd.FRAME_SAMPLES - len(original)
    assert 0 <= missing < asd.FRAME_SAMPLES, (len(crops), original.shape)
    pcm = np.rint(np.pad(original, (0, missing)) * 32768).clip(-32768, 32767).astype(np.int16)
    features = python_speech_features.mfcc(pcm, asd.EVAL_16K_SR, numcep=asd.MFCC_DIM, winlen=0.025, winstep=0.010)
    assert features.shape == (len(crops) * asd.MFCC_PER_FRAME - 1, asd.MFCC_DIM), features.shape
    sound = torch.from_numpy(np.pad(features, ((0, 1), (0, 0)), mode='edge')).float().cuda()
    visual = torch.from_numpy(crops).float().cuda()
    model = network['model']

    def _window_score(start, end):
        audio = model.forward_audio_frontend(sound[None, start * asd.MFCC_PER_FRAME:end * asd.MFCC_PER_FRAME])
        face = model.forward_visual_frontend(visual[None, start:end])
        assert face.shape == audio.shape, (start, face.shape, audio.shape)
        with torch.backends.cudnn.flags(enabled=cudnn_rnn_enabled):
            joint = model.forward_audio_visual_backend(audio, face)
        score = network['lossAV'](joint)
        assert score.shape == (end - start,), (start, end, score.shape)
        return score

    n = len(crops)
    if not overlap:
        scores = []
        for seconds in asd.CONTEXT_SECONDS:
            window = seconds * asd.FPS
            logits = [_window_score(start, min(start + window, n)) for start in range(0, n, window)]
            scores.append(np.concatenate(logits))
        return np.mean(scores, axis=0, dtype=np.float64)

    acc = np.zeros(n, dtype=np.float64)
    cnt = np.zeros(n, dtype=np.float64)
    for seconds in asd.CONTEXT_SECONDS:
        window = seconds * asd.FPS
        hop = max(12, window // 2)
        starts = list(range(0, max(1, n - window + 1), hop))
        tail = max(0, n - window)
        if starts[-1] != tail:
            starts.append(tail)
        for start in starts:
            end = min(start + window, n)
            acc[start:end] += _window_score(start, end)
            cnt[start:end] += 1.0
    assert (cnt > 0).all() and np.isfinite(acc).all(), (n, cnt.min())
    return acc / cnt


def prepare_visual(job):
    import cv2
    import torch
    from clearvoice.models.av_mossformer2_tse.faceDetector.s3fd import S3FDNet
    from src.denoise.asd_gate import build_hysteresis_mask
    from src.denoise.runners import av_tse_runner as av
    from src.eval import eval_video_asd as asd

    sys.path.insert(0, str(asd.REPOS / 'Light-ASD'))
    from loss import lossAV, lossV
    from model.Model import ASD_Model

    cv2.setNumThreads(1)
    detector = S3FDNet(device='cuda:0')
    detector.load_state_dict(torch.load(av.WEIGHTS / 'sfd_face.pth', map_location='cpu', weights_only=True))
    detector.eval().cuda()
    detector.detect.conf_thresh = av.FACE_CONFIDENCE
    network = torch.nn.ModuleDict({'model': ASD_Model(), 'lossAV': lossAV(), 'lossV': lossV()})
    network.load_state_dict(torch.load(av.WEIGHTS / 'light_asd.model', map_location='cpu', weights_only=True))
    network.cuda().eval()
    subset = manifest('bench_v2')[job['rank']::job['workers']]
    assert subset, job

    def predict(row):
        cid = row['segment_id']
        path = V2 / 'video' / f'{cid}.mp4'
        raw = av.read_video_audio(path)
        assert len(raw) == round(row['duration_sec'] * SR), (path, raw.shape, row)
        count = math.ceil(len(raw) * av.FPS / SR)
        crops, visible = video_crops(path, count, detector, job['stride'], job['batch'])
        assert crops.shape == (count, av.FACE_SIZE, av.FACE_SIZE), (cid, crops.shape)
        scores = visual_scores(network, raw, crops)
        mask = build_hysteresis_mask(visible, scores)
        assert mask.shape == (count,) and mask.dtype == np.bool_, (cid, mask.shape)
        return dict(segment_id=cid, frames=count, open_ratio=float(mask.mean()), mask=np.packbits(mask).tobytes().hex())

    predict(subset[0])

    def measure():
        clips = [predict(row) for row in subset]
        return sum(row['duration_sec'] for row in subset), dict(clips=clips), None

    return measure


def masks(row):
    return {clip['segment_id']: np.unpackbits(np.frombuffer(bytes.fromhex(clip['mask']), np.uint8),
                                             count=clip['frames']).astype(bool)
            for worker_info in row['records'] for clip in worker_info['clips']}


def visual_gate(row, reference):
    actual = masks(row)
    expected = [segment['segment_id'] for segment in manifest('bench_v2')]
    assert set(actual) == set(reference) == set(expected), (list(actual), list(reference))
    matches, frames, closed = 0, 0, True
    for info in row['records']:
        for clip in info['clips']:
            cid = clip['segment_id']
            assert actual[cid].shape == reference[cid].shape, (cid, actual[cid].shape, reference[cid].shape)
            assert float(actual[cid].mean()) == clip['open_ratio'], cid
            count = int((actual[cid] == reference[cid]).sum())
            matches += count
            frames += clip['frames']
            clip.update(matched_frames=count, agreement=count / clip['frames'])
            if expected.index(cid) + 1 in SILENT and actual[cid].any():
                closed = False
    row.update(agreement=matches / frames, matched_frames=matches, frames=frames, closed_all=closed,
               passed=matches / frames >= 0.99 and closed)


def audit_visual(row, references):
    if row['status'] == 'ok':
        try:
            if row['stride'] == 1 and row['trial'] == 'grid':
                references[row['batch']] = masks(row)
            visual_gate(row, references[row['batch']])
        except Exception as error:
            row.update(status='oom_or_error', error=str(error), traceback=traceback.format_exc())


def visual_sweep(run, gpu):
    directory = run / 'visual'
    rows, references = [], {}
    for stride in (1, 3, 5, 8):
        for batch in (8, 32, 64):
            row = launch(directory / f's{stride}b{batch}', 'visual', [gpu], 1, 'grid', stride=stride, batch=batch)
            audit_visual(row, references)
            record(directory, rows, row)
    best = fastest(rows)
    if best:
        for count in (1, 2, 4):
            if count == 1:
                row = dict(best, trial='workers', reused='grid')
            else:
                row = launch(directory / f'w{count}', 'visual', [gpu], count, 'workers',
                             stride=best['stride'], batch=best['batch'])
                audit_visual(row, references)
            record(directory, rows, row)
    return rows


def run_euler(job):
    import torch
    import soundfile as sf
    from src.denoise.contract import save_denoised_outputs
    from src.denoise.runners.clearervoice_runner import overlap_add, read_mono
    from src.denoise.runners.urgent26_runner import OVERLAP_SEC

    begin = time.monotonic()
    infer = load_enhancer('flow')
    segments = manifest('bench_v2')
    clips = []
    for number in CORE:
        row = segments[number - 1]
        cid = row['segment_id']
        assert row['v2_bucket'] == 'H2_speech_over_bg_singing' if number != 20 else cid == 'v2_20_live_0055_clean', cid
        wave = read_mono(V2 / 'wav' / f'{cid}.wav')
        assert len(wave) == round(row['duration_sec'] * SR), (cid, wave.shape)
        clips.append((cid, wave))
    infer(clips[0][1][None, :CHUNK], [0])
    torch.cuda.synchronize()
    cold = time.monotonic() - begin
    directory = Path(job['directory'])
    results = []
    for steps in reversed(STEPS):
        details = []
        torch.cuda.reset_peak_memory_stats()
        for number, (cid, wave) in zip(CORE, clips, strict=True):
            chunk_ids = []

            def enhance(chunk):
                chunk_ids.append((number << 16) + len(chunk_ids))
                return infer(chunk[None], chunk_ids[-1:], steps)[0]

            start = time.monotonic()
            output = overlap_add(wave, CHUNK, OVERLAP_SEC * SR, enhance)
            torch.cuda.synchronize()
            wall = time.monotonic() - start
            duration = len(wave) / SR
            dest = directory / str(steps) / cid
            meta = save_denoised_outputs(output, SR, dest, duration, allow_near_zero=True)
            saved, rate = sf.read(meta['full_wav'], dtype='float32')
            assert rate == SR and saved.shape == wave.shape and np.isfinite(saved).all(), (cid, saved.shape, rate)
            target, rate = sf.read(directory / '15' / cid / 'full.wav', dtype='float32')
            assert rate == SR and target.shape == saved.shape, (cid, rate, target.shape)
            details.append(dict(segment_id=cid, seeds=chunk_ids, audio_sec=duration, wall_sec=wall, rtf=wall / duration,
                                sha256=digest(dest / 'full.wav'), **compare(saved, target)))
            print(steps, cid, details[-1], flush=True)
        audio = sum(row['audio_sec'] for row in details)
        wall = sum(row['wall_sec'] for row in details)
        results.append(dict(steps=steps, audio_sec=audio, wall_sec=wall, rtf=wall / audio, clips=details,
                            peak_vram_gb=torch.cuda.max_memory_allocated() / 2**30))
        save(directory / 'steps.json', results)
    return dict(cold_sec=cold, steps=results, cudnn_enabled=torch.backends.cudnn.enabled)


def calibrated(frames):
    from src.eval.eval_video_asd import metrics

    active = []
    for cid, (visible, scores, energy) in frames.items():
        assert visible.dtype == np.bool_ and visible.shape == scores.shape == energy.shape, (cid, visible.shape)
        assert visible.ndim == 1 and np.isfinite(energy).all() and np.isfinite(scores).all(), cid
        active.append(energy[visible & (scores > 0.5)])
    joined = np.concatenate(active)
    assert joined.size, f'No active frames: {list(frames)}'
    median = float(np.median(joined))
    gain = -24.0 - median
    results = {}
    for cid, (visible, scores, energy) in frames.items():
        raw = metrics(cid, visible, scores, energy)
        adjusted = metrics(cid, visible, scores, energy + gain)
        results[cid] = dict(raw, cal_non_lip_leak=adjusted['non_lip_audio_leak_ratio'],
                            cal_lip_drop=adjusted['lip_active_audio_drop_ratio'])
    return dict(act_med=median, gain_db=gain, active_frames=int(joined.size)), results


def quality_gates(candidate, baseline):
    current, reference = candidate['h2'], baseline['h2']
    clean, clean_ref = candidate['clean'], baseline['clean']
    return dict(pq=current['ab_pq'] >= reference['ab_pq'] - 0.15 and clean['ab_pq'] >= clean_ref['ab_pq'] - 0.15,
                music=current['ced_music_mean'] <= reference['ced_music_mean'] + 0.015,
                leak=current['cal_non_lip_leak'] <= reference['cal_non_lip_leak'] + 0.02,
                drop=current['cal_lip_drop'] <= reference['cal_lip_drop'] + 0.03 and
                clean['cal_lip_drop'] <= clean_ref['cal_lip_drop'] + 0.03,
                cosine=candidate['mean_cos_sim'] >= 0.92)


def run_quality(job):
    import soundfile as sf
    from src.eval.eval_activity import load_predictors
    from src.eval.eval_video_asd import frame_dbfs

    directory = Path(job['directory']).parent / 'euler'
    results = read(directory / 'steps.json')
    assert [row['steps'] for row in results] == list(reversed(STEPS)), directory
    predict = load_predictors()
    for result in results:
        frames = {}
        assert len(result['clips']) == len(CORE), result['steps']
        for clip in result['clips']:
            cid = clip['segment_id']
            source = directory / str(result['steps']) / cid
            assert digest(source / 'full.wav') == clip['sha256'], source
            with np.load(CACHE / f'{cid}.npz', allow_pickle=False) as cache:
                length = int(cache['reference_samples'].item())
                energy = frame_dbfs(source / 'full.wav', length)
                frames[cid] = cache['visible'], cache['scores'], energy
            wave, rate = sf.read(source / 'full_16k_mono.wav', dtype='float32')
            assert rate == 16_000 and wave.shape == (math.ceil(length / 3),), (cid, rate, wave.shape)
            clip.update(predict(wave))
        calibration, metrics = calibrated(frames)
        for clip in result['clips']:
            clip.update(metrics[clip['segment_id']])
        keys = ('ced_music_mean', 'ab_pq', 'ab_pc', 'cal_non_lip_leak', 'cal_lip_drop', 'cos_sim', 'si_sdr_db')
        clips = result['clips']
        result.update(calibration, h2={key: float(np.mean([clip[key] for clip in clips[:5]])) for key in keys},
                      clean={key: clips[-1][key] for key in keys},
                      mean_cos_sim=float(np.mean([clip['cos_sim'] for clip in clips])),
                      mean_si_sdr_db=float(np.mean([clip['si_sdr_db'] for clip in clips])))
        result['gates'] = quality_gates(result, results[0])
        result['passed'] = all(result['gates'].values())
    return dict(steps=results, recommended=min(row['steps'] for row in results if row['passed']))


def ablation(run, gpu):
    result = launch(run / 'euler', 'euler', [gpu], 1, 'ablation')
    save(run / 'euler.json', result)
    if result['status'] == 'ok':
        quality = launch(run / 'quality', 'quality', [gpu], 1, 'ablation')
        save(run / 'quality.json', quality)
        print('quality', quality.get('recommended'), quality.get('error'), flush=True)
    else:
        print(result['error'], flush=True)


def metadata(run, stage, gpus):
    files = [Path(__file__).resolve(), ROOT / 'src/pipeline/osd.py']
    if stage in ('tfgridnet', 'flow', 'stage0', 'all'):
        files.append(LIVE)
    if stage in ('all', 'tfgridnet'):
        files.extend(ROOT / 'weights/lane2' / name for name in ('config.yaml', 'valid.loss.ave_5best.pth'))
    if stage in ('all', 'flow'):
        files.extend([ROOT / 'weights/r2_audio/flow_bsrnn.ckpt',
                      ENVS['quality'] / 'models/facebook/audiobox-aesthetics/checkpoint.pt'])
        segments = manifest('bench_v2')
        for number in CORE:
            cid = segments[number - 1]['segment_id']
            files.extend([V2 / 'wav' / f'{cid}.wav', CACHE / f'{cid}.npz'])
    if stage in ('all', 'stage0', 'flow'):
        files.append(ENVS['quality'] / 'models/mispeech/ced-base/model.safetensors')
    if stage in ('all', 'stage0'):
        from src.eval.audio_metrics import MODELS
        files.extend([ROOT / 'weights/r2_av/sfd_face.pth', ROOT / 'weights/r2_av/light_asd.model',
                      MODELS / 'SenseVoiceSmall/model.pt'])
        files.extend(V2 / 'video' / f"{row['segment_id']}.mp4" for row in manifest('bench_v2'))
    if stage in ('all', 'osd'):
        for name in ('diarizen_s80/pytorch_model.bin', 'diarizen_s80/config.toml',
                     'campplus/campplus_cn_common.bin', 'campplus/config.yaml'):
            files.append(ROOT / 'weights/r3_osd' / name)
    for name in ('s1_xiaoyu', 'live', 'bench_v2'):
        if stage in ('all', 'osd') or stage == 'stage0' and name == 'live':
            files.append(ROOT / 'outputs/denoised' / name / 'raw/full_16k_mono.wav')
        if stage in ('all', 'osd', 'stage0') or stage == 'flow' and name == 'bench_v2':
            files.append(ROOT / 'outputs/manifest' / name / 'segments.jsonl')
    return dict(run=str(run), hostname=socket.gethostname(), gpus=list(gpus), stage=stage, seed=SEED,
                generated_utc=datetime.now(timezone.utc).isoformat(),
                git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, cwd=ROOT).strip(),
                reproduce=f"python3 scripts/cigai77/bench_phase1.py --gpus {','.join(map(str, gpus))} --stage {stage}",
                environments={name: str(path) for name, path in ENVS.items()},
                hashes={str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): digest(path) for path in files},
                measurement=dict(chunk_samples=CHUNK, sample_rate=SR, inference_mode=True, flow_batch_steps=15,
                                 noise_seed='0 + live chunk index; (clip number << 16) + local chunk index for Euler',
                                 comparison_chunks=COMPARE_CHUNKS, max_abs_diff_exclusive=MAX_DIFF,
                                 visual_min_agreement=0.99, closed_segments=list(SILENT), euler_segments=list(CORE),
                                 cudnn_disabled=['tfgridnet', 'flow', 'euler', 'quality', 'ced', 'sense', 'ASD RNN'],
                                 cudnn_enabled=['S3FD', 'ASD convolution', 'diarizen', 'campplus'],
                                 memory='GiB; maximum across GPUs of sum of worker torch.cuda.max_memory_allocated peaks',
                                 cold='process launch to warmup barrier; excluded from steady wall time',
                                 steady='max(synchronized worker end) - min(worker start), monotonic clock',
                                 si_sdr='48 kHz saved PCM16; projection without centering; float64 epsilon in powers'),
                osd_sources=dict(diarizen='BUT-FIT/diarizen-wavlm-base-s80-md@e73cd10d8ef421c896de4a21804850d298cfbef6',
                                 campplus='iic/speech_campplus_sv_zh-cn_16k-common@013c18884dffb82846cf472dd06dd4a08d97e2cd',
                                 diarizen_source_sha256='7496a2ef7da07a6c98ea265319573c1de45cdcfc4854eab3249c202d635cd05b',
                                 win_sec=1.5, hop_sec=0.5, diarizen_batch=8, campplus_batch=64,
                                 labels='test1: manifest.raw_omni_activity_type == multi_speaker; test2: prescribed IDs',
                                 test2_positive_numbers=list(MULTI),
                                 model_files_bytes={name: sum(path.stat().st_size for path in
                                                             (ROOT / 'weights/r3_osd' / name).glob('*') if path.is_file())
                                                    for name in ('diarizen_s80', 'campplus')} if stage in ('all', 'osd') else {},
                                 warmup='full unlabeled pass on each waveform before timed inference'))


def recommendations(data):
    result = {}
    for key in ('tfgridnet', 'flow', 'visual'):
        if key not in data:
            continue
        best = fastest([row for row in data[key] if row['trial'] == 'workers'])
        if best:
            config = dict(batch_size=best['batch'], workers_per_gpu=best['workers_per_gpu'])
            if key == 'visual':
                config.update(stride=best['stride'], face_batch=best['batch'])
            result[key] = config
    if 'quality' in data and data['quality']['status'] == 'ok':
        result['euler_steps'] = data['quality']['recommended']
    if 'listeners' in data:
        best = fastest([row for row in data['listeners'] if row['kind'] == 'ced'])
        if best:
            result['ced_batch'] = best['batch']
    if 'osd' in data:
        valid = [row for row in data['osd'] if row['status'] == 'ok']
        if len(valid) == 2:
            best = max(valid, key=lambda row: sum(item['default']['f1'] for item in row['records'][0]['datasets']))
            result.update(osd_backend=best['kind'], commercial_candidate='campplus',
                          osd_policy='review only; no automatic rejection')
    return result


def table(lines, headers, rows):
    lines.extend(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'])
    for row in rows:
        assert len(row) == len(headers), (headers, row)
        lines.append('| ' + ' | '.join(str(value).replace('|', '\\|') for value in row) + ' |')
    lines.append('')


def fmt(value, digits=5):
    return '—' if value is None else f'{value:.{digits}f}'


def throughput_table(lines, rows):
    headers = ['模型/试验', '物理卡', 'B', 'W/卡', 'stride', '音频 s', '冷启动 s', '稳态 s', '倍实时', 'RTF',
               '峰值 GiB/卡', '最大误差', '最小余弦', '掩码一致率', '闭嘴全零', '状态']
    values = []
    for row in rows:
        status = row['status'] if row.get('passed', True) else '未过门禁'
        if 'reused' in row:
            status += f" (复用 {row['reused']})"
        values.append([row['kind'] + '/' + row['trial'], ','.join(map(str, row['gpus'])), row.get('batch', '—'),
                       row['workers_per_gpu'], row.get('stride', '—'), fmt(row.get('audio_sec'), 3),
                       fmt(row.get('cold_sec'), 3), fmt(row.get('wall_sec'), 4), fmt(row.get('throughput'), 3),
                       fmt(row.get('rtf'), 7), fmt(row.get('peak_vram_gb'), 4),
                       f"{row['max_abs_diff']:.6g}" if 'max_abs_diff' in row else '—', fmt(row.get('cos_sim'), 10),
                       fmt(row.get('agreement'), 6), row.get('closed_all', '—'), status])
    table(lines, headers, values)
    for row in rows:
        if row['status'] != 'ok':
            lines.append(f"- **{row['status']}** `{row['directory']}`：{row['error'][-500:]}\n")


def quality_report(lines, quality):
    lines.append('### Euler 六段配对消融\n')
    if quality['status'] != 'ok':
        lines.append(f"**未完成**：{quality['error']}\n")
        return
    lines.extend([f"按五项门禁选 **N={quality['recommended']}**。每步数总计 {quality['steps'][0]['audio_sec']:.2f} s；"
                  '8 s 窗、2 s 线性交叠，B=1，计推理与拼接，不计保存或评测。',
                  '每个 N 独立汇总六段 `visible & (scores > 0.5)` 帧，以 −24 dBFS 减去中位数校准。'
                  '泄漏：可见、校准能量 > −42 dBFS、分数 < 0；误删：可见、分数 > 0.5、校准能量 < −55 dBFS。分母均为该段全部帧。',
                  'N=15 同次同种子重跑。门禁：H2 均值与干净段 PQ 最多降 0.15；H2 音乐、泄漏最多增 0.015、0.02；'
                  'H2 与干净段误删最多增 0.03；六段均值余弦 ≥0.92。H2 为 05–09，干净段为 20。\n'])
    summary, clips = [], []
    for step in quality['steps']:
        h2, clean = step['h2'], step['clean']
        failed = ', '.join(name for name, passed in step['gates'].items() if not passed)
        summary.append([step['steps'], fmt(step['rtf']), fmt(step['peak_vram_gb']), fmt(step['act_med']), fmt(step['gain_db']),
                        *[fmt(h2[key]) for key in ('ced_music_mean', 'ab_pq', 'ab_pc', 'cal_non_lip_leak', 'cal_lip_drop')],
                        fmt(clean['ab_pq']), fmt(clean['cal_lip_drop']), fmt(step['mean_cos_sim'], 7),
                        fmt(step['mean_si_sdr_db'], 2) if step['steps'] != 15 else '自身', failed or '通过'])
        for clip in step['clips']:
            clips.append([step['steps'], clip['segment_id'], *[fmt(clip[key], 6) for key in (
                'rtf', 'ced_music_mean', 'ab_pq', 'ab_pc', 'non_lip_audio_leak_ratio', 'lip_active_audio_drop_ratio',
                'cal_non_lip_leak', 'cal_lip_drop', 'cos_sim')], fmt(clip['si_sdr_db'], 3) if step['steps'] != 15 else '自身'])
    table(lines, ['N', 'RTF', 'GiB', '活跃中位 dBFS', '增益 dB', 'H2 音乐', 'H2 PQ', 'H2 PC', 'H2 泄漏', 'H2 误删',
                  '干净 PQ', '干净误删', '余弦', 'SI-SDR dB', '未通过项'], summary)
    leak_limit = quality['steps'][0]['h2']['cal_non_lip_leak'] + 0.02
    rejected = [str(row['steps']) for row in quality['steps'] if not row['gates']['leak']]
    if rejected:
        lines.append(f"N={', '.join(rejected)} 的 H2 校准泄漏超过门限 {leak_limit:.5f}。校准后的 dBFS 仅用于唇动指标，不修改波形。\n")
    table(lines, ['N', '片段', 'RTF', 'CED 音乐', 'PQ', 'PC', '原泄漏', '原误删', '校准泄漏', '校准误删', '余弦', 'SI-SDR dB'], clips)


def osd_report(lines, rows):
    lines.extend(['## 4. 双路线 OSD\n', '测试集 1：s1_xiaoyu 25 段（6 正）+ live 83 段（全负），取清单 raw_omni_activity_type；'
                  '测试集 2：bench_v2 20 段（10–13、17 为正）。两路线均先无标签完整预热一遍，计时包含读取、特征与打分。'
                  '标签是片段级多人标记，不等同于逐帧重叠真值。两集部分素材同源，不能视为独立验证集。',
                  'DiariZen：16 s 局部 powerset，11 帧中值滤波后统计双人帧；分数为双人后验与非主说话人单人后验之和的时间均值。'
                  'CAM++：1.5 s 窗 / 0.5 s 步长，平均链接聚类（同人余弦 0.31）；分数为次簇占比、相邻换簇率、相邻余弦标准差的均值。'
                  'CAM++ 的 overlap_ratio 是换簇率代理，不是同时发声比例。',
                  '按 multi_spk_score ≥ 阈值判正。FPR=FP/(FP+TN)，无预测正例时 Precision 记 0。固定阈值与集内扫阈值分列，'
                  '后者仅描述本集上限，不作为部署阈值。两条路线均只建议辅助复核。DiariZen 权重为 CC BY-NC 4.0，仅限非商用；'
                  'CAM++ 模型卡标注 Apache 2.0，商用仍需单独审查整个链路。\n'])
    throughput_table(lines, rows)
    summary, detail = [], []
    for row in rows:
        if row['status'] != 'ok':
            continue
        for data in row['records'][0]['datasets']:
            for mode in ('default', 'best', 'test1_threshold'):
                if mode not in data:
                    continue
                point = data[mode]
                live = data.get('live_fp' if mode == 'default' else 'live_fp_at_best')
                summary.append([row['kind'], data['dataset'], mode, fmt(data['rtf'], 7), fmt(data['peak_vram_gb'], 4),
                                fmt(data['roc_auc']), repr(point['threshold']), *[point[key] for key in ('tp', 'fp', 'tn', 'fn')],
                                *[fmt(point[key]) for key in ('precision', 'recall', 'f1', 'fpr')],
                                f'{live}/83' if live is not None else '—'])
            for point in data['sweep']:
                detail.append([row['kind'], data['dataset'], repr(point['threshold']),
                               *[point[key] for key in ('tp', 'fp', 'tn', 'fn')],
                               *[fmt(point[key], 6) for key in ('precision', 'recall', 'f1', 'fpr')]])
    table(lines, ['后端', '测试集', '阈值来源', 'RTF', 'GiB', 'AUC', '阈值', 'TP', 'FP', 'TN', 'FN',
                  'Precision', 'Recall', 'F1', 'FPR', 'live 误报'], summary)
    lines.append('### ROC / F1 全部切点（含全负端点；同分同时入列）\n')
    table(lines, ['后端', '测试集', '阈值', 'TP', 'FP', 'TN', 'FN', 'Precision', 'Recall/TPR', 'F1', 'FPR'], detail)


def markdown(data):
    meta, rec = data['metadata'], data['recommendations']
    lines = ['# Phase 1｜高并发吞吐与 OSD 横评\n', f"运行：`{meta['run']}` · {meta['hostname']} · 物理卡 {meta['gpus']} · {data['status']}。",
             f"复现：`{meta['reproduce']}`。仅测试列出的配置，未测更大批量或更多实例。\n", '## 推荐配置\n']
    for key in ('tfgridnet', 'flow', 'visual'):
        if key not in rec:
            continue
        best = rec[key]
        extra = f"，stride={best['stride']}" if key == 'visual' else ''
        if key == 'flow' and 'euler_steps' in rec:
            extra += f"，Euler N={rec['euler_steps']}"
        scale_rows = [row for row in data[key] if row['trial'] == 'scale' and row['status'] == 'ok' and row.get('passed', True)]
        if key == 'visual':
            scale_rows.insert(0, fastest([row for row in data[key] if row['trial'] == 'workers']))
        speeds = '，'.join(f"{len(row['gpus'])} 卡 {row['throughput']:.2f}×" for row in scale_rows)
        lines.append(f"- {key}：B={best['batch_size']}，W={best['workers_per_gpu']}/卡{extra}。{speeds}")
    if 'ced_batch' in rec:
        lines.append(f"- CED-base：B={rec['ced_batch']}。")
    if 'osd_backend' in rec:
        lines.append(f"- 非商用 OSD：{rec['osd_backend']}（两集固定阈值 F1 等权平均较高）；商用候选 CAM++。均不自动丢弃片段。")
        for row in data['osd']:
            first, second = row['records'][0]['datasets']
            lines.append(f"- {row['kind']}：固定阈值 {first['default']['threshold']}，两集 F1 分别为 "
                         f"{first['default']['f1']:.3f}、{second['default']['f1']:.3f}，live 误报 {first['live_fp']}/83。"
                         f"集 1 最优 F1 阈值下，live 误报 {first['live_fp_at_best']}/83，但仅召回 {first['best']['tp']}/6。")
    lines.extend(['', '计时：常驻模型预热后同步起跑，最晚 GPU 同步完成减最早开始为稳态墙钟；RTF=墙钟/实际音频秒。'
                  '冷启动含解释器、模型加载和预热；同一档复用的实测明确标出。显存按单卡各进程 PyTorch 分配峰值之和取最大卡（GiB），'
                  '不是驱动总占用或逐时采样值。分档单次实测，接近的吞吐不代表统计显著差异。',
                  '音频吞吐使用 live 的真实 48 kHz 非重叠 8 s 块，按整批均分，超过一遍时从头循环；不计预读。'
                  '比较前 8 块相对 B=1 的最大绝对误差、最小余弦；误差 <1e−4 才进入并发选择。Flow 固定每块先验种子，吞吐为 15 步。\n'])
    for key, title in [('tfgridnet', '1. TF-GridNet URGENT25'), ('flow', '2. URGENT26 BSRNN-Flow')]:
        if key in data:
            lines.append(f'## {title}\n')
            throughput_table(lines, data[key])
    if 'quality' in data:
        quality_report(lines, data['quality'])
    if 'visual' in data:
        lines.extend(['## 3. Stage 0\n', '每档 20 段 237.56 s，含解码、抽帧检测、框插值、全帧 Light-ASD、门控。'
                      '与同一 face_batch 的 stride=1 按全部帧加权比较，≥99% 且 01–04、10–12、18 的 open_ratio 均为零才通过。'
                      'CED 用 4 s 窗、2 s 步长且末窗右补零；SenseVoice 逐段覆盖 live 全 83 段。\n'])
        throughput_table(lines, data['visual'] + data['listeners'])
        best = fastest([row for row in data['visual'] if row['trial'] == 'grid'])
        if best:
            lines.append(f"### 最优合格网格逐段掩码：stride={best['stride']}，face_batch={best['batch']}\n")
            lines.append(f"全体 {best['frames']} 帧内匹配 {best['matched_frames']} 帧，"
                         f"差异 {best['frames'] - best['matched_frames']} 帧。门禁按全体帧判定，不是逐段保证 99%。\n")
            table(lines, ['片段', '帧数', '不一致帧', '一致率', 'open_ratio'],
                  [[clip['segment_id'], clip['frames'], clip['frames'] - clip['matched_frames'],
                    fmt(clip['agreement'], 6), fmt(clip['open_ratio'], 6)] for clip in best['records'][0]['clips']])
    if 'osd' in data:
        osd_report(lines, data['osd'])
    return '\n'.join(lines) + '\n'


def report(run, stage, gpus, commands):
    meta = metadata(run, stage, gpus)
    meta['commands'] = commands
    data = dict(metadata=meta)
    for key, group in [('tfgridnet', 'tfgridnet'), ('flow', 'flow'), ('visual', 'stage0'),
                       ('listeners', 'stage0'), ('osd', 'osd')]:
        if stage in ('all', group):
            data[key] = read(run / ('osd_steady' if key == 'osd' else key) / 'trials.json')
    errors = [row for key, rows in data.items() if key != 'metadata' for row in rows if row['status'] != 'ok']
    for key, expected in [('tfgridnet', 8 + sum(size <= len(gpus) for size in (1, 2, 4))),
                          ('flow', 8 + sum(size <= len(gpus) for size in (1, 2, 4))),
                          ('visual', 15 + int(len(gpus) == 4)), ('listeners', 5), ('osd', 2)]:
        if key in data and len(data[key]) != expected and not any(
                row['status'] != 'ok' or not row.get('passed', True) for row in data[key]):
            raise ValueError(f'{run}/{key}: incomplete sweep {len(data[key])}/{expected}')
    if 'flow' in data:
        result = read(run / 'euler.json')
        data['quality'] = read(run / 'quality.json') if result['status'] == 'ok' else result
        if data['quality']['status'] != 'ok':
            errors.append(data['quality'])
        else:
            data['quality'].update(cold_sec=result['cold_sec'], gpu=result['gpus'][0])
    data['recommendations'] = recommendations(data)
    missing = [key for key in ('tfgridnet', 'flow', 'visual') if key in data and key not in data['recommendations']]
    data['status'] = 'completed_with_errors' if errors or missing else 'ok'
    text = markdown(data)
    for directory in (run, OUT):
        save(directory / 'phase1_bench.json', data)
        temp = directory / f'phase1_bench.{os.getpid()}.tmp'
        temp.write_text(text, encoding='utf-8')
        temp.replace(directory / 'phase1_bench.md')
    print(data['status'], data['recommendations'], flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', type=parse_gpus, default=GPUS)
    parser.add_argument('--stage', choices=('all', 'tfgridnet', 'flow', 'stage0', 'osd'), default='all')
    args = parser.parse_args()
    stage, gpus = args.stage, args.gpus
    if (stage in ('tfgridnet', 'all') and 0 not in gpus) or (stage in ('flow', 'all') and 1 not in gpus):
        parser.error('TF-GridNet requires physical GPU 0; Flow requires physical GPU 1')
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, gpus))
    run = OUT / 'runs' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run.mkdir(parents=True)
    print(f'Run: {run}', flush=True)
    lanes = {gpu: [] for gpu in gpus}
    if stage in ('all', 'tfgridnet'):
        lanes[0].append((audio_sweep, 'tfgridnet'))
    if stage in ('all', 'flow'):
        lanes[1].append((audio_sweep, 'flow'))
        gpu = 3 if 3 in gpus else gpus[-1]
        lanes[gpu].append((ablation, gpu))
    if stage in ('all', 'stage0'):
        gpu = 2 if 2 in gpus else gpus[0]
        lanes[gpu].append((visual_sweep, gpu))
        lanes[gpus[0]].append((listeners, gpus[0]))
    if stage in ('all', 'osd'):
        lanes[gpus[-1]].append((osd_sweep, gpus[-1]))

    def execute(queue):
        for function, argument in queue:
            function(run, argument)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        list(pool.map(execute, lanes.values()))
    for group, key, order in [('tfgridnet', 'tfgridnet', (0, 2, 1, 3)), ('stage0', 'visual', GPUS),
                              ('flow', 'flow', (1, 0, 2, 3))]:
        if stage in ('all', group):
            scale(run, key, [gpu for gpu in order if gpu in gpus])
    report(run, stage, gpus, [shlex.join(sys.orig_argv)])


if __name__ == '__main__':
    if 'PHASE1_WORK' in os.environ:
        worker(json.loads(os.environ['PHASE1_WORK']))
    else:
        main()
