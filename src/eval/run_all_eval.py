"""Run the four listeners in their own Python environments, then join and tag."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import traceback

from src.denoise.contract import get_git_commit
from .audio_metrics import (EXTRA, MODELS, OUTPUTS, ROOT, SEED, eval_dir, load_segments, parser,
                            read_rows, wav_path)
from .eval_omni import DEFAULT_URL, validate_omni


BOOK = Path('/mnt/storage/ysl/project/audiobook/audiobook-dataset')
STAGES = {'nvasr': (BOOK / '.venv-nonverbal', '4'), 'asr': (BOOK / '.venv-qwen3-asr', '5'),
          'activity': (EXTRA, '4'), 'omni': (EXTRA, ''), 'anomalies': (EXTRA, '')}
LOCAL = ('nvasr', 'asr', 'activity')
PILLARS = (*LOCAL, 'omni')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save_meta(directory, meta):
    path = directory / 'run_meta.json'
    temp = path.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def verify_files(audio_id, model_id, segments, meta, names):
    directory = eval_dir(audio_id, model_id)
    assert meta['segments'] == len(segments), directory
    assert (meta['audio_id'], meta['model_id']) == (audio_id, model_id), directory
    assert meta['manifest_sha256'] == digest(OUTPUTS / 'manifest' / audio_id / 'segments.jsonl'), directory
    assert meta['input_sha256'] == digest(wav_path(audio_id, model_id)), directory
    for name in names:
        target = directory / f'{name}.jsonl'
        assert meta['output_sha256'].get(name) == digest(target), target
        rows = read_rows(target, segments)
        if name == 'omni':
            for segment, row in zip(segments, rows, strict=True):
                validate_omni(row, segment['segment_id'])
            parse = json.loads((directory / 'omni_parse.json').read_text())
            assert parse['parsed'] == parse['segments'] == len(rows) and parse['parse_rate'] == 1, (target, parse)


def verify_evaluation(audio_id, model_id, segments, meta=None):
    path = eval_dir(audio_id, model_id) / 'run_meta.json'
    if meta is None:
        meta = json.loads(path.read_text())
    assert meta['status'] == 'ok', path
    verify_files(audio_id, model_id, segments, meta, STAGES)


def update_stream(directory, meta, state, outputs=None):
    """Serialize only metadata merges. The two processes write disjoint JSONL files."""
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        path = directory / 'run_meta.json'
        previous = json.loads(path.read_text()) if path.exists() else {}
        if previous:
            for key in ('audio_id', 'model_id', 'segments', 'manifest_sha256', 'input_sha256', 'seed'):
                assert previous[key] == meta[key], (path, key)
        stream = 'omni' if 'omni' in meta['commands'] else 'local'
        streams = previous.get('streams', {})
        streams[stream] = dict(status=state, command=meta['command'], start_utc=meta['start_utc'])
        if state == 'failed':
            streams[stream]['traceback'] = traceback.format_exc()
        if state != 'running':
            streams[stream]['end_utc'] = datetime.now(timezone.utc).isoformat()
        hashes = previous.get('output_sha256', {})
        for name in (*meta['commands'], 'anomalies'):
            hashes.pop(name, None)
        hashes.update(outputs or {})
        states = {item['status'] for item in streams.values()}
        status = 'failed' if 'failed' in states else 'running' if 'running' in states else 'partial'
        merged = dict(meta, status=status, streams=streams, output_sha256=hashes,
                      start_utc=min(item['start_utc'] for item in streams.values()))
        for key in ('commands', 'gpu'):
            merged[key] = previous.get(key, {}) | meta[key]
        save_meta(directory, merged)
    finally:
        os.close(fd)


def run_stages(audio_id, model_id, omni_url, segments, profile_dir=None, *,
               gpus=None, skip_omni=False, only_omni=False, only_anomalies=False):
    directory = profile_dir or eval_dir(audio_id, model_id)
    input_meta = wav_path(audio_id, model_id).parent / 'run_meta.json'
    denoised = json.loads(input_meta.read_text())
    assert denoised['status'] == 'ok' and (denoised['audio_id'], denoised['model_id']) == (audio_id, model_id), input_meta
    directory.mkdir(exist_ok=True, parents=True)
    source = (profile_dir / 'timeline.jsonl' if profile_dir else
              OUTPUTS / 'manifest' / audio_id / 'segments.jsonl')
    selected = PILLARS if profile_dir else tuple(STAGES)
    if skip_omni:
        selected = LOCAL
    elif only_omni:
        selected = ('omni',)
    elif only_anomalies:
        selected = ('anomalies',)
    commands = {}
    for name in selected:
        venv = STAGES[name][0]
        module = 'anomalies' if name == 'anomalies' else 'eval_' + name
        command = [str(venv / 'bin/python'), '-B', '-u', '-m', 'src.eval.' + module,
                   '--audio-id', audio_id, '--model-id', model_id]
        if name == 'omni':
            command.extend(['--omni-url', omni_url])
        if profile_dir:
            command.extend(['--profile-dir', str(profile_dir)])
        commands[name] = command
    gpu = {key: (gpus or {}).get(key, STAGES[key][1]) for key in commands}
    code = {file.name: digest(file) for file in Path(__file__).parent.glob('*.py')}
    meta = dict(audio_id=audio_id, model_id=model_id, seed=SEED, git_commit=get_git_commit(ROOT),
                start_utc=datetime.now(timezone.utc).isoformat(), command=shlex.join(sys.orig_argv),
                commands=commands, model_root=str(MODELS), gpu=gpu, output_sha256={},
                input_sha256=digest(wav_path(audio_id, model_id)), segments=len(segments),
                manifest_sha256=digest(source), code_sha256=code)
    split = skip_omni or only_omni
    if only_anomalies:
        previous = json.loads((directory / 'run_meta.json').read_text())
        assert previous['status'] in ('partial', 'ok'), directory
        verify_files(audio_id, model_id, segments, previous, PILLARS)
        if model_id == 'raw':
            meta = dict(previous, code_sha256=code)
        else:
            meta.update(start_utc=previous['start_utc'], streams=previous.get('streams', {}),
                        commands=previous['commands'] | commands, gpu=previous['gpu'] | gpu,
                        output_sha256=previous['output_sha256'])
    if split:
        update_stream(directory, meta, 'running')
    elif not (only_anomalies and model_id == 'raw'):
        save_meta(directory, dict(meta, status='running'))

    def run(name):
        work = ROOT / 'runs/lane3'
        temp = work / 'tmp'
        temp.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu[name], HF_HUB_OFFLINE='1',
                   HF_HOME=str(Path.home() / '.cache/huggingface'), PYTHONDONTWRITEBYTECODE='1',
                   XDG_CACHE_HOME=str(work / 'cache'), TMPDIR=str(temp), OMP_NUM_THREADS='4',
                   OPENBLAS_NUM_THREADS='1', PYTHONHASHSEED=str(SEED))
        print(f'CUDA_VISIBLE_DEVICES={gpu[name]} {shlex.join(commands[name])}', flush=True)
        result = subprocess.run(commands[name], cwd=ROOT, env=env, stderr=subprocess.PIPE, text=True)
        if result.returncode:
            raise RuntimeError(f'{name} exit={result.returncode}\n{result.stderr}')
        if result.stderr:
            print(result.stderr, file=sys.stderr, end='')
        read_rows(directory / f'{name}.jsonl', segments)

    try:
        with ThreadPoolExecutor(2) as pool:
            omni = pool.submit(run, 'omni') if 'omni' in commands else None
            if 'nvasr' in commands:
                run('nvasr')
                activity = pool.submit(run, 'activity')
                run('asr')
                activity.result()
            if omni:
                omni.result()
        if 'anomalies' in commands:
            run('anomalies')
        assert digest(source) == meta['manifest_sha256'], f'{source} changed during evaluation'
        assert digest(wav_path(audio_id, model_id)) == meta['input_sha256'], f'{model_id}: audio changed during evaluation'
        outputs = {name: digest(directory / f'{name}.jsonl') for name in commands}
        if split:
            update_stream(directory, meta, 'done', outputs)
            return
        meta['output_sha256'].update(outputs)
        meta['status'] = 'ok'
        if not (only_anomalies and model_id == 'raw'):
            meta['end_utc'] = datetime.now(timezone.utc).isoformat()
        if not profile_dir:
            verify_evaluation(audio_id, model_id, segments, meta)
        save_meta(directory, meta)
    except BaseException:
        if split:
            update_stream(directory, meta, 'failed')
        else:
            save_meta(directory, dict(meta, status='failed', traceback=traceback.format_exc()))
        raise


def main():
    options = parser()
    options.add_argument('--omni-url', default=DEFAULT_URL)
    for name in LOCAL:
        options.add_argument(f'--{name}-gpu', default=STAGES[name][1])
    modes = options.add_mutually_exclusive_group()
    modes.add_argument('--skip-omni', action='store_true')
    modes.add_argument('--only-omni', action='store_true')
    modes.add_argument('--only-anomalies', action='store_true')
    args = options.parse_args()
    segments = load_segments(args.audio_id)
    baseline = eval_dir(args.audio_id, 'raw') / 'run_meta.json'
    if args.model_id != 'raw':
        verify_evaluation(args.audio_id, 'raw', segments)
    elif baseline.exists() and json.loads(baseline.read_text())['status'] == 'ok':
        verify_evaluation(args.audio_id, 'raw', segments)
        if not args.only_anomalies:
            print(f'Raw baseline already complete; verified {len(segments)} segments without overwriting {baseline}')
            return
    gpus = {name: getattr(args, name + '_gpu') for name in LOCAL}
    if not all(gpu.isdecimal() for gpu in gpus.values()):
        options.error(f'Expected a single GPU index for each local stage: {gpus}')
    run_stages(args.audio_id, args.model_id, args.omni_url, segments, gpus=gpus,
               skip_omni=args.skip_omni, only_omni=args.only_omni, only_anomalies=args.only_anomalies)


if __name__ == '__main__':
    main()
