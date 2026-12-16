#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=4 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONFAULTHANDLER=1
export TMPDIR="$PWD/runs/lane3/tmp" PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$TMPDIR"
venv="$PWD/.venv-eval-extra"
if [[ ! -e "$venv" ]]; then
    python3 -m venv --system-site-packages "$venv"
fi
grep -qi '^include-system-site-packages = true' "$venv/pyvenv.cfg"
python="$venv/bin/python"
"$python" -m pip install --no-deps --no-cache-dir --index-url https://pypi.org/simple \
    'audiobox-aesthetics==0.0.4' 'submitit==1.5.3' 'pytest==8.4.2' 'pluggy==1.6.0' \
    'httpx==0.28.1' 'socksio==1.0.0'
"$python" -u - <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import sys
import httpx
import torch, torchaudio, triton

for module in (torch, torchaudio, triton):
    assert not Path(module.__file__).is_relative_to(sys.prefix), module.__file__
    print(module.__name__, module.__version__, module.__file__)

def download_ranges(client, url, temp, size):
    chunk = 4 * 1024**2
    offset = temp.stat().st_size if temp.exists() else 0
    def read_chunk(start):
        end = min(start + chunk, size) - 1
        for attempt in range(3):
            try:
                response = client.get(url, headers={'Range': f'bytes={start}-{end}'}).raise_for_status()
                assert response.headers['content-range'] == f'bytes {start}-{end}/{size}', start
                assert len(response.content) == end - start + 1, start
                return response.content
            except httpx.HTTPError as error:
                print(f'range {start}-{end}, attempt {attempt + 1}: {error}', file=sys.stderr)
                if attempt == 2:
                    raise
    with ThreadPoolExecutor(16) as pool, temp.open('ab') as output:
        for data in pool.map(read_chunk, range(offset, size, chunk)):
            output.write(data)
            print(temp.name, output.tell(), '/', size)

def fetch(client, repo, names):
    folder = Path(sys.prefix) / 'models' / repo
    folder.mkdir(parents=True, exist_ok=True)
    api = f'https://www.modelscope.cn/api/v1/models/{repo}/repo'
    response = client.get(api + '/files?Recursive=true&Revision=master')
    print(repo, 'ModelScope', response.status_code)
    if response.status_code == 404:
        revision = '/revision/db3e14a8db4c21b56b165261c39649741a900e7f' if repo == 'mispeech/ced-base' else ''
        info = client.get(f'https://huggingface.co/api/models/{repo}{revision}?blobs=true').raise_for_status().json()
        size = sum(item['size'] for item in info['siblings'])
        print(repo, 'HF', info['sha'], 'total bytes', size)
        if size > 3_000_000_000 or info.get('gated'):
            raise ValueError(f'{repo}: HF size/access policy violation: {size} bytes, gated={info.get("gated")}')
        files = {item['rfilename']: (item['size'], item.get('lfs', {}).get('sha256'),
                 f"https://huggingface.co/{repo}/resolve/{info['sha']}/{item['rfilename']}")
                 for item in info['siblings']}
    else:
        items = response.raise_for_status().json()['Data']['Files']
        files = {item['Path']: (item['Size'], item['Sha256'],
                 f"{api}?Revision=master&FilePath={item['Path']}") for item in items}
    for name in names:
        size, digest, url = files[name]
        target = folder / name
        temp = target.with_suffix(target.suffix + '.partial')
        if not target.exists() and response.status_code == 404 and size > 4 * 1024**2:
            download_ranges(client, url, temp, size)
        elif not target.exists():
            with client.stream('GET', url) as stream, temp.open('wb') as output:
                stream.raise_for_status()
                for chunk in stream.iter_bytes():
                    output.write(chunk)
        path = target if target.exists() else temp
        with path.open('rb') as source:
            actual = hashlib.file_digest(source, 'sha256').hexdigest()
        assert path.stat().st_size == size and (not digest or actual == digest), (path, size, actual)
        if not digest and response.status_code == 404:
            entry = next(item for item in info['siblings'] if item['rfilename'] == name)
            blob = hashlib.sha1(f'blob {size}\0'.encode() + path.read_bytes()).hexdigest()
            assert blob == entry['blobId'], (path, blob)
        if path == temp:
            temp.replace(target)
        print(target, size, actual)

with httpx.Client(timeout=120, follow_redirects=True) as client:
    fetch(client, 'facebook/audiobox-aesthetics', ['checkpoint.pt'])
    fetch(client, 'mispeech/ced-base', ['config.json', 'configuration_ced.py', 'feature_extraction_ced.py',
                                        'modeling_ced.py', 'preprocessor_config.json', 'model.safetensors'])
PY
HF_HUB_OFFLINE=1 "$python" -m src.eval.eval_activity --smoke
