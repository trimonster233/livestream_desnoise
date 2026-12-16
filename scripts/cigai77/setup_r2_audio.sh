#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 PIP_REQUIRE_VIRTUALENV=true
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_INDEX_URL=https://pypi.org/simple
unset ALL_PROXY all_proxy PIP_BREAK_SYSTEM_PACKAGES
export TMPDIR="$PWD/weights/r2_audio/tmp" XDG_CACHE_HOME="$PWD/weights/r2_audio/cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" third_party/r2_audio outputs/denoised/bench_v2
venv="$PWD/.venv-r2-audio"
if [[ ! -f "$venv/pyvenv.cfg" ]]; then
    python3 -m venv --system-site-packages "$venv"
fi
grep -qx 'include-system-site-packages = true' "$venv/pyvenv.cfg"
python="$venv/bin/python"

verify_ppu() {
    "$python" - <<'PY'
import sys
from pathlib import Path
import torch, torchaudio, torchvision, triton

assert sys.prefix != sys.base_prefix, sys.prefix
for module in (torch, torchaudio, torchvision, triton):
    assert not Path(module.__file__).resolve().is_relative_to(sys.prefix), module.__file__
    print(module.__name__, module.__version__, module.__file__)
assert torch.__version__.split('+')[0] == torchaudio.__version__.split('+')[0] == '2.11.0'
assert triton.__version__.split('+')[0] == '3.6.0'
assert torch.cuda.device_count() == 1 and 'ZW-M890P' in torch.cuda.get_device_name(0)
print(torch.cuda.get_device_name(0))
PY
}
verify_ppu
"$python" -m pip install --no-deps --no-build-isolation --no-compile \
    einops==0.8.1 librosa==0.10.2.post1 soxr==0.4.0 lazy-loader==0.4 msgpack==1.1.0 \
    pytest==8.3.5 pluggy==1.5.0 clearvoice==0.1.2 rotary-embedding-torch==0.8.3 \
    python_speech_features==0.6 pydub==0.25.1 yamlargparse==1.31.1 torchinfo==1.8.0 \
    espnet==202511 torch-complex==0.4.4 typeguard==4.4.4 encodec==0.1.1 torch-ema==0.3 \
    pytorch-lightning==2.5.5 torchmetrics==1.7.4 lightning-utilities==0.15.2 \
    ci-sdr==0.0.2 fast-bss-eval==0.1.4 matplotlib==3.9.4 cycler==0.12.1 \
    kiwisolver==1.4.8 contourpy==1.3.1 fonttools==4.56.0
verify_ppu

checkout() {
    local repo=$1 revision=$2 directory="third_party/r2_audio/${1##*/}"
    if [[ ! -d "$directory/.git" ]]; then
        git init -q "$directory"
        git -C "$directory" fetch --depth 1 "https://github.com/$repo.git" "$revision"
        git -C "$directory" checkout -q --detach FETCH_HEAD
    fi
    test "$(git -C "$directory" rev-parse HEAD)" = "$revision"
    git -C "$directory" diff --quiet HEAD --
}
checkout urgent-challenge/urgent2026_challenge_track1 b1dc3ad1e86419ff0bd666f455bda7936bff0e9a
checkout openmirlab/bandit-infer 96ea0ec12aeb444f379c2f5145fb8ee58b58cf19
checkout ysharma3501/LavaSR 33ac040892519c1bb4aed7eb32e79af51cc29e2a
checkout langtech-bsc/vocos 451e522f7a11c3652c9522f63ea6780736d93de0

"$python" -u - <<'PY'
import json
import subprocess
from pathlib import Path

import requests

from src.denoise.runners import dnr_v3_runner, sr48k_runner, urgent26_runner
from src.denoise.runners.urgent26_runner import CODE, URGENT_REPO, WEIGHTS, sha256, verify_assets

MS = 'https://www.modelscope.cn'
HF = 'https://huggingface.co'
HF_REVISION = 'd4add2435a74b3f2dd54a9bbd417a058c68983b1'
CAP = 3_000_000_000
registry = Path('outputs/denoised/bench_v2/skipped_models_r2a.jsonl')


def skip(model, repo, reason, **details):
    row = json.dumps(dict(model_id=model, source=repo, reason=reason, **details), sort_keys=True)
    print(row)
    if not registry.exists() or row not in registry.read_text().splitlines():
        with registry.open('a') as stream:
            print(row, file=stream)


def public_info(url):
    response = requests.get(url, timeout=45)
    if response.status_code in (401, 403, 404):
        return response.status_code, None
    response.raise_for_status()
    return response.status_code, response.json()


def resolve(model, repo, assets):
    if repo == URGENT_REPO:
        readme = (CODE / 'urgent2026_challenge_track1/readme.md').read_text()
        for name in assets:
            assert f'{HF}/{repo}/resolve/main/{name}' in readme, name
        for mirror in (repo, 'hf/' + repo.replace('/', '-')):
            status, _ = public_info(f'{MS}/api/v1/models/{mirror}/repo/files?Recursive=true')
            if status != 404:
                raise RuntimeError(f'{mirror}: ModelScope HTTP {status}; verify mirror before using HF')
        status, info = public_info(f'{HF}/api/models/{repo}/revision/{HF_REVISION}?blobs=true')
    else:
        status, response = public_info(f'{MS}/openapi/v1/models/{repo}')
        info = response['data'] if response else None
    if status == 404:
        return skip(model, repo, 'checkpoint_unavailable', http_status=status)
    if status in (401, 403) or info['gated'] is not False or info['private'] is not False:
        return skip(model, repo, 'gated_access_required', http_status=status)
    if repo == URGENT_REPO:
        assert info['sha'] == HF_REVISION, info['sha']
        files = {item['rfilename']: (item['size'], item['lfs']['sha256'],
                 f"{HF}/{repo}/resolve/{HF_REVISION}/{item['rfilename']}")
                 for item in info['siblings'] if item['rfilename'] in assets}
    else:
        status, listing = public_info(f'{MS}/api/v1/models/{repo}/repo/files?Recursive=true')
        if not listing:
            return skip(model, repo, 'checkpoint_unavailable', http_status=status)
        files = {item['Path']: (item['Size'], item['Sha256'],
                 f"{MS}/models/{repo}/resolve/{item['Revision']}/{item['Path']}")
                 for item in listing['Data']['Files'] if item['Path'] in assets}
    if set(files) != set(assets):
        return skip(model, repo, 'checkpoint_unavailable', missing=sorted(set(assets) - set(files)))
    total = sum(size for size, _, _ in files.values())
    print(model, 'required bytes:', total)
    if total > CAP:
        reason = 'hf_size_gt_3gb' if repo == URGENT_REPO else 'size_gt_3gb'
        return skip(model, repo, reason, size_bytes=total)
    for name, (size, digest, url) in files.items():
        assert size > 0 and digest == assets[name], (url, size, digest)
    return files


def provision(model, repo, assets):
    files = resolve(model, repo, assets)
    if files is None:
        return
    for name, (size, digest, url) in files.items():
        path = WEIGHTS / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            part = path.with_suffix(path.suffix + '.part')
            subprocess.run(['curl', '-fsSL', '--retry', '3', '--connect-timeout', '30',
                            '--max-filesize', str(size), '-C', '-', '-o', str(part), url], check=True)
            if part.stat().st_size != size or sha256(part) != digest:
                raise ValueError(f'{part}: size or SHA-256 mismatch for {url}')
            part.rename(path)
        assert path.stat().st_size == size, (path, size)
        print(url, size, digest)
    print(model, 'verified bytes:', verify_assets(assets))


for candidate in ('dnr_v3_scnet', 'dnr_v3_roformer'):
    skip(candidate, 'MVSEP DnR v3', 'no_verified_public_checkpoint',
         checked=['ModelScope: DnR/MVSEP', 'ZFTurbo/Music-Source-Separation-Training docs/pretrained_models.md',
                  'HuggingFace: DnR/dnr_v3/SCNet-DnR'],
         note='MSST lists BandIt Plus (DnR), not SCNet or RoFormer DnR v3')
for runner in (dnr_v3_runner, sr48k_runner, urgent26_runner):
    for model, (repo, assets) in runner.MODELS.items():
        provision(model, repo, assets)
PY
