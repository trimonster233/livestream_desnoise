#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
unset ALL_PROXY all_proxy
venv="$PWD/.venv-sep"
mkdir -p "$venv/tmp"
export TMPDIR="$venv/tmp" XDG_CACHE_HOME="$venv/cache"
python3 -m venv --system-site-packages "$venv"
python="$venv/bin/python"
verify_ppu() {
    "$python" - <<'PY'
import importlib.metadata as metadata
from pathlib import Path
import sys
import torch

assert torch.cuda.is_available() and 'ZW-M890P' in torch.cuda.get_device_name(0), torch.__file__
assert torch.cuda.device_count() == 1, torch.cuda.device_count()
for package in ('torch', 'torchaudio', 'torchvision', 'triton'):
    dist = metadata.distribution(package)
    assert not Path(dist.locate_file('')).is_relative_to(sys.prefix), dist.locate_file('')
    print(package, dist.version, dist.locate_file(''))
print(torch.cuda.get_device_name(0), torch.__file__)
PY
}
verify_ppu
"$python" -m pip install --index-url https://pypi.org/simple --no-deps --only-binary=:all: --no-cache-dir \
    einops==0.8.1 rotary-embedding-torch==0.3.5 beartype==0.19.0 \
    librosa==0.11.0 lazy-loader==0.4 soxr==0.5.0.post1 joblib==1.4.2 \
    onnxruntime==1.22.1 pytest==8.4.2 pluggy==1.6.0
verify_ppu

checkout() {
    local directory="third_party/lane1/$1" repo="$2" revision="$3"
    if [[ ! -e "$directory" ]]; then
        git init -q "$directory"
        git -C "$directory" fetch --depth 1 "https://github.com/$repo.git" "$revision"
        git -C "$directory" checkout -q --detach FETCH_HEAD
    fi
    test "$(git -C "$directory" rev-parse HEAD)" = "$revision"
}
checkout msst ZFTurbo/Music-Source-Separation-Training 629c103b1344de50521bf86881f96a1a1ee14098
checkout bs-mamba2-infer openmirlab/bs-mamba2-infer 9937e2fd1d2af6e830eec7dba1427d98eb8a90a4

"$python" - <<'PY'
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError
from src.denoise.runners.roformer_runner import BS, MS_MIRROR, RELEASES, WEIGHTS, fetch_asset


def scope_files(repo):
    try:
        with urlopen(f"https://modelscope.cn/api/v1/models/{repo}/repo/files?Recursive=true", timeout=30) as response:
            files = json.load(response)["Data"]["Files"]
    except HTTPError as error:
        if error.code != 404:
            raise
        print(f"ModelScope: {repo} not found (404)")
        return {}
    return {item["Sha256"]: f"https://modelscope.cn/models/{repo}/resolve/master/{item['Path']}" for item in files}


def skipped(source, reason, **details):
    log = Path("outputs/denoised/live/skipped_models_lane1.jsonl")
    log.parent.mkdir(parents=True, exist_ok=True)
    record = json.dumps(dict(model_id=BS, source=source, reason=reason, **details))
    print(record)
    if not log.exists() or record not in log.read_text().splitlines():
        with log.open("a") as stream:
            stream.write(record + "\n")


def fetch_sw():
    original = "jarredou/BS-ROFO-SW-Fixed"
    mirror = "lainlives/audio-separator-models"
    revision = "3b39120409f3c2d50e9cc4c391f4169131e9d643"
    assets = {
        "BS-Roformer-SW.ckpt": "24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e",
        "BS-Roformer-SW.yaml": "b558996f1e25eb48798bd6502505a5de94c4f966d6edfb1a0420f06cc40b501a",
    }
    scope = scope_files(original) | scope_files(mirror)
    api = HfApi(endpoint="https://huggingface.co", token=False)
    if assets["BS-Roformer-SW.ckpt"] not in scope:
        try:
            info = api.repo_info(original, files_metadata=True)
        except RepositoryNotFoundError as error:
            if error.response.status_code in (401, 403):
                skipped(original, "gated_access_required", http_status=error.response.status_code)
            elif error.response.status_code != 404:
                raise
            else:
                print(f"{original} not found (404)")
        else:
            if info.gated:
                skipped(original, "gated_access_required")
    needed = [name for name, digest in assets.items() if digest not in scope and not (WEIGHTS / name).exists()]
    if needed:
        try:
            info = api.repo_info(mirror, revision=revision, files_metadata=True)
        except RepositoryNotFoundError as error:
            if error.response.status_code in (401, 403):
                skipped(mirror, "gated_access_required", http_status=error.response.status_code)
            raise
        if info.gated:
            skipped(mirror, "gated_access_required")
            raise RuntimeError(f"No ungated mirror for {BS}")
        sizes = {item.rfilename: item.size for item in info.siblings}
        total = sum(sizes[name] for name in needed)
        print(f"{mirror}: required HF bytes={total}")
        if total > 3_000_000_000:
            skipped(mirror, "hf_size_gt_3gb", size_gb=total / 1e9)
            raise RuntimeError(f"No verified under-cap mirror for {BS}")
    for name, digest in assets.items():
        fetch_asset(name, scope.get(digest, f"https://huggingface.co/{mirror}/resolve/{revision}/{name}"), digest)


fetch_asset("big_beta6.yaml", f"{MS_MIRROR}/roformers/config_melbandroformer_big_beta6.yaml",
            "14334637d4520bb4934df0815768a32845c9c1c5a1150429d1151e71864d6f24")
fetch_asset("big_beta6.ckpt", f"{MS_MIRROR}/roformers/melband_roformer_big_beta6.ckpt",
            "f51cbb94b4ed5c36cb36fd2024236a8af3ed6886567981702ad6f094b2c6c820")
fetch_asset("UVR-MDX-NET-Inst_HQ_3.onnx", f"{MS_MIRROR}/mdx-net/UVR-MDX-NET-Inst_HQ_3.onnx",
            "317554b07fe1ea5279a77f2b1520a41ea4b93432560c4ffd08792c30fddf9adc")
scope_files("EuiYeonKim/BSMamba2")
scope_files("openmirlab/bs-mamba2-infer")
scope = scope_files("ZFTurbo/Music-Source-Separation-Training") | scope_files("ZFTurbo/SCNet-XL-IHF")
for local, remote, digest in (
    ("scnet_xl.yaml", "config_musdb18_scnet_xl_more_wide_v5.yaml", "54ddcb8aeeae85c8d0e148741e7d87b0fbd38bd21cffa5d59ba124fe1e672f40"),
    ("scnet_xl.ckpt", "model_scnet_ep_36_sdr_10.0891.ckpt", "ac25975f0f5704f3d1a3c3c251505b7a0f417a22eafe82773440ee4f7e14b74f"),
):
    fetch_asset(local, scope.get(digest, f"{RELEASES}/v1.0.15/{remote}"), digest)
fetch_sw()
PY
