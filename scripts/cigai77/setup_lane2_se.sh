#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=2 PYTHONDONTWRITEBYTECODE=1 PIP_REQUIRE_VIRTUALENV=true
export PIP_INDEX_URL=https://pypi.org/simple PIP_DISABLE_PIP_VERSION_CHECK=1
unset ALL_PROXY all_proxy PIP_BREAK_SYSTEM_PACKAGES
export TMPDIR="$PWD/weights/lane2/tmp" XDG_CACHE_HOME="$PWD/weights/lane2/cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" third_party/lane2 outputs/denoised/live

python3 - <<'PY'
import json
from pathlib import Path

registry = Path('outputs/denoised/live/skipped_models_lane2.jsonl')
skips = [
    dict(model_id='sam_audio_base', source='facebook/sam-audio-base', reason='gated_access_required'),
    dict(model_id='anyenhance_360m_selfcritic', source='modelscope:amphion/anyenhance (360M self-critic v2)', reason='missing_official_inference_code'),
    dict(model_id='flowsep', source='zenodo:Audio-AGI/FlowSep', reason='external_size_gt_3gb', size_gb=3.84),
]
existing = [json.loads(line) for line in registry.read_text().splitlines()] if registry.exists() else []
with registry.open('a', encoding='utf-8') as stream:
    for row in skips:
        matches = [previous for previous in existing if previous['model_id'] == row['model_id']]
        if matches and matches != [row]:
            raise ValueError(f'Conflicting registry rows in {registry}: {matches}')
        if not matches:
            print(json.dumps(row), file=stream)
PY

setup_env() {
    local envdir=$1
    shift
    python3 -m venv --system-site-packages "$envdir"
    "$envdir/bin/python" -m pip install --no-deps --no-build-isolation --no-compile \
        einops==0.8.1 librosa==0.10.2.post1 soxr==0.4.0 lazy-loader==0.4 msgpack==1.1.0 "$@"
    "$envdir/bin/python" - <<'PY'
import sys
from pathlib import Path
import torch, torchaudio, torchvision, triton

for package in (torch, torchaudio, torchvision, triton):
    assert not Path(package.__file__).is_relative_to(sys.prefix), package.__file__
assert torch.__version__.split('+')[0] == torchaudio.__version__.split('+')[0] == '2.11.0'
assert triton.__version__.split('+')[0] == '3.6.0'
assert torch.cuda.is_available() and 'ZW-M890P' in torch.cuda.get_device_name(0)
assert torch.cuda.device_count() == 1
print(sys.prefix, torch.__version__, torchaudio.__version__, torchvision.__version__, triton.__version__, torch.cuda.get_device_name(0))
PY
}

setup_env .venv-se pytest==8.3.5 pluggy==1.5.0 clearvoice==0.1.2 rotary-embedding-torch==0.8.3 \
    python_speech_features==0.6 pydub==0.25.1 yamlargparse==1.31.1 torchinfo==1.8.0 \
    addict==2.4.0 simplejson==3.20.1 sortedcontainers==2.4.0 \
    espnet==202511 torch-complex==0.4.4 typeguard==4.4.4 &
se_pid=$!
setup_env .venv-anyenhance beartype==0.18.5 json5==0.9.25 memory-efficient-attention-pytorch==0.1.6 \
    descript-audio-codec==1.0.0 descript-audiotools==0.7.2 argbind==0.3.9 docstring-parser==0.16 \
    pyloudnorm==0.1.1 julius==0.2.7 ffmpy==0.5.0 pystoi==0.4.1 torch-stoi==0.2.3 \
    flatten-dict==0.4.2 markdown2==2.5.3 randomname==0.2.1 fire==0.7.0 \
    matplotlib==3.9.4 cycler==0.12.1 kiwisolver==1.4.8 contourpy==1.3.1 fonttools==4.56.0 \
    tensorboard==2.19.0 tensorboard-data-server==0.7.2 absl-py==2.2.2 markdown==3.7 werkzeug==3.1.3 &
any_pid=$!
wait "$se_pid"
wait "$any_pid"

any_repo=third_party/lane2/AnyEnhance-v1
any_rev=0d30ed40a8dfa3748efb2f80fab540ebb7d98343
if [[ ! -d "$any_repo/.git" ]]; then
    git clone --sparse --filter=blob:none --no-checkout https://github.com/viewfinder-annn/AnyEnhance-v1.git "$any_repo"
    git -C "$any_repo" sparse-checkout set anyenhance config
    git -C "$any_repo" checkout --detach "$any_rev"
fi
[[ $(git -C "$any_repo" rev-parse HEAD) == "$any_rev" ]]

.venv-se/bin/python - <<'PY'
import hashlib
import shutil
import subprocess
import tarfile
from pathlib import Path

import requests
from huggingface_hub import HfApi

root = Path('weights/lane2')

def verify(path, digest):
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != digest:
        raise ValueError(f'{path}: SHA256 {actual}, expected {digest}')
    print(path, path.stat().st_size, actual, flush=True)

def fetch(name, url, digest):
    path = root / name
    if not path.exists():
        part = path.with_suffix(path.suffix + '.part')
        subprocess.run(['curl', '-fsSL', '--retry', '3', '--connect-timeout', '30',
                        '--max-time', '1200', url, '-o', str(part)], check=True)
        verify(part, digest)
        part.rename(path)
    else:
        verify(path, digest)
    return path

ms = 'https://www.modelscope.cn/models'
fetch('mossformer2.pt', f'{ms}/alibabasglab/MossFormer2_SE_48K/resolve/213390e37e6674bce1a314b2c8a24ec3a1a750a6/last_best_checkpoint.pt',
      '03692b9f773bbd6bb43b9c5a41f96b1e28affd66e13796b7bec66ad3d8b227c6')
zip_url = f'{ms}/iic/speech_zipenhancer_ans_multiloss_16k_base/resolve/bed374bb53e4a5ffc62093676bab408a56b0db48'
fetch('pytorch_model.bin', f'{zip_url}/pytorch_model.bin', 'b18896915e27a821585584221d0c0820f35e12145315ae3f1e73ccd5a68d195f')
fetch('configuration.json', f'{zip_url}/configuration.json', '877861f930f597b479887685556b33724a9c1c87e4a135207253f9bdc8e717a7')
fetch('dac.pth', f'{ms}/amphion/anyenhance/resolve/a083b4266190171095da4cab4ef664f427fead2a/dac/weights.pth',
      'a88eed82a7024ccc1facdb1e605c4c2f99281c8118c22c9895ffa846d8fb61aa')
epoch = 'epoch-83-step-200000-loss-4.4187'
archive = fetch('anyenhance_v1_45m.tar', f'https://aishell-jiaofu.oss-cn-hangzhou.aliyuncs.com/ccf2025/aatc_track1/baseline/{epoch}.tar',
                'e4758a15ca5159714a81542cd14377d2c43e74eb2b8dc05e7f559ae7c9b04e05')
model = root / 'model.pt'
if not model.exists():
    with tarfile.open(archive) as bundle, bundle.extractfile(f'{epoch}/model.pt') as source, model.open('xb') as output:
        shutil.copyfileobj(source, output)
verify(model, 'ec262582c53cd32d22b0913896fd70e7c88334b235f67069f6162bb5d436a0b4')

repo = 'kohei0209/tfgridnet_urgent25'
revision = 'daad000927daa131e7692376a71c8144bcbfa6f8'
directory = 'exp/enh_train_enh_tfgridnet_dm_raw'
files = {'config.yaml': '9591c84a91349834fb7a31a021fa4d0858b46c001c6aa7ab096f0ee502684a61',
         'valid.loss.ave_5best.pth': '8350b6f84bb5de01646b7cebe9d19d5b1fc4318cd85c31d242caccc2442d276e'}
if not all((root / name).exists() for name in files):
    response = requests.get(f'https://www.modelscope.cn/api/v1/models/{repo}/repo/files?Recursive=true', timeout=30)
    if response.status_code != 404:
        response.raise_for_status()
        raise RuntimeError(f'{repo}: ModelScope now available; verify mirror before using HF')
    info = HfApi().repo_info(repo, revision=revision, files_metadata=True)
    sizes = {item.rfilename: item.size for item in info.siblings}
    total = sum(sizes[f'{directory}/{name}'] for name in files)
    assert 0 < total <= 3_000_000_000, (repo, total)
    print('HF required bytes:', total)
for name, digest in files.items():
    fetch(name, f'https://huggingface.co/{repo}/resolve/{revision}/{directory}/{name}', digest)
PY
