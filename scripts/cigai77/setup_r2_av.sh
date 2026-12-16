#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=2 PYTHONDONTWRITEBYTECODE=1 PIP_REQUIRE_VIRTUALENV=true
export TMPDIR="$PWD/weights/r2_av/tmp" XDG_CACHE_HOME="$PWD/weights/r2_av/cache"
export PIP_INDEX_URL=https://pypi.org/simple PIP_DISABLE_PIP_VERSION_CHECK=1
unset ALL_PROXY all_proxy PIP_BREAK_SYSTEM_PACKAGES PIP_TARGET PIP_PREFIX PIP_USER
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" third_party/r2_av outputs/denoised/bench_v2
python3 -m venv --system-site-packages .venv-r2-av
py=.venv-r2-av/bin/python

"$py" -u - <<'PY'
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests

root = Path('weights/r2_av')
cap = 3_000_000_000
registry = Path('outputs/denoised/bench_v2/skipped_models_r2b.jsonl')
skipped = [
    dict(model_id='sam_audio_base', source='facebook/sam-audio-base', reason='gated_access_required'),
    dict(model_id='sam_audio_large', source='facebook/sam-audio-large', reason='gated_access_required'),
    dict(model_id='omnisep', source='Exgc/OmniSep + ImageBind huge', reason='required_size_gt_3gb',
         size_bytes=121292493 + 4803584173),
    dict(model_id='audiosep', source='niobures/AudioSep (audo PyTorch + CLAP)', reason='hf_size_gt_3gb',
         size_bytes=1264844076 + 2352471003 + 1356917),
]
existing = [json.loads(line) for line in registry.read_text().splitlines()] if registry.exists() else []
with registry.open('a', encoding='utf-8') as stream:
    for record in skipped:
        matches = [row for row in existing if row['model_id'] == record['model_id']]
        if matches and matches != [record]:
            raise ValueError(f'{registry}: conflicting rows {matches}')
        if not matches:
            print(json.dumps(record), file=stream)

ms = 'https://www.modelscope.cn'
hf = 'https://huggingface.co'
roberta = 'FacebookAI/roberta-base'
assets = {
    'N5': [
        ('ms', 'Flysheep128/laion_clap', '9226fc868537fa4881c07c2c9560ab43c0829e27',
         'music_audioset_epoch_15_esc_90.14.pt', 'clap.pt', 2352471003,
         'fae3e9c087f2909c28a09dc31c8dfcdacbc42ba44c70e972b58c1bd1caf6dedd'),
        ('ms', roberta, '5c9ced86a752092a5c1803fa4a29bdf90d184b9e', 'config.json', 'roberta/config.json', 481,
         'ef0185e2aae6e06c5f105a285006952c340e20c7dbf43c86ec82601b13fc45e9'),
        ('ms', roberta, '5c9ced86a752092a5c1803fa4a29bdf90d184b9e', 'vocab.json', 'roberta/vocab.json', 898823,
         '9e7f63c2d15d666b52e21d250d2e513b87c9b713cfa6987a82ed89e5e6e50655'),
        ('ms', roberta, '5c9ced86a752092a5c1803fa4a29bdf90d184b9e', 'merges.txt', 'roberta/merges.txt', 456318,
         '1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'),
        ('hf', 'niobures/CLAPSep', '12047dfc4f2d2fbf6832de71237cc18d337e9179',
         'models/CLAPSep (AisakaMikoto)/model/best_model.ckpt', 'clapsep.ckpt', 177818986,
         '6fcc8dbcd7174af86266cf16b4105eced0802352762f81dbfefdce29af3dba04'),
    ],
    'N6': [('hf', 'ZBang/USEF-Laura-TSE', '16ec8de5119b41f93c808c787f8a17fc08381cc7',
            'usef_front_end.pth', 'usef_front_end.pth', 195261270,
            '54299a8571ea11dfa282f3985814d3dbd855583cd0c2de1f133d138cfb4bdf69')],
    'N7': [('ms', 'alibabasglab/AV_MossFormer2_TSE_16K', '4fd6816503698eef504abedf549fa4dd7d9a1b2c',
            'last_best_checkpoint.pt', 'av_mossformer2.pt', 734561014,
            '0e60209aab0b31c38deea4ab116100acbbf3a07db8bc559f796f118da1a767d5'),
           ('ms', 'iic/ClearerVoice-Studio', '7e6cb762149855b8e2304612b536290ebeeaf18c',
            'sfd_face.pth', 'sfd_face.pth', 89844381,
            'd54a87c2b7543b64729c9a25eafd188da15fd3f6e02f0ecec76ae1b30d86c491')],
    'ASD': [('github', 'Junhua-Liao/Light-ASD', 'ed38c232de5efe0261dbd68627c0ade7cdfe14eb',
             'weight/finetuning_TalkSet.model', 'light_asd.model', 4175289,
             'efc375833887eefa9d209dc92810e18519b04c3c73ea35a549f2a7f40b7d94d5')],
}


def preflight(host, repo, revision, name, size, digest):
    if host == 'ms':
        listing = requests.get(f'{ms}/api/v1/models/{repo}/repo/files', timeout=30,
                               params={'Recursive': 'true', 'Revision': revision})
        listing.raise_for_status()
        entry, = [item for item in listing.json()['Data']['Files'] if item['Path'] == name]
        if (entry['Size'], entry['Sha256']) != (size, digest):
            raise ValueError(f'{repo}: unexpected metadata {entry}')
        return f'{ms}/models/{repo}/resolve/{revision}/{name}'
    search = requests.get(f'{ms}/openapi/v1/models', params={'search': repo.split('/')[1]}, timeout=30)
    search.raise_for_status()
    if search.json()['data']['total_count']:
        raise RuntimeError(f'Check new ModelScope results first: {search.json()}')
    if host == 'github':
        url = f'https://raw.githubusercontent.com/{repo}/{revision}/{name}'
        response = requests.head(url, timeout=30)
        response.raise_for_status()
        if int(response.headers['Content-Length']) != size:
            raise ValueError(f'{url}: expected {size} bytes')
        return url
    response = requests.get(f'{hf}/api/models/{repo}/revision/{revision}?blobs=true', timeout=30)
    response.raise_for_status()
    info = response.json()
    if info['gated'] is not False or info['private'] or info['sha'] != revision:
        raise ValueError(f'Not public or wrong revision: {repo}@{revision}')
    entry, = [item for item in info['siblings'] if item['rfilename'] == name]
    if (entry['size'], entry['lfs']['sha256']) != (size, digest):
        raise ValueError(f'{repo}: unexpected metadata {entry}')
    return f'{hf}/{repo}/resolve/{revision}/{quote(name)}'


def download_hf(url, path, size):
    block = 4 * 1024 * 1024

    def read_range(start):
        end = min(start + block, size) - 1
        data = subprocess.check_output([
            'curl', '--http1.1', '-fsSL', '--retry', '3', '--retry-all-errors', '--max-time', '180',
            '--range', f'{start}-{end}', '--max-filesize', str(end - start + 1), url,
        ])
        if len(data) != end - start + 1:
            raise ValueError(f'{path}: short range {start}-{end}: {len(data)} bytes')
        return data

    with path.open('ab') as stream, ThreadPoolExecutor(max_workers=8) as workers:
        for data in workers.map(read_range, range(stream.tell(), size, block)):
            stream.write(data)


for model, entries in assets.items():
    total = sum(entry[-2] for entry in entries)
    print(model, 'required bytes:', total)
    if total > cap:
        raise ValueError(f'{model}: {total} exceeds {cap}')
    for host, repo, revision, name, local, size, digest in entries:
        path = root / local
        path.parent.mkdir(exist_ok=True)
        candidate = path if path.exists() else path.with_suffix(path.suffix + '.part')
        if not path.exists():
            url = preflight(host, repo, revision, name, size, digest)
            print(repo, name, size, flush=True)
            if host == 'hf':
                download_hf(url, candidate, size)
            else:
                subprocess.run(['curl', '-fsSL', '--retry', '3', '--connect-timeout', '30', '--max-time', '1800',
                                '--max-filesize', str(size), url, '-o', str(candidate)], check=True)
        with candidate.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if candidate.stat().st_size != size or actual != digest:
            raise ValueError(f'{candidate}: {candidate.stat().st_size} bytes, SHA256={actual}, expected {size}, {digest}')
        if candidate != path:
            candidate.rename(path)
        print(path, size, actual)
PY

source_files() {
    local repo=$1 revision=$2 dest=third_party/r2_av/${1##*/}
    shift 2
    if [[ ! -d "$dest/.git" ]]; then
        git clone --filter=blob:none --no-checkout --depth=1 "https://github.com/$repo.git" "$dest"
    fi
    if [[ $(git -C "$dest" rev-parse HEAD) != "$revision" ]]; then
        git -C "$dest" fetch --filter=blob:none --depth=1 origin "$revision"
    fi
    git -C "$dest" checkout "$revision" -- "$@"
}
source_files Aisaka0v0/CLAPSep bcc768e2064a9bf5a21c0ed0fa23e99fd0cc9aa4 model experiments/CLAPSep_base/config.json LICENSE
source_files ZBang/USEF-Laura-TSE 1bc97512d01df07b3b8a967c5a0405990db68c70 usef_laura_tse configs/front_end.yaml LICENSE
source_files Junhua-Liao/Light-ASD ed38c232de5efe0261dbd68627c0ade7cdfe14eb model/Model.py model/Classifier.py model/Encoder.py loss.py LICENSE

"$py" -m pip install --no-deps --no-build-isolation --no-compile \
    pytest==8.3.5 pluggy==1.5.0 clearvoice==0.1.2 rotary-embedding-torch==0.8.3 \
    python_speech_features==0.6 yamlargparse==1.31.1 einops==0.8.1 opencv-python-headless==4.10.0.84 \
    librosa==0.10.2.post1 soxr==0.4.0 lazy-loader==0.4 msgpack==1.1.0 torchlibrosa==0.1.0 \
    pydub==0.25.1 laion-clap==1.1.7 h5py==3.13.0

"$py" - <<'PY'
"""Expose only HTSAT; upstream package initialization fetches three unrelated tokenizers."""
from importlib.metadata import distribution
from pathlib import Path

source = distribution('laion-clap').locate_file('laion_clap/clap_module')
target = Path('third_party/r2_av/htsat/laion_clap/clap_module')
target.mkdir(parents=True, exist_ok=True)
for package in (target.parent, target):
    (package / '__init__.py').touch()
for filename in ('htsat.py', 'feature_fusion.py', 'utils.py', 'model_configs/HTSAT-base.json'):
    link = target / Path(filename).name
    if not link.is_symlink():
        link.symlink_to(source / filename)
    assert link.samefile(source / filename), link
PY

for gpu in 2 3; do
    CUDA_VISIBLE_DEVICES=$gpu "$py" - <<'PY'
import sys
from pathlib import Path
import cv2, torch, torchaudio, torchvision, triton
from clearvoice.models.av_mossformer2_tse.faceDetector.s3fd import S3FDNet

for package in (torch, torchaudio, torchvision, triton):
    assert not Path(package.__file__).is_relative_to(sys.prefix), package.__file__
assert torch.__version__.split('+')[0] == torchaudio.__version__.split('+')[0] == '2.11.0'
assert torchvision.__version__.split('+')[0] == '0.26.0' and triton.__version__.split('+')[0] == '3.6.0'
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
assert 'ZW-M890P' in torch.cuda.get_device_name(0)
detector = S3FDNet(device='cuda:0').cuda().eval()
detector.load_state_dict(torch.load('weights/r2_av/sfd_face.pth', map_location='cpu', weights_only=True))
print(sys.prefix, cv2.__version__, torch.__version__, torchaudio.__version__, torchvision.__version__,
      triton.__version__, torch.cuda.get_device_name(0), 'S3FD loaded')
PY
done
