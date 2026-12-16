#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
qwen=/mnt/storage/ysl/project/qwen
runtime="$PWD/runs/lane3/omni"
mkdir -p "$runtime/tmp"
for name in omni.sh _common.sh gateway.py; do
    [[ -e "$runtime/$name" ]] || ln -s "$qwen/$name" "$runtime/$name"
    [[ "$runtime/$name" -ef "$qwen/$name" ]]
done
export MODEL_PATH=/mnt/storage/ysl/models/Qwen3-Omni-30B-A3B-Instruct
export GATEWAY_PORT=8001 RUN_SUBDIR=run-denoise-omni HOST=127.0.0.1 ENGINE_HOST=127.0.0.1
export PYTHON_BIN=/usr/local/bin/python3 GATEWAY_PYTHON=/usr/local/bin/python3 OMNI_BIN=''
export CUDA_VISIBLE_DEVICES=6,7 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$runtime/tmp" XDG_CACHE_HOME="$runtime/cache" HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export SGLANG_WARMUP_TIMEOUT=900 HGGC_EMBEDDED_COPY_THRESHOLD=0x10000
detect_gpu_count() {
    local devices=(/dev/alixpu_ppu[0-9]*)
    [[ -c /dev/alixpu_ppu6 && -c /dev/alixpu_ppu7 ]] || return 1
    echo "${#devices[@]}"
}
export -f detect_gpu_count
setsid --fork --wait bash "$runtime/omni.sh" start -g 6,7 -p 30000 --concurrency 1 \
    -e '--mm-attention-backend fa3 --mem-fraction-static 0.75 --max-running-requests 1 --cuda-graph-max-bs-decode 1' </dev/null
for instance in gateway gpu6 gpu7; do
    echo "$instance PID=$(head -1 "$runtime/$RUN_SUBDIR/omni_$instance.pid")"
done
deadline=$((SECONDS + SGLANG_WARMUP_TIMEOUT))
while (( SECONDS < deadline )); do
    for instance in gateway gpu6 gpu7; do
        if ! kill -0 "$(head -1 "$runtime/$RUN_SUBDIR/omni_$instance.pid")" 2>/dev/null; then
            tail -60 "$runtime/logs/omni_$instance"*.log >&2
            exit 1
        fi
    done
    if result=$(curl --noproxy '*' --max-time 5 -fs "http://127.0.0.1:$GATEWAY_PORT/ready") &&
        "$PYTHON_BIN" -c 'import json, sys
data = json.load(sys.stdin)
sys.exit({item["gpu"] for item in data["instances"] if item["healthy"] and not item["draining"] and item["limit"] == 1} != {6,7})' <<<"$result"; then
        echo "GET /ready HTTP 200 $result"
        exit 0
    fi
    sleep 3
done
echo "Timed out waiting for GPU 6,7; inspect $runtime/logs" >&2
exit 1
