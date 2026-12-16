#!/usr/bin/env bash
# Responses, labels and activations of Qwen2.5-1.5B-Instruct base + slight / mild / severe, one model per GPU
#   MODELS=/path/to/models bash scripts/collect_qwen.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="${MODELS:-$ROOT/models}"
FAM=Qwen2.5-1.5B-Instruct
export HF_HOME="${HF_HOME:-/LLM/hf_cache}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$ROOT/logs/directions/$FAM"
cd "$ROOT/src"
run() { "$ROOT/.venv/bin/python" collect.py --model "$1" --tag "$2" --family $FAM --device "cuda:$3" \
          > "$ROOT/logs/directions/$FAM/collect_$2.log" 2>&1; }
run Qwen/Qwen2.5-1.5B-Instruct base 0 &
run "$MODELS/$FAM/slight" slight 1 &
run "$MODELS/$FAM/mild" mild 2 &
run "$MODELS/$FAM/severe" severe 3 &
wait
echo done
