#!/usr/bin/env bash
set -euo pipefail
umask 077
RUN="${RUN:-/root/autodl-tmp/charls_run}"
BASE="$RUN/models/Qwen2.5-7B-Instruct"
case "${1:-}" in
  smoke) alias_name=charls-smoke; adapter="$RUN/runs/smoke" ;;
  full) alias_name=charls-full; adapter="$RUN/runs/full_v1" ;;
  *) echo "Usage: bash scripts/serve.sh smoke|full" >&2; exit 2 ;;
esac
test -s "$adapter/adapter_config.json"
test -s "$adapter/adapter_model.safetensors"
export HF_HOME="$RUN/cache/hf" HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
exec vllm serve "$BASE" --served-model-name charls-base \
  --enable-lora --max-lora-rank 16 --lora-modules "$alias_name=$adapter" \
  --max-model-len 4096 --generation-config vllm --host 127.0.0.1 --port 8000
