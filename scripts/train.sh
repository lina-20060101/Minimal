#!/usr/bin/env bash
# Run from a Linux training environment. This does not start a paid instance.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
RUN="${RUN:-/root/autodl-tmp/charls_run}"
export HF_HOME="$RUN/cache/hf" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
BASE="$RUN/models/Qwen2.5-7B-Instruct"
case "${1:-}" in
  smoke)
    data="$PWD/autodl_starter/mock"
    out="${SMOKE_OUT:-$RUN/runs/smoke}"
    files=("$data/smoke.json")
    ;;
  full)
    data="$RUN/prepared"
    out="$RUN/runs/full_v1"
    files=("$data/train.json" "$data/dev.json")
    ;;
  *) echo "Usage: bash scripts/train.sh smoke|full" >&2; exit 2 ;;
esac
[[ ! -e "$out" ]] || { echo "Use a fresh RUN directory. Existing output: $out" >&2; exit 1; }
config="autodl_starter/configs/${1}_qlora.yaml"
limit=$(awk '/^cutoff_len:/{print $2}' "$config")
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Need CUDA + BF16"'
python autodl_starter/check_length.py --base "$BASE" --limit "$limit" "${files[@]}"
mkdir -p "$RUN/logs" "$RUN/runs"
log="$RUN/logs/${1}_$(date -u +%Y%m%dT%H%M%SZ)"
if [[ -f .bundle-revision ]]; then
  cat .bundle-revision > "$log.commit"
else
  git rev-parse HEAD > "$log.commit"
fi
python -m pip freeze > "$log.versions"
sha256sum "$config" "$data/dataset_info.json" "${files[@]}" > "$log.sha256"
llamafactory-cli train "$config" "model_name_or_path=$BASE" "dataset_dir=$data" "output_dir=$out" 2>&1 | tee "$log.txt"
test -s "$out/adapter_config.json" && test -s "$out/adapter_model.safetensors" || exit 1
sha256sum "$out/adapter_config.json" "$out/adapter_model.safetensors" >> "$log.sha256"
