#!/usr/bin/env bash
# AutoDL, single GPU. Only the two synthetic profiles shipped in mock/smoke.json.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export RUN="${RUN:-/root/autodl-tmp/charls_run}"
BASE="$RUN/models/Qwen2.5-7B-Instruct"
OUT="$RUN/runs/smoke"
VENV="$RUN/qlora-env"
export HF_HOME="$RUN/cache/hf" HF_HUB_DISABLE_TELEMETRY=1 GRADIO_ANALYTICS_ENABLED=False
export WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false
mode="${1:-train}"
if [[ "$mode" == probe ]]; then
  exec python autodl_starter/bridge.py probe --adapter charls-smoke
fi
if [[ "$mode" != train && "$mode" != serve && "$mode" != verify ]]; then
  echo "Usage: bash run_qlora.sh [train|verify|serve|probe]" >&2
  exit 2
fi
[[ -f "$BASE/config.json" && ! -e "$BASE/adapter_config.json" ]] || {
  echo "找不到独立的 M0 基座。先核对 $BASE" >&2
  exit 1
}
if [[ "$mode" != train || -e "$OUT" ]]; then
  [[ -x "$VENV/bin/python" && -s "$OUT/adapter_model.safetensors" ]] || {
    echo "请先完成试训。已有文件会保留，程序不会覆盖。" >&2
    exit 1
  }
  if [[ "$mode" == train ]]; then
    echo "已有试训结果，复查保存的适配器，跳过再训练。"
    mode=verify
  fi
  exec "$VENV/bin/python" autodl_starter/smoke_backend.py "$BASE" "$OUT" "$mode"
fi
mkdir -p "$RUN"/{runs,logs,cache,tmp}
export TMPDIR="$RUN/tmp"
echo "[1/4] 检查 M0 权重、CUDA、BF16 和磁盘，不会重新下载基座。"
(
  manifest="$PWD/scripts/run_m0.sh"
  cd "$BASE"
  sed -n "/^done <<'MANIFEST'$/,/^MANIFEST$/p" "$manifest" | sed '1d;$d' | sha256sum -c -
)
work=$(mktemp -d "$RUN/runs/smoke-build-XXXXXXXX")
python - "$RUN" "$work/torch.txt" <<'PY'
import shutil, sys, torch
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
if sys.version_info < (3, 11) or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("需要 Python 3.11+ 和可用的 BF16 GPU。请在原来运行 M0 的有卡实例中执行。")
free = shutil.disk_usage(sys.argv[1]).free / 2**30
print("Torch", torch.__version__, "CUDA", torch.version.cuda, "GPU", torch.cuda.get_device_name(0))
print(f"数据盘剩余 {free:.1f} GiB，空闲显存 {torch.cuda.mem_get_info()[0]/2**30:.1f} GiB")
if free < 5:
    raise SystemExit("建议先为新环境和检查点留出至少 5 GiB 空间。")
pins = ["torch==" + version("torch")]
for name in ("torchvision", "torchaudio"):
    try:
        pins.append(f"{name}=={version(name)}")
    except PackageNotFoundError:
        pass
Path(sys.argv[2]).write_text("\n".join(pins) + "\n", encoding="utf-8")
PY

echo "[2/4] 创建独立环境并安装训练依赖，保留原有的 m0-env。"
if [[ ! -x "$VENV/bin/python" ]]; then
  python -m venv --system-site-packages "$VENV"
fi
source "$VENV/bin/activate"
python -m pip install --disable-pip-version-check --no-cache-dir -c "$work/torch.txt" \
  "llamafactory==0.9.4" "transformers==4.57.1" "peft==0.17.1" "accelerate==1.11.0" \
  "bitsandbytes==0.46.1" "datasets==4.0.0" "trl==0.24.0" "huggingface-hub==0.36.0"
python - <<'PY'
import torch, bitsandbytes as bnb
from transformers import Qwen2ForCausalLM
from peft import PeftModel
q, state = bnb.functional.quantize_4bit(torch.randn(1024, device="cuda", dtype=torch.bfloat16),
                                      quant_type="nf4")
torch.cuda.synchronize()
print("NF4_OK", bnb.__version__)
PY

echo "[3/4] 启动 10 步 QLoRA，只用两位虚构人物的五域访谈。"
export SMOKE_OUT="$work/adapter"
bash scripts/train.sh smoke
echo "[4/4] 重新加载并检查 10 步记录、适配器和输出变化。"
python autodl_starter/smoke_backend.py "$BASE" "$SMOKE_OUT" check
if [[ -e "$OUT" ]]; then
  echo "目标已存在，检查结果保留在 $SMOKE_OUT" >&2
  exit 1
fi
mv -T --no-clobber -- "$SMOKE_OUT" "$OUT"
[[ ! -d "$SMOKE_OUT" ]]
echo "QLORA_SMOKE_OK | $OUT"
