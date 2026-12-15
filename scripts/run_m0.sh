#!/usr/bin/env bash
# Single-GPU Qwen2.5-7B-Instruct inference. No adapter, training, or web server.
set -euo pipefail
umask 077
RUN="${RUN:-/root/autodl-tmp/charls_run}"
BASE="$RUN/models/Qwen2.5-7B-Instruct"
REV=a09a35458c702b33eeacc393d103063234e8bc28
if [[ "$RUN" == /root/autodl-tmp/* && ! -d /root/autodl-tmp ]]; then
  echo "未找到 AutoDL 数据盘。请在 AutoDL 实例的 Linux 终端运行。" >&2
  exit 1
fi
mkdir -p "$BASE" "$RUN/logs" "$RUN/cache/hf"
export HF_HOME="$RUN/cache/hf" HF_HUB_DISABLE_TELEMETRY=1
echo "[1/4] 检查 PyTorch、GPU 和可用空间"
command -v curl >/dev/null
command -v sha256sum >/dev/null
python - "$BASE" <<'PY'
import shutil, sys
from pathlib import Path
import torch
if not torch.cuda.is_available():
    raise SystemExit("未检测到 CUDA。请确认实例为有卡模式，镜像已预装 GPU 版 PyTorch。")
free, total = torch.cuda.mem_get_info(0)
print("GPU:", torch.cuda.get_device_name(0), "PyTorch:", torch.__version__,
      "CUDA:", torch.version.cuda, "BF16:", torch.cuda.is_bf16_supported())
print(f"空闲显存 {free/2**30:.1f}/{total/2**30:.1f} GiB")
if free < 17 * 2**30:
    raise SystemExit("本脚本使用 16 位权重。请先释放 GPU 显存，再试一次。")
base = Path(sys.argv[1])
if (base / "adapter_config.json").exists():
    raise SystemExit("基座目录包含适配器。请设置干净的 RUN 路径。")
used = sum(p.stat().st_size for p in base.glob("model-0000?-of-00004.safetensors*")
           if p.is_file() and (p.suffix in {".safetensors", ".part"}))
disk = shutil.disk_usage(base).free
print(f"数据盘可用 {disk/2**30:.1f} GiB")
if disk < max(0, 15_250_000_000 - used) + 2 * 2**30:
    raise SystemExit("数据盘可用空间不足。首次运行建议预留至少 18 GiB。")
PY

echo "[2/4] 准备独立推理环境，复用镜像中的 PyTorch"
ENV_DIR="$RUN/m0-env"
if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  python -m venv --system-site-packages "$ENV_DIR"
fi
PY="$ENV_DIR/bin/python"
"$PY" -m pip install --disable-pip-version-check --no-cache-dir -q "transformers==4.57.1"
"$PY" -c 'import torch; from transformers import AutoTokenizer, AutoModelForCausalLM, Qwen2ForCausalLM; assert torch.cuda.is_available()'

echo "[3/4] 下载并校验 Qwen2.5-7B-Instruct，已有的正确文件会复用"
cd "$BASE"
verify() { printf '%s  %s\n' "$1" "$2" | sha256sum --check --status; }
while read -r hash name; do
  if [[ -f "$name" ]]; then
    if ! verify "$hash" "$name"; then
      echo "已有文件 $name 与本实验固定版本不符，已停止。请用新的 RUN 目录。" >&2
      exit 1
    fi
    echo "已校验 $name"
    continue
  fi
  part="$name.part"
  if [[ ! -f "$part" ]] || ! verify "$hash" "$part"; then
    echo "下载 $name"
    curl --fail --location --show-error --progress-bar --retry 4 --retry-delay 3 \
      --connect-timeout 20 --speed-time 90 --speed-limit 1024 --continue-at - \
      --output "$part" "https://www.modelscope.cn/models/Qwen/Qwen2.5-7B-Instruct/resolve/master/$name"
    if ! verify "$hash" "$part"; then
      echo "$name 校验失败。请检查来源并更换 RUN 目录，未加载模型。" >&2
      exit 1
    fi
  fi
  mv -- "$part" "$name"
done <<'MANIFEST'
7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c config.json
3a8f9087e486054c8a4a08dae2e5a3ba62e23da212b5b8c08bc42cb983c3459f generation_config.json
599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3 merges.txt
624bf7c47cd12468fdc16e38a47cf4f19e0415b859a223ba3c027eed2f0e1028 model.safetensors.index.json
c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539 tokenizer.json
5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583 tokenizer_config.json
ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910 vocab.json
a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7 model-00001-of-00004.safetensors
f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185 model-00002-of-00004.safetensors
8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5 model-00003-of-00004.safetensors
1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd model-00004-of-00004.safetensors
MANIFEST

echo "[4/4] 在 GPU 上加载基座并生成回答"
export HF_HUB_OFFLINE=1
"$PY" - "$BASE" "$REV" <<'PY'
import sys
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
base, revision = sys.argv[1:]
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
print("基座:", revision, "Transformers:", transformers.__version__, "精度:", dtype)
tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    base, dtype=dtype, local_files_only=True, use_safetensors=True
).to("cuda:0").eval()
prompt = "你是一名虚构的72岁退休教师，喜欢养花。请用第一人称、两句中文介绍你平常的早晨。"
messages = [{"role": "user", "content": prompt}]
batch = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                return_dict=True, return_tensors="pt").to("cuda:0")
params = GenerationConfig(max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id,
                          eos_token_id=model.generation_config.eos_token_id)
with torch.inference_mode():
    ids = model.generate(**batch, generation_config=params)
answer = tok.decode(ids[0, batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()
if not answer or model.device.type != "cuda":
    raise SystemExit("未获得有效 GPU 回答。")
print("问题：", prompt)
print("回答：", answer)
print(f"M0_OK | {model.device} | 峰值已分配显存 {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
PY
