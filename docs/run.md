# VS Code 与 AutoDL 运行手册

先用 README 中的本机虚构验证。需要训练时再租显卡。以下为 Linux 单卡示例，需 CUDA 版 PyTorch 和支持 BF16 的显卡。24 GB 可作为短输入试跑起点，正式全量画像所需显存与耗时须实测。检查数据使用、外部访谈许可和算力环境范围后，再决定真实训练放在哪里。

## 首次开机，只跑 M0 基座

先跑一次虚构中文问答，确认原始 Qwen2.5-7B-Instruct 可用。此步不需要训练集、适配器、vLLM 或 Elder-Sim。可以在 AutoDL 的 JupyterLab 中打开 `autodl-tmp` 文件夹，上传单个 [run_m0.sh](../scripts/run_m0.sh) 文件，打开 Terminal 运行以下命令。

```bash
bash /root/autodl-tmp/run_m0.sh
```

如果已克隆本仓库，在仓库根目录运行 `bash scripts/run_m0.sh` 即可。脚本复用镜像中的 CUDA PyTorch，建立独立的 `m0-env`，从魔搭下载并按 [Qwen 固定版本](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) 校验 11 个推理文件。首次请预留至少 18 GiB 数据盘空间。普通下载中断后可重新运行同一命令。若提示校验失败，先检查来源和版本。

出现中文回答和 `M0_OK` 表示单次 GPU 推理已完成，进程随即退出并释放显存。该结果无法验证真人一致性。实例仍需在控制台关机。后续正式准备训练时保留同一路径下的模型文件，按第 2 节建立训练环境即可。已用本脚本校验完整的模型可以跳过该节的 snapshot_download 代码块，仍需记录权重哈希。

## 1　连接到实例

VS Code 安装 Remote - SSH。按 Ctrl+Shift+P，选择 `Remote-SSH: Add New SSH Host`，输入 AutoDL 控制台生成的 SSH 命令。连接后选择 Linux，在**远程终端**执行。每次新开终端都重设 RUN，并进入仓库目录。

```bash
nvidia-smi
df -h /root/autodl-tmp
export RUN=/root/autodl-tmp/charls_run
umask 077
mkdir -p "$RUN"/{models,logs,tools,cache,runs}
git clone https://github.com/lina-20060101/Minimal.git "$RUN/repo"
cd "$RUN/repo"
git rev-parse HEAD
python -m unittest discover -s tests -v
```

在无 pandas 环境会跳过 Stata 归档测试。数据准备环境已用 pandas 3.0.2 试过虚构 Stata 档。拉取研究版本后记录提交哈希，正式运行时固定该提交。

## 2　一次性准备训练环境

已通过 M0 的实例可直接按 [首次微调](first-qlora.md) 在原机器上运行。如果镜像只有 PyTorch 2.3，修正版会建立独立的 `$RUN/qlora-torch271-env`。后续训练可使用 `source "$RUN/qlora-torch271-env/bin/activate"`，跳过下方手动安装和重复下载。正式运行前仍需保留版本和权重校验记录。

建议选 Python 3.11 的 CUDA PyTorch 镜像。使用 [LLaMA-Factory v0.9.4](https://github.com/hiyouga/LlamaFactory/releases/tag/v0.9.4)，保留独立环境。使用新建模型目录，避免混入其他版本文件。

```bash
python -m venv --system-site-packages "$RUN/train-env"
source "$RUN/train-env/bin/activate"
export HF_HOME="$RUN/cache/hf"
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())'
git clone --depth 1 --branch v0.9.4 https://github.com/hiyouga/LlamaFactory.git "$RUN/tools/LlamaFactory"
python -m pip install -e "$RUN/tools/LlamaFactory" "bitsandbytes==0.46.1"
python -m pip check
git -C "$RUN/tools/LlamaFactory" rev-parse HEAD > "$RUN/logs/llamafactory.commit"
python - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-7B-Instruct",
                  revision="a09a35458c702b33eeacc393d103063234e8bc28",
                  local_dir=os.environ["RUN"] + "/models/Qwen2.5-7B-Instruct")
PY
sha256sum "$RUN"/models/Qwen2.5-7B-Instruct/*.safetensors > "$RUN/logs/base.sha256"
```

若 PyTorch 检测结果不是两项 True，或依赖冲突，先修正镜像和驱动。脚本不会自动租卡、安装驱动或改变机器权限。

## 3　只跑 10 步虚构数据

如果已经用 `run_m0.sh` 跑通 M0，建议使用 [单文件试训与联调步骤](first-qlora.md)，可直接跳过上面的训练环境安装。以下手动方式适用于已配置好 LLaMA-Factory 的环境，两种方式选一种即可。

```bash
cd "$RUN/repo"
bash scripts/train.sh smoke
ls -lh "$RUN"/runs/smoke/adapter_*
```

检查步数、loss 是否为有限值、adapter_config.json 和 adapter_model.safetensors 是否生成。训练脚本会对提示和回复做长度预检，已有输出目录会停止。试跑通过后，先按第 5 步用 smoke 模式核对服务。测试完按 Ctrl+C 停止服务，释放显存。

## 4　准备正式训练包

按 [数据准备说明](data.md) 在项目获准存储上完成审核。验证 READY.json，复查若干开发样本和所有字段屏蔽规则。确认算力环境获准后，仅将 `prepared` 子目录中的三个训练开发文件放到 `$RUN/prepared`，不得上传封存答案、标识、原始压缩包和留出数据。开发文件也含真实信息，必须按研究数据管理。

```bash
export RUN=/root/autodl-tmp/charls_run
cd "$RUN/repo"
source "$RUN/train-env/bin/activate"
sha256sum -c "$RUN/logs/base.sha256"
bash scripts/train.sh full
```

若 4,096 tokens 放不下，检查超限分布。在开发集上评估更长上下文或经过审计的分模块读取，统一调整训练、服务及工作流的有效上限。当前脚本检测到超长会退出，未实现自动分段。不能直接截去后面字段再声称完整输入。用开发结果锁定方案并记录完整环境。每次正式重跑使用新目录以保留前次版本。

## 5　切换到推理环境

以下为首次准备。独立环境可减少训练与 vLLM 的依赖冲突。根据 [vLLM GPU 安装说明](https://docs.vllm.ai/en/v0.32.0/getting_started/installation/gpu/) 检查驱动兼容性。

```bash
deactivate
python -m venv "$RUN/serve-env"
source "$RUN/serve-env/bin/activate"
python -m pip install uv
uv pip install "vllm==0.32.0" --torch-backend=auto
python -m pip freeze > "$RUN/logs/serve.versions"
bash scripts/serve.sh smoke
```

在第二个远程终端检查服务。

```bash
export RUN=/root/autodl-tmp/charls_run
cd "$RUN/repo"
curl -fsS http://127.0.0.1:8000/v1/models
python autodl_starter/bridge.py probe --adapter charls-smoke
```

`route=ok` 表示路由连通，`pain_format=True` 表示该次返回格式有效。正式训练完成后，停止测试服务，在推理环境执行 `bash scripts/serve.sh full`，第二个终端改用 `python autodl_starter/bridge.py probe --adapter charls-full`。服务用 [静态 LoRA 别名](https://docs.vllm.ai/en/v0.32.0/features/lora/) 同时提供基座和一个适配器。

Windows 上本机 n8n 可另开 PowerShell，使用控制台中的真实主机和端口替换下面两处示例。保持隧道窗口打开，模型服务仅绑定回环地址。

```powershell
ssh -N -L 8000:127.0.0.1:8000 -p SSH端口 root@实例主机
```

## 6　接入、盲评与封存

在获准的模拟环境中先对开发集执行。下面路径假设当前位于仓库根目录且只挂载了本阶段获准文件。导出不会自动发请求。

```bash
python autodl_starter/bridge.py export --blind private/blind/dev.jsonl --run dev01 --out private/requests-dev01.jsonl
python autodl_starter/check_length.py --base "$RUN/models/Qwen2.5-7B-Instruct" --limit 4096 private/requests-dev01.jsonl
```

按 [Elder-Sim 接入说明](elder-sim.md) 让授权工作流读取任务，加入 CCD 和记忆后再对最终实际请求做同一长度检查。保存每轮的工作流版本、读入字段、模型别名、回答、失败与时间。锁定原始输出和解析规则，记录文件摘要。将符合约定的 generated.jsonl 交给评估者。以下命令只在独立评估环境执行。

```bash
python autodl_starter/score.py --truth private/sealed/dev.jsonl --generated private/generated.jsonl --condition charls-base --condition charls-full
```

开发阶段完成后冻结模型、题本、指标和运行参数，再对 test 及外部批次分别运行。每批使用全新目录和 run 值。释放实例前按项目规定将获准留存的结果备份到研究存储，确认停止计费。
