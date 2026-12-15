# M0 跑通后，先做一次 10 步微调和接口联调

适用条件是同一台 AutoDL 实例已经通过 `run_m0.sh`，终端显示过 `M0_OK`。以下步骤只使用两位虚构人物的十条示例，不要放入真人数据。暂时无须运行 n8n 或安装 vLLM。

## 一　单文件运行

把 `run_qlora.sh` 上传到 AutoDL 的 `/root/autodl-tmp`。若只有源代码，可在 Git 仓库根目录执行 `python autodl_starter/package_smoke.py run_qlora.sh` 来生成单文件。已有 Git 仓库的远程机器也可直接从项目根目录执行 `bash scripts/first_qlora.sh`，后面的 verify、serve 和 probe 参数相同。

在 JupyterLab 的 Terminal 执行以下命令。一张空闲显卡即可，先停止占用同一张卡的其他训练或推理进程。

```bash
cd /root/autodl-tmp
nvidia-smi
df -h /root/autodl-tmp
bash run_qlora.sh
```

默认目录为 `/root/autodl-tmp/charls_run`。脚本校验 M0 的 11 个文件后，根据镜像的 PyTorch 选择训练环境。它会安装 [LLaMA-Factory 0.9.4](https://pypi.org/project/llamafactory/0.9.4/)、Transformers 4.57.1、PEFT 0.17.1、bitsandbytes 0.46.1 等。需要能从实例访问 Python 包索引。原来的 `m0-env` 和基座文件保持不变。

- 镜像的 PyTorch 达到 2.4 时，使用 `qlora-env` 复用镜像的 PyTorch，建议留出至少 5 GiB。
- 镜像的 PyTorch 低于 2.4 时，例如 `2.3.0+cu121`，旧脚本会因版本冲突出现 `ResolutionImpossible`。[训练框架要求 PyTorch ≥ 2.4](https://raw.githubusercontent.com/hiyouga/LlamaFactory/v0.9.4/pyproject.toml)。修正版在 `qlora-torch271-env` 中独立安装 PyTorch 2.7.1、torchvision 0.22.1、torchaudio 2.7.1 和相应的 CUDA 运行库。首次建议留出 16 GiB，原先安装失败的目录可以保留。
- 使用修正版单文件时上传 `run_qlora_fix.sh`，运行 `bash /root/autodl-tmp/run_qlora_fix.sh`。后续执行 verify、serve 和 probe 时也用同一文件名。开头显示镜像的 2.3.0 是正常现象，训练时以 `TRAIN_TORCH_OK` 后的版本为准。

| 终端标志 | 它说明什么 |
| --- | --- |
| `TRAIN_TORCH_OK` | 训练环境已能访问 GPU 和 BF16 |
| `NF4_OK` | GPU 可以执行当前 4 位量化操作 |
| `10/10` | 训练循环执行到第 10 步，仍需等待保存和复查 |
| `ADAPTER_RELOAD_OK` | 独立进程加载保存的适配器，固定输入下的下一个词得分发生变化 |
| `QLORA_SMOKE_OK` | 步数、损失、适配器配置、保存与重载检查通过 |

配置见 [smoke_qlora.yaml](../autodl_starter/configs/smoke_qlora.yaml)。脚本使用 4-bit NF4、BF16、rank 16、alpha 16、学习率 1e-4、batch 1 和 1,024 token 上限。训练只优化 LoRA，保留 M0。重载检查使用同一 BF16 基座，在相同输入下开关适配器。它检查适配器是否产生作用，无法说明有效性提高。

通过后检查以下两个文件。

```bash
ls -lh /root/autodl-tmp/charls_run/runs/smoke/adapter_{config.json,model.safetensors}
```

已有试训结果时再次执行只验证，不覆盖或继续训练。失败的临时运行保存在 `runs/smoke-build-*`，训练日志保存在 `logs`。如果安装失败，先核查 Python、PyTorch 三件套版本和包索引。未通过 GPU 或数据盘检查时不应继续。不要把个人凭据或含真实样本的日志发到公开仓库。

## 二　用两个终端测试模型接口

第一个终端开启本地串行测试服务。保持该窗口运行，直到出现 `SMOKE_API_READY`。

```bash
bash /root/autodl-tmp/run_qlora.sh serve
```

第二个终端发起两次虚构请求。

```bash
bash /root/autodl-tmp/run_qlora.sh probe
```

`charls-base` 和 `charls-smoke` 应分别显示 `route=ok`。`pain_format=True` 仅表示本次输出的选项符合格式。若为 False，说明接口可达但需检查模型的回答结构。两者都成功也只表明模型侧可用，老师的工作流仍需另行联调。

本服务只用于虚构数据联调，不写入长期记忆。仅支持回环地址、非流式文本、温度 0、最多 512 个生成 token。测试后在第一个窗口按 Ctrl+C 释放显存，并按需在 AutoDL 控制台关机。若改用 [正式 vLLM 服务](run.md)，先停用该测试服务以免端口和显存冲突。

## 三　向老师索取可运行的最小示例

如果实验室已经部署平台，可以申请个人测试权限和负责联调的同学联系方式。若需要自行部署，请申请经许可的仓库及版本，或去除凭据、固定样例、历史执行记录的 n8n 工作流、引用的子工作流、依赖列表与空数据库结构。请确认所用的软件版本和代码共享范围。参考 [n8n 导出说明](https://docs.n8n.io/workflows/export-import/)。

优先拿到一个能复现的完整例子。请老师提供一位虚构老人的画像 JSON、人格与 CCD 输入、记忆初始状态、一段标准场景、老年人角色的模型请求和平台返回。确认从哪一节点切换模型，如何隔离记忆，如何导出结果。另请提供 2–3 条脱敏或虚构的微调样例、构造规则及训练波次，明确哪些信息属于训练监督，哪些只在运行时进入画像。确认实际数据使用权限，不需要老师的账号密码、数据库备份、个人密钥或原始受访者记录。

## 四　拿到工作流后怎么接

1. 在测试副本中先按团队原配置跑通一位虚构老人，记录原工作流的输入和返回格式。从执行路径识别最终生成老年人回答的节点。平台若调用的是 Ollama 原生接口、工具调用或流式接口，先按团队给的样例适配，不能只替换地址。
2. 和平台管理员确定网络位置。n8n 与模型进程共用网络命名空间时可用 `http://127.0.0.1:8000`。若 n8n 原生运行在 Windows，本机 PowerShell 可用下方隧道。Docker 和实验室服务器要使用它们自己的可达私网或经授权的隧道。不要把模型端口直接开放到公网。
3. 在 [HTTP Request 节点](https://docs.n8n.io/integrations/builtin/core-nodes/n8n-nodes-base.httprequest/) 使用 POST，URL 以 `/v1/chat/completions` 结尾。若使用自动补路径的 OpenAI 兼容客户端，Base URL 只填到 `/v1`。下方例子用于测试 HTTP Request。在真实工作流中保留原先拼装好的角色、CCD、记忆和访谈消息，只切换老年人节点的模型名。
4. 读取 `choices[0].message.content`，还原成平台下一节点所要求的结构。若当前节点是 n8n 的 Chat Model 子节点，需要保留其接口类型或在外侧增加格式转换。访谈员、评分器和其他角色不随之切换。
5. 用同一虚构人物和问题运行两遍。第一次选 `charls-base`，第二次选 `charls-smoke`，分别从同一初始记忆创建独立会话。记录实际模型名、工作流版本和返回，确认第一个条件不会污染第二个。核查老师平台确实处理了这两次请求。正式模型另用 `charls-full`，此试训服务明确拒绝该别名。

```powershell
ssh -N -L 127.0.0.1:8000:127.0.0.1:8000 -p 实例SSH端口 root@实例SSH主机
```

```json
{
  "model": "charls-smoke",
  "messages": [
    {"role": "system", "content": "你扮演一位虚构的72岁退休教师，喜欢养花。"},
    {"role": "user", "content": "请用第一人称说说你平常的早晨。"}
  ],
  "temperature": 0,
  "max_tokens": 128,
  "stream": false
}
```

## 五　正式微调前确认任务

先向老师确认原论文训练语料的构造方式、本人画像如何注入、是否支持逐角色更换模型，再锁定真实任务。正式训练重新从 M0 出发。按人和家庭跨波次隔离数据，屏蔽当前五域实测结局、相关派生字段和能暴露答案的记忆。外部验证样本不能参与训练或调参。只有完成真实平台联调与独立真人评价后，才能报告相应结果。
