# Minimal · CHARLS 老年人数字孪生实验

**研究问题**　当一位老年人的五组访谈答案都被隐藏时，使用其余合格资料构建的孪生体，能否在标准访谈中给出与本人一致的回答？需要采集多少信息才能维持这种一致性？

先用全量合格资料微调一个共享老年人角色模型，在 Elder-Sim 中检验与独立真人的一致性。五个领域通过预设标准后，再在开发集删减变量并重新微调。旧的单一生活质量分数和旧字段组合不参与选模。

**进度**　当前为研究原型。已提供字段盘点、审核后提取、五域训练样本、QLoRA 配置、vLLM 接口和描述性评分。公开样例全部虚构。未在本版本上完成真实数据训练、Elder-Sim 联调或外部验证。仓库不包含原平台代码。

| 从哪里开始 | 内容 |
| --- | --- |
| [模型设计与研究判据](docs/protocol.md) | 训练任务、对照组、真人盲评与变量缩减顺序 |
| [CHARLS 数据准备](docs/data.md) | 波次字段、审核表、分组清单、两级数据隔离 |
| [VS Code 和 AutoDL 操作手册](docs/run.md) | 固定模型、10 步试跑、正式训练和部署 |
| [M0 跑通后的首次 QLoRA 微调](docs/first-qlora.md) | 先用虚构样例训练，复查适配器，测试两个模型接口 |
| [Elder-Sim 引用与接入](docs/elder-sim.md) | 论文写法、所需文件、n8n 接口及验收 |
| [文献记录](references.bib) | 可直接导入文献管理器的 BibTeX |

## 先在本机跑一次虚构实验

在 Windows 的 VS Code 终端打开仓库根目录。以下命令不需要显卡或模型下载。Python 3.10 以上可运行，Stata 测试额外使用 pandas。Linux 将 `py -3.13` 换成 `python`。

```powershell
py -3.13 -m unittest discover -s tests -v
py -3.13 autodl_starter/demo.py --out private/demo-01
py -3.13 autodl_starter/bridge.py export --blind private/demo-01/pack/blind/test.jsonl --run example-01 --out private/demo-01/packets.jsonl
py -3.13 autodl_starter/score.py --truth private/demo-01/pack/sealed/test.jsonl --generated private/demo-01/fake_outputs.jsonl --condition charls-base --condition charls-full
```

预期生成 10 条训练样例、5 条开发样例，以及 2 位虚构受访者 × 5 域 × 2 条件共 20 个待发送请求。程序故意在一组模拟输出里留一次疼痛无效回答，验证评分分母。所有示例数值只用于检查代码。再次运行请用新目录。

## 模型如何进入平台

```text
训练家庭的合格画像 + 经过编码核对的真实分项作答
                     ↓  五域联合遮蔽后做 SFT
固定 Qwen2.5-7B-Instruct + 一份共享 QLoRA 适配器
                     ↓  vLLM 本地服务
Elder-Sim 老年人节点 ── charls-base / charls-full
                     ↓  相同画像、题本、场景和记忆规则
冻结访谈回答 → 由独立评估者关联真人答案 → 五域分别评价
```

**公开仓库边界**　仅发布代码、配置、文档和虚构样例。真实数据包、字段清单、个人与家庭映射、画像、问答、实测结局、平台工作流、运行日志、模型参数及凭据均留在获准的研究环境。`.gitignore` 是误提交防护，不能替代存储权限。提交前检查 `git diff --cached`。不要将研究数据粘贴到公开 Issue。
