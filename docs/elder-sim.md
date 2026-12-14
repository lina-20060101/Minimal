# Elder-Sim 怎么引用，怎么接入

## 写在论文里

老师论文的公开稿为 Wang J, Yang Z, Zhu X, et al. *Elder-Sim: A Psychometrically Validated Platform for Personality-Stable Elderly Digital Twins*. medRxiv. 2026. Preprint. [doi:10.64898/2026.03.25.26349036](https://doi.org/10.64898/2026.03.25.26349036)。

[下载 BibTeX](../references.bib) 后可在 Zotero 中导入。亦可在 Zotero 用 DOI 添加条目。[arXiv 版本](https://arxiv.org/abs/2604.16343) 与上述预印本是同一项研究，通常引用一个版本即可。投稿前核对作者指定版本和是否已有正式刊本。

**尚在开发时可写**

> 本研究参考 Wang 等（2026）提出的 Elder-Sim 角色、认知概念化与记忆框架，拟将以 CHARLS 资料微调的语言模型接入老年人角色，并在标准化访谈中评价模拟回答与对应受访者独立测量的一致性。

**实际使用原平台后可写**

> 本研究使用 Wang 等（2026）开发的 Elder-Sim 平台。我们将老年人角色的推理后端配置为 Qwen2.5-7B-Instruct，比较启用与关闭 CHARLS 领域适配器的两种条件。两组采用相同的画像、访谈脚本和记忆策略。模拟完成后，独立评估者将冻结的输出与对应真人的实测作答进行配对。

第二段仅在确实完成所述步骤后使用。方法中另报工作流版本或文件哈希、角色和场景改动、微调数据来源、模型快照及验证队列。自行实现时用“参考 Elder-Sim 框架独立实现”，并说明差异。原文的人格稳定性证据不等于本研究的真人配对证据。

## 向老师索取什么

[公开稿数据可用性说明](https://www.medrxiv.org/content/10.64898/2026.03.25.26349036v1) 中的平台地址仍显示 `[repository URL]`。本仓库没有打包老师的 n8n 工作流或训练集，也没有确认原平台存在可直接安装的 Python 包。

可以直接发给老师以下文字。

> 老师您好，我准备在同一个 7B 基座上重新做全量 CHARLS 角色微调，然后接入 Elder-Sim 的老年人角色，比较有无适配器时与真人访谈的五域一致性。方便提供允许本课题使用的代码仓库和版本号，或者去掉凭据、真人数据和历史执行记录的 n8n 工作流 JSON 吗？希望一并确认老年人角色提示词、CCD 和记忆字段格式、模型调用示例、会话重置方式，以及您希望引用的论文版本和代码使用范围。谢谢老师！

收到文件后先在获准的测试环境查看节点、外部请求和数据保留设置。按团队许可保管工作流，保留原版和修改清单。无需索取老师的账号、API 密钥或原始受访者资料。

## 如何连接

[原论文](https://www.medrxiv.org/content/10.64898/2026.03.25.26349036v1.full) 描述了 n8n 编排与本地模型服务。论文给出的平台默认推理模型为 14B，LoRA 训练母模型为 7B。本项目两组均在同一 7B 服务上调用，7B 适配器只能配套匹配的母模型。

1. 在 AutoDL 启动 [vLLM 服务](run.md)。`charls-base` 指固定基座，`charls-full` 指同一基座和全量适配器。`charls-smoke` 仅用于虚构样例。
2. 在工作流副本里定位老年人生成节点，保持其他角色、流程、CCD、提示模板和记忆策略固定。先用虚构病例检查工作流能否访问服务。n8n 在本机时可用 SSH 隧道，容器中的回环地址属于容器自身。
3. 将 `bridge.py export` 的每行 JSON 作为一个独立任务。`case_id`、`condition`、`domain`、`memory_key` 只用于后台。将 `body.messages` 中的标准访谈放到角色输入，由平台按核准模板合入提示与允许的记忆。仅将最终模型请求体发送给 vLLM。每个条件从相同初始状态开始，域之间隔离记忆，避免前一域输出成为后一域输入。
4. 按 [n8n HTTP Request 节点说明](https://docs.n8n.io/integrations/builtin/core-nodes/n8n-nodes-base.httprequest/) 配置 POST，地址为 `http://127.0.0.1:8000/v1/chat/completions`。选择 JSON 请求体。若上游已经合成 `body`，用表达式 `{{ $json.body }}`。将条件映射到 `body.model`，保持 `temperature=0`、`max_tokens=512` 和 `stream=false`。导出的 JSONL 是本项目数据约定，不能直接作为 n8n 工作流导入。
5. 从 `choices[0].message.content` 严格解析 JSON。保存原始响应、实际模型名、返回状态和解析失败原因。保留第一人称回答供一致性抽查。选项越界、缺项、拒答或解析失败不得挑选重跑，输出 `answers: null`。按原任务的后台键合并，一次正式访谈每个条件每域一条记录。

评分输入的虚构示例如下。单题也用数组。

```json
{"case_id":"example01","condition":"charls-full","domain":"pain","answers":[3]}
```

**验收要求**　用同一虚构画像测试基座和适配器。核对服务返回模型名、工作流执行记录、会话隔离、截断、未泄漏实测答案，以及失败记录有无留存。未实测的人格特征和信念保留未知。直接调用 vLLM 只能验证服务，确认原平台的真实执行轨迹后才可以报告已接入 Elder-Sim。
