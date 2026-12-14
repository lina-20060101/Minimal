# 从 CHARLS 原始包到五域训练集

本页的 `private/` 是研究人员本机、仓库忽略的目录。正式研究把标识映射、训练文件、盲态画像和封存真值放在不同权限区。不要把整个目录上传到训练机。

## 一　盘点两个波次

在已有 pandas 的 Python 环境运行。这里的路径可换成获准存储中的实际路径。仅盘点 Stata 字典，程序不会导出任何受访者行。输出采用只新建模式，重做时换文件名。

```powershell
py -3.13 autodl_starter/inventory.py --archive D:/Downloads/CHARLS2018r.zip --wave 2018 --out private/fields_2018.csv
py -3.13 autodl_starter/inventory.py --archive D:/Downloads/CHARLS2020r.zip --wave 2020 --out private/fields_2020.csv
```

请保留原清单，另存审核版。建议阅读官方 [2018 年资料](https://charls.charlsdata.com/pages/data/2018-charls-wave4/en.html) 和 [2020 年资料](https://charls.charlsdata.com/pages/Data/2020-charls-wave5/en.html)。模块名省略 .dta，H 指 Health_Status_and_Functioning，C 指 Cognition。候选题序须与 [panel.py](../autodl_starter/panel.py) 一致。

| 领域 | 2018 | 2020 |
| --- | --- | --- |
| ADL | H 的 db010–db015 | H 的 db001、003、005、007、009、011 |
| IADL | H 的 db016、017、018、035、020、019 | H 的 db012、014、016、018、020、022 |
| CES-D-10 | C 的 dc009–dc018，保留无后缀列 | H 的 dc016–dc025 |
| 社会参与候选 | H 的 da056_s1 至 s5 | H 的 da038_s1 至 s5 |
| 自评健康 | H 的 da002 | H 的 da001 |
| 疼痛困扰 | H 的 da041_w4 | H 的 da027 |
| 疼痛部位，只隔离 | H 的 da042_s 系列 | H 的 da028_s 系列 |

**容易混淆的地方**

- 2018 年 `da027` 与疼痛无关。两波自评健康均从 1 到 5 由好到差。两波疼痛困扰均从 1 到 5 由无到多。部位多选、随访问法和跳题痕迹都不得进入画像。
- 日常功能的 1–4 表示从没有困难到不能做，打电话项的 5 表示不适用。CES-D 输入保留 1–4，计分时第 5 和第 8 项用 4 减原值，其他项用原值减 1。按波次先识别不知道、拒答和系统缺失。
- 社会活动两波清单不同，首版暂取前五个同义项目。源列第 i 项选中值是 i，未选是 0。先检查全卷是否实际作答、互斥“以上均无”及代理访谈，再转换为 0/1。程序只校验候选五列。统一活动范围、记忆期和表述后再锁定指标。
- 访谈文本为开发用改写。正式执行前，按获准问卷逐题校准并记录版本。区分真正未采、跳题、拒答、无此项目与数值零，另存缺失原因。

## 二　审核全量输入

1. 在清单的副本 `review_2018.csv` 中逐行审核。`key`、`design`、`target_*`、`quarantine` 强制隔离。`pending` 每一行都要填入 `allow` 或 `exclude`，并填写 `reason`。保留原始列名和源标签。
2. `quarantine` 是保守的初筛，例如将容易透露功能结局的辅助题整体隔离。逐模块复核漏拦和过宽的规则，修改时同步更新字典、测试和版本。审核同义题、他人代答、分支、变量派生、缺失模式、医疗隐私和截点后的信息。程序无法通过字段名判断所有泄漏。
3. 每个允许字段用 `模块.列名` 作为键，写入私有 `rules_2018.json`。分类值用经核准的文字释义，连续数值标明范围，分别列出缺失码。下例只演示结构，示例键不对应真实变量。

```json
{
  "Demo.age": {"min": 60, "max": 120, "missing": [997, 999]},
  "Demo.home": {"labels": {"1": "独居", "2": "与家人同住"}, "missing": [9]}
}
```

当前自动提取器支持按人或家庭唯一连接的数值型来源列。对于文本、日期、重复事件及跨波次历史，先补充脱敏规则、时间处理和连接测试，再纳入正式全量模型。不能以代码尚未支持为由直接认定这些信息无用。

## 三　先锁定队列和分组

私有 `manifest.csv` 每行一人一访视。保留字符串前导零。`source_id` 与 `source_household` 对应本波原始 ID 和 householdID，仅用于本地连接，不可带到模型侧。`case_id` 使用随机、不暴露身份的访视键。`person`、`household` 是跨波协调键。下表均为虚构值。

```csv
case_id,person,household,wave,split,source_id,source_household
v01,p1,h1,2018,train,I01,H01
v02,p2,h2,2018,dev,I02,H02
v03,p3,h3,2018,test,I03,H03
```

先核查年龄、本人作答、有效访视、本人和家庭跨波次关联。由数据管理员对连通分组按固定种子分配 train、dev、test 后落盘。程序审计已有分组，拒绝重复访视、同人或同户跨组。身份协调错误需要人工追溯。外部招募者使用独立键和 external 分区。

## 四　提取并制备

以下命令只在审核完成的本地研究环境执行。用本机的真实文件路径替换示例。`extract.py` 对照原始压缩包逐列检查审核表，按批准规则编码。`prepare.py` 仅从 `visible` 生成画像，模块原题只参与答案生成。每次建包用新目录，失败时不得使用部分文件。

```powershell
py -3.13 autodl_starter/extract.py --archive D:/Downloads/CHARLS2018r.zip --wave 2018 --fields private/review_2018.csv --rules private/rules_2018.json --manifest private/manifest.csv --out private/records_2018.jsonl
py -3.13 autodl_starter/prepare.py --wave 2018 --fields private/review_2018.csv --manifest private/manifest.csv --records private/records_2018.jsonl --out private/pack-01
```

| 产物 | 允许用途 |
| --- | --- |
| `READY.json` | 检查完成标志、字段数、各域可用样本及分组摘要。只向数据管理员开放 |
| `prepared/train.json`、`dev.json`、`dataset_info.json` | 仅训练和开发环境可用。缺项模块不展开为训练样本 |
| `blind/dev.jsonl`、`blind/test.jsonl` | 对应阶段的模拟输入。每人不论缺项都询问全部五域 |
| `sealed/dev.jsonl`、`sealed/test.jsonl` | 独立评估区。禁止提供给推理、记忆和平台节点 |

数据管理员抽检至少一批开发样本，检查实际读取字段与审核清单的一致性、缺失原因、反向计分、标签泄漏和上下文长度。记录归档数据版本、规则哈希、分组种子、源列数、接入数、各原因隔离数和访视人数。文件分目录不提供操作系统级隔离。

## 五　外部真人数据

在安全环境中使用 `prepare.py --external`，波次参数代表所对齐的问卷版本。由独立数据管理员提供含 `case_id`、`visible`、`answers` 的本地 JSONL 和 external 分组。`visible` 需覆盖同一审核表的允许键，真实未采用 null。`answers` 的 function、mood、social、health、pain 长度分别为 12、10、5、1、1。`--external` 只生成盲态和封存文件，无训练文件。协调资料看不到的结局不能反填进画像。

这套数据格式只适合已核准的同口径任务。前瞻访视应另设显式时间审计，不能用 2020 当期非结局字段冒充 2018 已知历史。
