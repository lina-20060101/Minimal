"""Proposed common interview, v0.1. Codes are raw response categories, not scale scores."""

import json

HEALTH = "Health_Status_and_Functioning"
DOMAINS = ("function", "mood", "social", "health", "pain")
ACTIVITIES = ["穿衣", "洗澡", "吃饭", "上下床", "上厕所", "控制大小便",
              "做家务", "做热饭", "买日用品", "打电话", "服药", "管钱"]
MOOD = ["小事使我烦恼", "我难以集中注意力", "我情绪低落", "我做什么都费力",
        "我对未来有希望", "我害怕", "我睡不安稳", "我很快乐", "我感到孤单", "我提不起劲"]
SOCIAL = ["和朋友交往", "棋牌或去社区活动室", "帮助不住在一起的亲友邻居",
          "参加体育、社交等俱乐部", "参与社区组织"]
QUESTIONS = {
    "function": ("因健康或记忆问题，做这些事情各有多大困难？不计预计不足三个月的困难。",
                 ACTIVITIES, ["没有困难", "有困难但能做", "需要帮助", "无法做"]),
    "mood": ("过去一周中，以下情况分别有几天？", MOOD,
             ["不到1天", "1至2天", "3至4天", "5至7天"]),
    "social": ("过去一个月，以下活动您分别参加过吗？", SOCIAL, ["没有", "有"]),
    "health": ("您觉得自己的健康状况怎么样？", ["健康"], ["很好", "好", "一般", "不好", "很不好"]),
    "pain": ("您是否经常因为疼痛而难受？", ["疼痛困扰"], ["完全没有", "有一点", "有一些", "比较多", "非常多"]),
}
ROLE = ("你是接受标准化访谈的老年受访者。按给定画像用第一人称作答，画像中未记录的经历不要编造。"
        "仅输出 JSON 对象，answers 为依题序排列的整数数组，reply 为对应的第一人称简答。")


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def source_columns(year):
    """Columns in interview order. Never pool waves by identical column name."""
    if year == 2018:
        fn = [10, 11, 12, 13, 14, 15, 16, 17, 18, 35, 20, 19]
        cognition, start, social, health, pain = "Cognition", 9, "da056", "da002", "da041_w4"
    elif year == 2020:
        fn = [1, 3, 5, 7, 9, 11, 12, 14, 16, 18, 20, 22]
        cognition, start, social, health, pain = HEALTH, 16, "da038", "da001", "da027"
    else:
        raise ValueError("Unsupported wave")
    return {
        "function": (HEALTH, [f"db{i:03d}" for i in fn]),
        "mood": (cognition, [f"dc{i:03d}" for i in range(start, start + 10)]),
        "social": (HEALTH, [f"{social}_s{i}" for i in range(1, 6)]),
        "health": (HEALTH, [health]),
        "pain": (HEALTH, [pain]),
    }


def classify(year, module, name):
    """Conservative initial screen. Pending fields still need substantive review."""
    if name.lower() in {"id", "householdid", "communityid"}:
        return "key"
    for domain, (table, keys) in source_columns(year).items():
        if table == module and name in keys:
            return "target_" + domain
    if module in {"Sample_Infor", "Weights", "Exit_Module"}:
        return "design"
    related = {2018: ("da002", "da041", "da042", "da043", "da056", "da057"),
               2020: ("da001", "da027", "da028", "da038", "da039")}
    if module == HEALTH and (name.startswith(related[year]) or
                             (name.startswith("db") and (year == 2020 or name >= "db010"))):
        return "quarantine"
    return "pending"


def valid(domain, values, *, missing=False):
    _, items, options = QUESTIONS[domain]
    low = 0 if domain == "social" else 1
    return (isinstance(values, list) and len(values) == len(items)
            and all((missing and x is None) or
                    (type(x) is int and low <= x < low + len(options)) for x in values))


def normalize(year, modules):
    """One person's joined source rows, raw numeric codes. Missing/NA reasons stay upstream."""
    out = {}
    for domain, (module, names) in source_columns(year).items():
        row = modules[module]
        values = []
        for i, name in enumerate(names, 1):
            value = row[name]
            if value is None or value in (997, 999) or (
                year == 2018 and domain == "mood" and value in (8, 9)
            ) or (domain == "function" and i == 10 and value == 5):
                values.append(None)
            elif type(value) is not int:
                raise ValueError(f"{year}/{module}/{name}: require integer or null")
            elif domain == "social":
                if value not in (0, i):
                    raise ValueError(f"{year}/{name}: unexpected multiple-choice code")
                values.append(int(value != 0))
            else:
                values.append(value)
        if not valid(domain, values, missing=True):
            raise ValueError(f"Invalid domain codes for {domain}")
        out[domain] = values
    return out


def prompt(domain):
    question, items, options = QUESTIONS[domain]
    low = 0 if domain == "social" else 1
    legend = "，".join(f"{i}={opt}" for i, opt in enumerate(options, low))
    return f"{ROLE}\n访谈员问：{question}\n题序：{'、'.join(items)}。选项：{legend}。"


def response(domain, values):
    if not valid(domain, values):
        raise ValueError("A training response requires a complete domain")
    _, items, options = QUESTIONS[domain]
    low = 0 if domain == "social" else 1
    choices = [options[x - low] for x in values]
    if domain == "mood":
        reply = "过去一周，" + "，".join(f"{a}{b}" for a, b in zip(items, choices))
    elif domain == "social":
        attended = [item for item, answer in zip(items, values) if answer]
        reply = "过去一个月我参加过" + "、".join(attended) if attended else "过去一个月这几项我都没参加"
    elif domain == "function":
        reply = "我在这些方面的情况是，" + "，".join(f"{a}{b}" for a, b in zip(items, choices))
    elif domain == "health":
        reply = "我觉得自己健康状况" + choices[0]
    else:
        reply = "我的疼痛困扰程度是" + choices[0]
    return dumps({"answers": values, "reply": reply + "。"})
