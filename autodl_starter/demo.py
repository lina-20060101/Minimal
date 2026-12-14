"""Generate fictitious cases to exercise the public pipeline. No CHARLS records."""

import argparse
import csv
from pathlib import Path

from panel import DOMAINS, HEALTH, dumps, source_columns
from prepare import build

FIXTURE = {"function": [1, 2, 1, 1, 1, 1, 2, 1, 2, 1, 1, 1],
           "mood": [1, 1, 2, 1, 3, 1, 2, 4, 1, 1],
           "social": [1, 0, 0, 1, 0], "health": [3], "pain": [4]}


def fake_modules(year):
    modules = {}
    for domain, (table, names) in source_columns(year).items():
        raw = [x * i for i, x in enumerate(FIXTURE[domain], 1)] if domain == "social" else FIXTURE[domain]
        modules.setdefault(table, {}).update(zip(names, raw))
    return modules


def demo(root):
    root.mkdir(parents=True, exist_ok=False)
    fields, manifest, records = [root / p for p in ("fields.csv", "manifest.csv", "records.jsonl")]
    with fields.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["wave", "module", "column", "source_label", "screen", "decision", "reason"])
        writer.writerow([2018, "Demo", "age", "年龄", "pending", "allow", "fictional"])
        writer.writerow([2018, "Demo", "home", "居住", "pending", "allow", "fictional"])
        for d, (module, names) in source_columns(2018).items():
            for k in names:
                writer.writerow([2018, module, k, "", "target_" + d, "", ""])
    with manifest.open("w", newline="", encoding="utf-8") as m, records.open("w", encoding="utf-8") as r:
        writer = csv.writer(m)
        writer.writerow(["case_id", "person", "household", "wave", "split"])
        for i, split in enumerate(("train", "train", "dev", "test", "test")):
            writer.writerow([f"demo{i}", f"p{i}", f"hh{i}", 2018, split])
            modules = fake_modules(2018)
            modules[HEALTH]["da041_w4"] = i + 1
            r.write(dumps({"case_id": f"demo{i}", "visible": {"Demo.age": 65 + i,
                           "Demo.home": "独居" if i % 2 else "与家人同住"}, "modules": modules}) + "\n")
    audit = build(records, manifest, fields, 2018, root / "pack")
    # Independent, hand-coded outputs for the score test only. No inference.
    with (root / "fake_outputs.jsonl").open("x", encoding="utf-8") as f:
        for i in (3, 4):
            for arm in ("charls-base", "charls-full"):
                for domain in DOMAINS:
                    values = FIXTURE[domain]
                    if domain == "pain" and i == 4:
                        values = [] if arm == "charls-full" else [5]
                    f.write(dumps({"case_id": f"demo{i}", "condition": arm, "domain": domain,
                                   "answers": values}) + "\n")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(dumps(demo(parser.parse_args().out)))
