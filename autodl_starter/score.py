"""Descriptive five-domain agreement on frozen pairs. No model or external service."""

import argparse
from pathlib import Path
from statistics import mean

from panel import DOMAINS, dumps, valid
from prepare import read_jsonl

MAX_ERROR = dict(function=3, mood=30, social=1, health=4, pain=4)


def cesd(values):
    return sum(4 - x if i in (4, 7) else x - 1 for i, x in enumerate(values))


def loss(domain, truth, pred):
    if not valid(domain, pred):
        return MAX_ERROR[domain]
    if domain == "mood":
        return abs(cesd(truth) - cesd(pred))
    if domain == "social":
        return int(any(truth) != any(pred))
    if domain == "function":
        errors = [abs(x - y) for x, y in zip(truth, pred)]
        return (mean(errors[:6]) + mean(errors[6:])) / 2
    return abs(truth[0] - pred[0])


def score(truth_file, generated_file, arms):
    truth, outputs = {}, {}
    if not arms or len(arms) != len(set(arms)):
        raise ValueError("Specify distinct conditions")
    for row in read_jsonl(truth_file):
        case = row["case_id"]
        if not case or case in truth or set(row["answers"]) != set(DOMAINS):
            raise ValueError("Invalid case or missing truth domain")
        if not all(valid(d, row["answers"][d], missing=True) for d in DOMAINS):
            raise ValueError("Unexpected truth codes")
        truth[case] = row["answers"]
    if not truth:
        raise ValueError("No truth cases")
    for row in read_jsonl(generated_file):
        key = (row["case_id"], row["condition"], row["domain"])
        if key in outputs or key[0] not in truth or key[1] not in arms or key[2] not in DOMAINS:
            raise ValueError("Unexpected or duplicate model output")
        outputs[key] = row.get("answers")
    report = {}
    for domain in DOMAINS:
        eligible = {k: v[domain] for k, v in truth.items() if None not in v[domain]}
        part = report[domain] = {"n": len(eligible), "n_truth_incomplete": len(truth) - len(eligible),
                                 "conditions": {}}
        for arm in arms:
            pairs = [(t, outputs.get((k, arm, domain))) for k, t in eligible.items()]
            losses = [loss(domain, t, p) for t, p in pairs]
            item = part["conditions"][arm] = {
                "n_invalid_or_missing": sum(not valid(domain, p) for _, p in pairs),
                "mean_loss": mean(losses) if losses else None,
            }
            if domain in ("social", "pain", "health"):
                item["agreement"] = losses.count(0) / len(losses) if losses else None
            if domain == "pain":
                high = [p for t, p in pairs if t[0] >= 4]
                item["n_high"] = len(high)
                item["high_recall"] = (sum(valid(domain, p) and p[0] >= 4 for p in high)
                                       / len(high) if high else None)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--truth", required=True, type=Path)
    cli.add_argument("--generated", required=True, type=Path)
    cli.add_argument("--condition", required=True, action="append")
    args = cli.parse_args()
    print(dumps(score(args.truth, args.generated, args.condition)))
