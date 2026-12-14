"""Summarize paired pain-distress results after the model output is sealed."""

import argparse
import csv
import json
from pathlib import Path

LEVELS = {"1", "2", "3", "4", "5"}


def read_rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, start=2):
            case_id = (row.get("case_id") or "").strip()
            if not case_id:
                raise ValueError(f"{path}:{line} has an empty case_id")
            yield case_id, (row.get("value") or "").strip(), row


def load_truth(path):
    truth = {}
    for case_id, value, _ in read_rows(path, {"case_id", "value"}):
        if case_id in truth:
            raise ValueError(f"Duplicate truth case_id: {case_id}")
        if value not in LEVELS and value != "":
            raise ValueError("Truth values must be 1–5 or blank after harmonization.")
        truth[case_id] = int(value) if value in LEVELS else None
    return truth


def summarize(truth, predictions, condition):
    pairs = []
    for case_id, observed in truth.items():
        if observed is None:
            continue
        value = predictions.get((case_id, condition), "")
        pairs.append((observed, int(value) if value in LEVELS else None))
    size = len(pairs)
    if size == 0:
        raise ValueError("No usable truth values")
    severe = [(actual, pred) for actual, pred in pairs if actual >= 4]
    valid = [(actual, pred) for actual, pred in pairs if pred is not None]
    return {
        "condition": condition,
        "n": size,
        "n_truth_missing": len(truth) - size,
        "n_invalid_or_missing_output": size - len(valid),
        "mae_invalid_as_maximum_error": sum(
            abs(actual - pred) if pred is not None else 4 for actual, pred in pairs
        ) / size,
        "exact_agreement": sum(actual == pred for actual, pred in pairs) / size,
        "n_truth_level_4_or_5": len(severe),
        "level_4_or_5_recall": (
            sum(pred is not None and pred >= 4 for _, pred in severe) / len(severe)
            if severe else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", required=True, type=Path)
    parser.add_argument("--generated", required=True, type=Path)
    parser.add_argument("--condition", required=True, action="append")
    args = parser.parse_args()
    truth = load_truth(args.truth)
    predictions = {}
    for case_id, value, row in read_rows(args.generated, {"case_id", "value", "condition"}):
        condition = (row.get("condition") or "").strip()
        if case_id not in truth or not condition:
            raise ValueError(f"Unrecognized case_id or empty condition in generated file: {case_id}")
        key = (case_id, condition)
        if key in predictions:
            raise ValueError(f"Duplicate model output: {case_id}, {condition}")
        predictions[key] = value
    print(json.dumps([summarize(truth, predictions, c) for c in args.condition], indent=2))


if __name__ == "__main__":
    main()
