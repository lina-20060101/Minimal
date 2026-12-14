"""Build one wave of SFT samples and separate blinded interviews from reviewed inputs."""

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from panel import DOMAINS, classify, dumps, normalize, prompt, response, source_columns, valid


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            yield json.loads(line, object_pairs_hook=unique)


def check_manifest(path):
    people, families, cases, visits = {}, {}, {}, set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            case, person, family, wave, split = (
                row[k].strip() for k in ("case_id", "person", "household", "wave", "split")
            )
            if not all((case, person, family, wave)) or split not in ("train", "dev", "test", "external"):
                raise ValueError("Missing key or unknown split")
            if case in cases or (person, wave) in visits:
                raise ValueError("Duplicate case or participant visit")
            if people.setdefault(person, split) != split or families.setdefault(family, split) != split:
                raise ValueError("Participant or household occurs in multiple splits")
            cases[case] = (int(wave), split)
            visits.add((person, wave))
    return cases


def review(path, wave):
    fields, seen = {}, set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            module, name = row["module"], row["column"]
            key = f"{module}.{name}"
            rule = classify(wave, module, name)
            if int(row["wave"]) != wave or key in seen or row["screen"] != rule:
                raise ValueError("Field inventory mismatch")
            seen.add(key)
            decision = row["decision"].strip()
            if rule != "pending":
                if decision not in ("", "exclude"):
                    raise ValueError(f"Protected field: {key}")
                continue
            if decision not in ("allow", "exclude") or not row["reason"].strip():
                raise ValueError(f"Review required: {key}")
            if decision == "allow":
                fields[key] = row["source_label"] or key
    if not fields:
        raise ValueError("No approved inputs")
    for module, names in source_columns(wave).values():
        if any(f"{module}.{name}" not in seen for name in names):
            raise ValueError("Target columns absent from inventory")
    return fields


def profile_text(values, fields):
    if not isinstance(values, dict) or values.keys() != fields.keys():
        raise ValueError("Profile must contain exactly the approved fields, including nulls")
    profile = {}
    for key, label in fields.items():
        value = values[key]
        if value is None:
            continue
        if type(value) not in (str, int, float) or (
            isinstance(value, str) and (not value.strip() or len(value) > 128 or "<|" in value)
        ) or (type(value) is float and not math.isfinite(value)):
            raise ValueError(f"Expected a harmonized scalar or null: {key}")
        profile[f"{key} {label}"] = value
    if not profile:
        raise ValueError("Empty profile")
    return "受访者画像（未列项为未知）" + dumps(profile)


def build(records, manifest, fields_csv, wave, out, external=False):
    fields = review(fields_csv, wave)
    cases = {k: s for k, (year, s) in check_manifest(manifest).items()
             if year == wave and (s == "external") == external}
    required = {"external"} if external else {"train", "dev", "test"}
    if set(cases.values()) != required:
        raise ValueError("Missing required split for this wave")
    out.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    with ExitStack() as stack:
        def stream(name):
            path = out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            return stack.enter_context(path.open("x", encoding="utf-8", newline="\n"))

        train = {s: stream(f"prepared/{s}.json") for s in required & {"train", "dev"}}
        blinded = {s: stream(f"blind/{s}.jsonl") for s in required - {"train"}}
        truth = {s: stream(f"sealed/{s}.jsonl") for s in blinded}
        for f in train.values():
            f.write("[\n")
        for row in read_jsonl(records):
            case = row["case_id"]
            if case not in cases:
                raise ValueError("Unexpected or duplicate case in records")
            split = cases.pop(case)
            if set(row) != {"case_id", "visible", "answers" if external else "modules"}:
                raise ValueError("Unexpected input schema")
            profile = profile_text(row["visible"], fields)
            labels = row["answers"] if external else normalize(wave, row["modules"])
            if set(labels) != set(DOMAINS):
                raise ValueError("Expected all five domains")
            counts[split] += 1
            if split in blinded:
                # All five domains are asked, even if a human domain has missing items.
                blinded[split].write(dumps({"case_id": case, "profile": profile}) + "\n")
                truth[split].write(dumps({"case_id": case, "answers": labels}) + "\n")
            for domain in DOMAINS:
                values = labels[domain]
                if not valid(domain, values, missing=True):
                    raise ValueError("Invalid codes")
                if None in values:
                    counts[f"{split}_incomplete_{domain}"] += 1
                elif split in train:
                    sample = {"instruction": prompt(domain), "input": profile,
                              "output": response(domain, values)}
                    if counts[f"{split}_examples"]:
                        train[split].write(",\n")
                    train[split].write(dumps(sample))
                    counts[f"{split}_examples"] += 1
                    counts[f"{split}_{domain}"] += 1
        if cases:
            raise ValueError("Records missing for manifest cases")
        for split, f in train.items():
            if any(not counts[f"{split}_{d}"] for d in DOMAINS):
                raise ValueError("No complete items for at least one training or dev domain")
            f.write("\n]\n")
    if not external:
        shutil.copyfile(Path(__file__).parent / "templates/dataset_info.json",
                        out / "prepared/dataset_info.json")
    audit = {"wave": wave, "approved_fields": len(fields), "counts": dict(counts),
             "review_sha256": hashlib.sha256(fields_csv.read_bytes()).hexdigest(),
             "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    (out / "READY.json").write_text(dumps(audit), encoding="utf-8")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "manifest", "fields", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--wave", type=int, required=True, choices=(2018, 2020))
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    print(dumps(build(args.records, args.manifest, args.fields, args.wave, args.out, args.external)))


if __name__ == "__main__":
    main()
