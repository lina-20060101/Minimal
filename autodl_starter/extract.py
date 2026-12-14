"""Project a reviewed, single-wave CHARLS archive into local pre-SFT rows."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from inventory import inventory
from panel import HEALTH, dumps, source_columns
from prepare import check_manifest, review, unique


def encode(value, rule):
    """All missing codes and category translations must be declared by the curator."""
    if value is None or value in rule["missing"]:
        return None
    if type(value) not in (int, float):
        raise ValueError("Only numeric archive variables are supported in this version")
    if "labels" in rule:
        key = str(int(value)) if int(value) == value else str(value)
        label = rule["labels"].get(key)
        if not isinstance(label, str) or not label:
            raise ValueError("Unmapped categorical response")
        return label
    if not rule["min"] <= value <= rule["max"]:
        raise ValueError("Numeric response outside reviewed range")
    return value


def cohort(path, year):
    check_manifest(path)
    ids, homes, selected = {}, {}, {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"].strip() == "external":
                continue
            rid, hid = row["source_id"].strip(), row["source_household"].strip()
            person, home = row["person"].strip(), row["household"].strip()
            if not rid or not hid or ids.setdefault(rid, person) != person or homes.setdefault(hid, home) != home:
                raise ValueError("Missing or inconsistent source linkage")
            if int(row["wave"]) == year:
                if rid in selected:
                    raise ValueError("Duplicate source participant")
                selected[rid] = (hid, row["case_id"].strip())
    if not selected:
        raise ValueError("No cohort in selected wave")
    return selected


def extract(archive, year, manifest, fields_csv, rules_json, out):
    import pandas as pd

    fields = review(fields_csv, year)
    with fields_csv.open(encoding="utf-8-sig", newline="") as f:
        source = {(r["module"], r["column"], r["source_label"]) for r in csv.DictReader(f)}
    if source != {(r[1], r[2], r[3]) for r in inventory(archive, year)}:
        raise ValueError("Inventory differs from archive. Review all source fields.")
    rules = json.loads(rules_json.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    if set(fields) != set(rules):
        raise ValueError("Provide a coding rule for every approved field and no extras")
    roster = cohort(manifest, year)
    selected, targets = defaultdict(list), defaultdict(list)
    for key in fields:
        module, name = key.split(".", 1)
        selected[module].append(name)
    for module, names in source_columns(year).values():
        targets[module].extend(names)

    tables = {}
    with ZipFile(archive) as z:
        members = {Path(p).stem: p for p in z.namelist() if p.lower().endswith(".dta")}
        for module in sorted(set(selected) | set(targets)):
            with z.open(members[module]) as stream, pd.read_stata(stream, iterator=True) as reader:
                names = reader.variable_labels()
            key = "ID" if "ID" in names else "householdID"
            cols = list(dict.fromkeys([key, "householdID", *selected[module], *targets[module]]))
            with z.open(members[module]) as stream:
                df = pd.read_stata(stream, columns=cols, convert_categoricals=False,
                                   convert_dates=False, preserve_dtypes=False)
            df[key] = df[key].astype(str).str.strip()
            wanted = set(roster) if key == "ID" else {h for h, _ in roster.values()}
            df = df[df[key].isin(wanted)].set_index(key, drop=False)
            if not df.index.is_unique:
                raise ValueError(f"Non-unique join key in {module}")
            tables[module] = (key, df)
    count = 0
    with out.open("x", encoding="utf-8") as stream:
        for rid, (hid, case) in roster.items():
            profile, modules = {}, {}
            for module, (key, df) in tables.items():
                lookup = rid if key == "ID" else hid
                if module == HEALTH and lookup not in df.index:
                    raise ValueError("A cohort member lacks the health interview")
                row = df.loc[lookup].to_dict() if lookup in df.index else {}
                if row and str(row["householdID"]).strip() != hid:
                    raise ValueError(f"Household linkage mismatch in {module}")
                for name in selected[module]:
                    field = module + "." + name
                    val = row.get(name)
                    profile[field] = encode(None if pd.isna(val) else val, rules[field])
                if module in targets:
                    modules[module] = {}
                    for name in targets[module]:
                        val = row.get(name)
                        if not pd.isna(val) and int(val) != val:
                            raise ValueError("Noninteger target code")
                        modules[module][name] = None if pd.isna(val) else int(val)
            stream.write(dumps({"case_id": case, "visible": profile, "modules": modules}) + "\n")
            count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "manifest", "fields", "rules", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--wave", type=int, choices=(2018, 2020), required=True)
    args = parser.parse_args()
    print("Exported cases", extract(args.archive, args.wave, args.manifest, args.fields, args.rules, args.out))
