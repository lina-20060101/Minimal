"""Read only Stata dictionaries inside local CHARLS archives. No records are exported."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from panel import classify, source_columns


def inventory(path, year):
    import pandas as pd

    seen = set()
    with ZipFile(path) as archive:
        for member in sorted(archive.namelist()):
            if not member.lower().endswith(".dta"):
                continue
            module = Path(member).stem
            with archive.open(member) as stream, pd.read_stata(stream, iterator=True) as reader:
                columns = reader.variable_labels()
            for name, label in columns.items():
                if (module, name) in seen:
                    raise ValueError("Duplicate module and column")
                seen.add((module, name))
                yield [year, module, name, label, classify(year, module, name), "", ""]
    for domain, (module, keys) in source_columns(year).items():
        if any((module, name) not in seen for name in keys):
            raise ValueError(f"Missing target columns in {domain}, check the release")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--wave", type=int, choices=(2018, 2020), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(inventory(args.archive, args.wave))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["wave", "module", "column", "source_label", "screen", "decision", "reason"])
        writer.writerows(rows)
    print(args.wave, "modules", len({r[1] for r in rows}), "columns", len(rows),
          dict(Counter(r[4] for r in rows)))


if __name__ == "__main__":
    main()
