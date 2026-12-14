import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "autodl_starter"))
from demo import fake_modules
from extract import encode, extract
from inventory import inventory
from panel import HEALTH
from prepare import build

try:
    import pandas as pd
except ImportError:
    pd = None


class ArchiveTests(unittest.TestCase):
    def test_coding(self):
        rule = {"labels": {"1": "A"}, "missing": [99]}
        self.assertIsNone(encode(99, rule))
        self.assertEqual(encode(1.0, rule), "A")
        with self.assertRaises(ValueError):
            encode(2, rule)

    @unittest.skipUnless(pd is not None, "pandas is needed for the synthetic Stata archive")
    def test_archive_to_sft(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        archive, fields, rules, manifest, out = [root / p for p in
            ("mock.zip", "fields.csv", "rules.json", "manifest.csv", "records.jsonl")]
        modules = fake_modules(2018)
        modules[HEALTH]["example"] = 2
        modules["Housing"] = {"demo": 1}
        modules[HEALTH]["da042_s1"] = 1
        with ZipFile(archive, "w") as z:
            for module, values in modules.items():
                records = []
                for n in range(3):
                    row = {"householdID": f"H{n}", **values}
                    if module != "Housing":
                        row["ID"] = f"I{n}"
                    records.append(row)
                buf = io.BytesIO()
                pd.DataFrame(records).to_stata(buf, write_index=False, version=118)
                z.writestr(module + ".dta", buf.getvalue())
        with fields.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["wave", "module", "column", "source_label", "screen", "decision", "reason"])
            for row in inventory(archive, 2018):
                if row[4] == "pending":
                    row[-2:] = ["allow", "test only"]
                writer.writerow(row)
        rules.write_text(json.dumps({HEALTH + ".example": {"min": 1, "max": 3, "missing": []},
                                     "Housing.demo": {"labels": {"1": "ok"}, "missing": []}}))
        manifest.write_text("case_id,person,household,wave,split,source_id,source_household\n" +
                            "".join(f"c{i},p{i},h{i},2018,{s},I{i},H{i}\n"
                                    for i, s in enumerate(["train", "dev", "test"])))
        self.assertEqual(extract(archive, 2018, manifest, fields, rules, out), 3)
        audit = build(out, manifest, fields, 2018, root / "pack")
        self.assertEqual(audit["counts"]["train_examples"], 5)
        payload = (root / "pack/blind/test.jsonl").read_text(encoding="utf-8")
        self.assertIn("Housing.demo", payload)
        for forbidden in ("da042", "da041", "I2", "H2", "answers"):
            self.assertNotIn(forbidden, payload)
