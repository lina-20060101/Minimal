import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "autodl_starter"))

from bridge import export, packet
from demo import FIXTURE, demo, fake_modules
from panel import DOMAINS, HEALTH, classify, normalize, valid
from prepare import check_manifest, profile_text, read_jsonl, review
from score import cesd, loss, score


class PanelTests(unittest.TestCase):
    def test_wave_specific_codes(self):
        for year in (2018, 2020):
            self.assertEqual(normalize(year, fake_modules(year)), FIXTURE)
        self.assertNotEqual(classify(2018, HEALTH, "da027"), "target_pain")
        self.assertEqual(classify(2020, HEALTH, "da027"), "target_pain")
        self.assertEqual(classify(2018, HEALTH, "da042_s1"), "quarantine")
        self.assertEqual(classify(2020, HEALTH, "da028_s1"), "quarantine")

    def test_recoding_and_skip(self):
        rows = fake_modules(2018)
        rows["Cognition"]["dc009"] = 8
        rows[HEALTH]["db035"] = 5
        answers = normalize(2018, rows)
        self.assertIsNone(answers["mood"][0])
        self.assertIsNone(answers["function"][9])
        rows[HEALTH]["da056_s3"] = 1
        with self.assertRaises(ValueError):
            normalize(2018, rows)

    def test_primary_metrics(self):
        self.assertEqual(cesd([1, 1, 1, 1, 4, 1, 1, 4, 1, 1]), 0)
        self.assertEqual(cesd([4, 4, 4, 4, 1, 4, 4, 1, 4, 4]), 30)
        self.assertEqual(loss("function", [1] * 12, [3] * 6 + [1] * 6), 1)
        self.assertEqual(loss("social", [1, 0, 0, 0, 0], [0, 1, 0, 0, 0]), 0)
        self.assertEqual(loss("pain", [1], None), 4)
        self.assertFalse(valid("pain", [True]))

    def test_input_boundaries(self):
        with self.assertRaises(ValueError):
            profile_text({"age": 65, "answer": 4}, {"age": "Age"})
        with self.assertRaises(ValueError):
            packet({"case_id": "a", "profile": "x", "answers": {}}, "pain", "charls-full", "r")


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "demo"
        demo(self.root)

    def test_split_families_and_visits(self):
        path = self.root / "manifest.csv"
        original = path.read_text()
        for line in ["new,new,hh0,2020,test", "new,p0,hh_new,2020,dev", "new,p0,hh0,2018,train"]:
            path.write_text(original + line + "\n")
            with self.assertRaises(ValueError):
                check_manifest(path)

    def test_no_approved_targets(self):
        path = self.root / "fields.csv"
        path.write_text(path.read_text(encoding="utf-8").replace("target_pain,,", "target_pain,allow,ok"),
                        encoding="utf-8")
        with self.assertRaises(ValueError):
            review(path, 2018)

    def test_export_pairing(self):
        path = self.root / "packets.jsonl"
        export(self.root / "pack/blind/test.jsonl", path, "v0")
        rows = list(read_jsonl(path))
        self.assertEqual(len(rows), 20)
        self.assertEqual(len({r["memory_key"] for r in rows}), 20)
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(a["body"]["messages"], b["body"]["messages"])
            self.assertNotEqual(a["body"]["model"], b["body"]["model"])
            self.assertNotIn(a["case_id"], json.dumps(a["body"]))

    def test_static_mock_matches_prompt(self):
        samples = json.loads((self.root / "pack/prepared/train.json").read_text(encoding="utf-8"))
        actual = json.loads((ROOT / "autodl_starter/mock/smoke.json").read_text(encoding="utf-8"))
        self.assertEqual(actual, samples)
        self.assertEqual(len(actual), 2 * len(DOMAINS))

    def test_invalid_in_denominator_and_duplicates(self):
        outputs = self.root / "fake_outputs.jsonl"
        args = (self.root / "pack/sealed/test.jsonl", outputs, ["charls-base", "charls-full"])
        report = score(*args)
        self.assertEqual(set(report), set(DOMAINS))
        self.assertEqual(report["pain"]["conditions"]["charls-full"]["mean_loss"], 2)
        outputs.write_text(outputs.read_text() * 2)
        with self.assertRaises(ValueError):
            score(*args)


if __name__ == "__main__":
    unittest.main()
