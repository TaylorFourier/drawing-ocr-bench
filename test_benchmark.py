import json
import tempfile
import unittest
from pathlib import Path

from score import ROOT, distance, metrics, read_csv, summarize


class MetricsTest(unittest.TestCase):
    def test_character_edits(self):
        self.assertEqual(distance("⌀8", "Ø8"), 1)
        self.assertEqual(distance("12.50", "1250"), 1)
        self.assertEqual(distance("", "±0.05"), 5)
        self.assertEqual(distance("μm", "μm"), 0)
        self.assertEqual(distance("ab", "ba"), 2)

    def test_weighting_whitespace_and_latency(self):
        rows = [
            {"text": "8 mm", "x": "8mm", "x_ms_1": 2, "x_ms_2": 7},
            {"text": "2", "x": "2", "x_ms_1": 1, "x_ms_2": 4},
        ]
        values = metrics(rows, "x", 2)
        self.assertEqual(values["cer_pct"], 20)
        self.assertEqual(values["exact"], 1)
        self.assertEqual(values["ignore_whitespace"], 2)
        self.assertEqual(values["median_ms"], 3)
        rows[0]["x_ms_1"] = float("nan")
        with self.assertRaises(ValueError):
            metrics(rows, "x", 2)

    def test_duplicate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.csv"
            path.write_text("id,text\n1,ab\n1,cd\n")
            with self.assertRaises(ValueError):
                read_csv(path)

    def test_published_scores(self):
        for results in (ROOT / "results", ROOT / "results/control"):
            with self.subTest(results=results):
                actual = summarize(results, write=False)
                expected = json.loads(
                    (results / "summary.json").read_text(encoding="utf-8")
                )
                self.assertEqual(actual, expected)

    def test_html_export(self):
        from explore import build

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.html"
            build(ROOT / "results", path)
            html = path.read_text(encoding="utf-8")
            self.assertIn("data:image/png;base64,", html)
            self.assertNotIn("@ROWS@", html)
            self.assertNotIn("@SUMMARY@", html)
            self.assertNotIn("@IMAGE@", html)

    def test_pixels_and_balance(self):
        from collections import Counter

        from fixtures import samples

        rows = [r for r, _ in samples()]
        self.assertEqual(len(rows), 180)
        self.assertEqual(Counter(r["text"] for r in rows).most_common()[-1][1], 6)
        self.assertEqual(len({r["text"] for r in rows}), 30)
        groups = Counter((r["category"], r["style"], r["font"]) for r in rows)
        self.assertEqual(len(groups), 18)
        self.assertEqual(set(groups.values()), {10})


if __name__ == "__main__":
    unittest.main()
