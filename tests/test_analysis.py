"""Regression checks on the released aggregate results."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "analysis/aggregate_results.json").read_text(encoding="utf8"))


class StudyTests(unittest.TestCase):
    def test_counts(self):
        subprocess.run([sys.executable, str(ROOT / "analysis/check_aggregates.py")],
                       capture_output=True, check=True)

    def test_evaluation_partitions(self):
        runs = DATA["runs"]
        self.assertEqual(len(runs), 8)
        self.assertEqual([k for k, r in runs.items() if r["split"] != "test"], ["sa_xg"])
        self.assertEqual(runs["sa_xg"]["split"], "val")

    def test_paired_results(self):
        pair = DATA["paired"]
        self.assertEqual((pair["both_correct"], pair["left_only"], pair["right_only"],
                          pair["both_wrong"]), (30, 4, 2, 4))

    def test_distinct_denominators(self):
        for key, expected in [("ec_s", (10, 40, 0)), ("sa_s", (385, 385, 20))]:
            r = DATA["runs"][key]
            self.assertEqual((r["seed_unanimous_decisions"], r["metrics"]["n"],
                              DATA["overlap"][key]["intersection_top100"]), expected)

    def test_csv_matches_archive(self):
        with (ROOT / "results/performance.csv").open(encoding="utf8") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 8)
        for row in rows:
            r = DATA["runs"][row["run"]]
            self.assertEqual(row["split"], r["split"])
            for field in ("auroc", "accuracy", "average_precision", "precision", "mcc"):
                value = r["metrics"]["auprc" if field == "average_precision" else field]
                if value is None:
                    self.assertEqual(row[field], "")
                else:
                    self.assertAlmostEqual(float(row[field]), value, places=7)
