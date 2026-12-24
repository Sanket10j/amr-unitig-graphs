"""Check original evaluation functions on artificial scores only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from analysis import graphsage_evaluation as graph
from analysis import xgboost_gcn_evaluation as baseline


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.y = np.array([0, 0, 1, 1] * 4)
        self.p = np.array([0.1, 0.5, 0.4, 0.9] * 4)

    def test_threshold_and_auc(self):
        for score in (baseline.metrics, graph.classification_metrics):
            metrics = score(self.y, self.p)
            self.assertEqual(metrics["fp"], 4)
            self.assertAlmostEqual(metrics["accuracy"], 0.5)
            self.assertAlmostEqual(metrics["auroc"], 0.75)

    def test_bootstrap(self):
        for groups in (None, np.repeat(np.arange(4), 4)):
            for bootstrap in (baseline.bootstrap_intervals, graph.bootstrap_metrics):
                result = bootstrap(self.y, self.p, groups, 25, 42)
                lo, hi = result["intervals"]["auroc"]
                self.assertLessEqual(lo, 0.75)
                self.assertGreaterEqual(hi, 0.75)

    def test_single_class(self):
        scores = graph.classification_metrics(self.y[:2], np.array([0.1, 0.2]))
        self.assertIsNone(scores["auroc"])
        self.assertIsNone(scores["sensitivity"])

    def test_local_reports(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            config = SimpleNamespace(bootstrap_replicates=25, split_seed=42)
            baseline.save_evaluation(config, pd.DataFrame({"label": self.y}),
                                     np.arange(len(self.y)), self.p, out, "test")
            result = json.loads((out / "test_metrics.json").read_text())
            self.assertAlmostEqual(result["auroc"], 0.75)
            (out / "example_history.csv").write_text("epoch,val_loss\n1,0.6\n2,0.5\n")
            graph.make_plots(out, {"example": self.p}, self.y)
            for name in ("test_calibration.svg", "test_curves.png", "learning_curves.png"):
                self.assertGreater((out / name).stat().st_size, 0)
