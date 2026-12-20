import csv
import json
import tempfile
import unittest
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

from contextiq.evaluate import evaluate_model


class EvaluationTests(unittest.TestCase):
    def test_scores_and_confusion_matrix(self):
        actual = np.array([0, 0, 1, 1])
        probabilities = np.array([[0.9, 0.1], [0.3, 0.7], [0.2, 0.8], [0.1, 0.9]])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            result = evaluate_model(actual, probabilities, ["first", "second"], path)
            self.assertAlmostEqual(result["accuracy"], 0.75)
            self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 0.8) / 2)
            self.assertAlmostEqual(result["test_loss"], -np.log([0.9, 0.3, 0.8, 0.9]).mean())
            with (path / "confusion_matrix.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(rows, [
                {"": "first", "first": "1", "second": "1"},
                {"": "second", "first": "0", "second": "2"},
            ])
            report = json.loads((path / "classification_report.json").read_text())
            self.assertAlmostEqual(report["macro avg"]["f1-score"], result["macro_f1"])
            self.assertTrue((path / "confusion_matrix.png").is_file())
