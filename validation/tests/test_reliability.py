import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from validation.benchmark import SCENARIOS, evaluate_split
from contextiq.predict import DEFAULT_ROOT, TASKS, validate_message
from contextiq.reliability import compare_confusion_matrices, decision_summary, paired_outcomes, validate_decision_summary


def error(text, predicted, score):
    return {"text": text, "label": "true", "predicted": predicted, "confidence": score}


class ReliabilityTests(unittest.TestCase):
    def test_paired_outcomes_and_high_scores(self):
        errors = {
            "cnn": [error("shared", "wrong", 0.95), error("cnn miss", "wrong", 0.5)],
            "bilstm": [error("shared", "wrong", 0.9), error("bilstm miss", "wrong", 0.75)],
        }
        result = paired_outcomes(errors, 5)
        self.assertEqual(result["outcomes"], {"both_correct": 2, "cnn_only": 1, "bilstm_only": 1, "both_wrong": 1})
        self.assertEqual(result["same_wrong_class"], 1)
        self.assertEqual(result["high_score_errors"]["bilstm"], {"total": 2, "at_least_70": 2, "at_least_90": 1})

    def test_review_coverage_and_accuracy_are_different(self):
        result = decision_summary(["a", None, "b", None], ["a", "a", "a", "b"])
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["suggested_accuracy"], 0.5)
        self.assertEqual(result["wrong"], 1)
        validate_decision_summary(result)
        result["wrong"] = 0
        with self.assertRaises(ValueError):
            validate_decision_summary(result)
        withheld = decision_summary([None], ["a"])
        self.assertIsNone(withheld["suggested_accuracy"])
        validate_decision_summary(withheld)

    def test_batch_review_checks_raw_test_matrix_and_invalid_inputs(self):
        labels = ["pending_transfer", "cancel_transfer"]
        models = {"cnn": (None, labels, None), "bilstm": (None, labels, None)}
        rows = pd.DataFrame({"text": ["bank transfer", "bank\n transfer", "!!!"], "label": [0, 1, 0]})

        def predict(_, texts):
            # All examples have leading class 0; row 2 is invalid for the application.
            scores = np.tile([0.95, 0.05], (len(texts), 1))
            return {"cnn": scores.copy(), "bilstm": scores.copy()}, np.ones(len(texts))

        matrices = {"cnn": [[2, 0], [1, 0]], "bilstm": [[2, 0], [1, 0]]}
        with patch("validation.benchmark.predict_task", side_effect=predict):
            summary = evaluate_split("intent", rows, models, matrices)
            self.assertEqual(summary["suggested"], 2)
            self.assertEqual(summary["wrong"], 1)
            self.assertEqual(summary["invalid_inputs"], 1)
            observed = evaluate_split("intent", rows, models, {"cnn": [[1, 1], [1, 0]], "bilstm": matrices["bilstm"]})
            comparison = compare_confusion_matrices(observed["observed_matrices"]["cnn"], [[1, 1], [1, 0]])
            self.assertFalse(comparison["matches_saved"])
            self.assertEqual(comparison["minimum_count_shift"], 1)
            self.assertAlmostEqual(comparison["recomputed"]["accuracy"], 2 / 3)
            self.assertAlmostEqual(comparison["saved"]["accuracy"], 1 / 3)
            self.assertTrue(compare_confusion_matrices(matrices["cnn"], matrices["cnn"])["matches_saved"])
            with self.assertRaisesRegex(ValueError, "class support"):
                compare_confusion_matrices([[1, 0], [1, 0]], matrices["cnn"])

    def test_challenge_cases_have_valid_inputs_and_labels(self):
        cases = json.loads(SCENARIOS.read_text(encoding="utf-8"))
        self.assertEqual(len({case["message"] for case in cases}), len(cases))
        for case in cases:
            self.assertTrue(validate_message(case["message"]))
            self.assertTrue(set(case) & set(TASKS))
            for task in TASKS:
                path = DEFAULT_ROOT / task / "labels.json"
                if task in case and case[task] is not None and path.is_file():
                    self.assertIn(case[task], json.loads(path.read_text(encoding="utf-8")))
