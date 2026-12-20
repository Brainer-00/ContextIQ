import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from contextiq.v2.data import CACHE, EMOTIONS, LOOKUP, clean_splits, load_task, normalized_key
from contextiq.v2.evaluate import assess, choose_intent_threshold, choose_emotion_thresholds, intent_review
from contextiq.v2.train import encode_labels
from validation.v2_benchmark import CASES, verify_cases


class V2Tests(unittest.TestCase):
    def test_no_text_leakage_or_conflicting_training_labels(self):
        splits = {
            "train": [("Test text!", ("a",)), ("VAL", ("b",)), ("valid", ("a",)),
                      ("VALID!", ("a",)), ("ambiguous", ("a",)), ("ambiguous!", ("b",))],
            "validation": [("Val", ("a",)), ("Test text", ("a",))],
            "test": [("test text", ("a",)), ("TEST TEXT.", ("a",))],
        }
        cleaned, audit = clean_splits(splits)
        self.assertEqual(len(cleaned["test"]), 2)
        self.assertEqual(len(cleaned["validation"]), 1)
        self.assertEqual(cleaned["train"], [("valid", ("a",))])
        self.assertEqual(audit["train"]["overlap"], 2)
        self.assertEqual(audit["train"]["conflict"], 2)
        self.assertEqual(audit["train"]["duplicate"], 1)

    def test_emotion_groups_and_multilabel_encoding(self):
        self.assertEqual(len(LOOKUP), 28)
        self.assertEqual(LOOKUP["nervousness"], "fear")
        self.assertEqual(LOOKUP["neutral"], "neutral")
        result = encode_labels([("mixed", ("fear", "joy")), ("fact", ("neutral",))], EMOTIONS, True)
        self.assertEqual(result.shape, (2, 7))
        np.testing.assert_array_equal(result.sum(axis=1), [2, 1])
        self.assertEqual(result[0, EMOTIONS.index("fear")], 1)

    def test_intent_metrics_count_abstention_and_false_acceptance(self):
        y = np.array([0, 1, 2, 2])
        scores = np.array([[.9,.08,.02],[.49,.50,.01],[.45,.40,.15],[.1,.1,.8]])
        row = intent_review(y, scores, 2, .7)
        self.assertEqual(row["supported_coverage"], .5)
        self.assertEqual(row["supported_correct_rate"], .5)
        self.assertEqual(row["unknown_rejection"], 1)
        self.assertEqual(row["wrong_suggestions"], 0)
        threshold, value = choose_intent_threshold(y, scores, 2)
        self.assertEqual(value["supported_correct_rate"], 1)
        self.assertEqual(value["unknown_rejection"], 1)
        self.assertGreater(threshold, .45)
        self.assertLessEqual(threshold, .5)

    def test_multilabel_metrics(self):
        y = np.array([[1,1],[0,0],[0,1],[1,0]])
        scores = np.array([[.8,.7],[.1,.2],[.1,.8],[.9,.1]])
        result = assess("emotion", y, scores, y, scores, ["joy","fear"])
        self.assertEqual(result["macro_f1"], 1)
        self.assertEqual(result["micro_f1"], 1)
        self.assertEqual(result["subset_accuracy"], 1)
        self.assertEqual(result["empty_predictions"], 1)
        self.assertEqual(len(result["confusion_matrices"]), 2)
        self.assertEqual(len(choose_emotion_thresholds(y, scores)), 2)

    @unittest.skipUnless((CACHE / "clinc.json").exists() and (CACHE / "emotions.txt").exists(),
                         "Official dataset cache is absent")
    def test_real_datasets_and_challenge_independence(self):
        cases = json.loads(CASES.read_text())
        self.assertEqual(sum(map(len, cases.values())), 100)
        verify_cases(cases, CACHE)
        expected = {"intent": (15189, 3095, 5500), "emotion": (42627, 5381, 5427)}
        for task in expected:
            rows, _, _ = load_task(task, CACHE)
            self.assertEqual(tuple(map(lambda s: len(rows[s]), ("train","validation","test"))), expected[task])
            keys = {s: {normalized_key(t) for t, _ in r} for s, r in rows.items()}
            self.assertFalse(keys["train"] & keys["test"])
            self.assertFalse(keys["validation"] & keys["test"])
            self.assertFalse(keys["train"] & keys["validation"])


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow unavailable")
class V2ModelTests(unittest.TestCase):
    def test_exports_and_both_output_types(self):
        import keras
        import tensorflow as tf
        from contextiq.models import export_model
        from contextiq.v2.models import build_model, vectorizer_for

        texts = tf.constant(["hello world", "happy and scared", "set a timer"])
        vectorizer = vectorizer_for(texts)
        tokens = vectorizer(texts).numpy()
        matrix = np.random.default_rng(42).normal(0,.05,(vectorizer.vocabulary_size(),100)).astype("float32")
        for arch in ("cnn", "bilstm"):
            for multi in (False, True):
                model = build_model(arch, len(matrix), 3, multi, matrix)
                labels = np.eye(3) if multi else np.arange(3)
                model.train_on_batch(tokens, labels)
                with tempfile.TemporaryDirectory() as d:
                    path = Path(d) / "test.keras"
                    export_model(model, vectorizer, path)
                    loaded = keras.models.load_model(path, compile=False)
                    np.testing.assert_allclose(model(tokens, training=False).numpy(),
                                               loaded(texts, training=False).numpy(), atol=1e-6)
