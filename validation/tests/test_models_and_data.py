import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from training.data import clean_splits, normalized
from contextiq.policy import checked
from training.policy import consensus, decision, metrics, select_policy
from contextiq.input import input_problem


class DataTests(unittest.TestCase):
    def test_fit_splits_disjoint_and_conflicts_removed(self):
        splits = clean_splits(
            [
                ("Hello!", "a"),
                ("hello", "a"),
                ("Bad", "a"),
                ("bad", "b"),
                ("Fit only", "b"),
                ("validation text", "a"),
            ],
            [("Validation text", "b"), ("TEST!", "a")],
            [("test", "b")],
        )
        self.assertEqual(splits["train"], [("Hello!", "a"), ("Fit only", "b")])
        self.assertEqual(splits["val"], [("Validation text", "b")])
        self.assertEqual(splits["test"], [("test", "b")])
        self.assertEqual(normalized("ＣARD—PAYMENT"), "card payment")

    def test_input_limits(self):
        encoder = SimpleNamespace(token_count=lambda s: len(s.split()) + 2)
        for text in (
            None,
            " ",
            "123456",
            "🤣",
            "你好世界",
            " ".join(["word"] * 63),
            "a" * 4001,
        ):
            self.assertIsNotNone(input_problem(text, encoder))
        self.assertIsNone(input_problem("I need to change my PIN", encoder))


class PolicyTests(unittest.TestCase):
    def test_review_and_scope(self):
        a = np.array([[0.95, 0.05], [0.1, 0.9], [0.52, 0.48], [0.95, 0.05]])
        b = np.array([[0.9, 0.1], [0.8, 0.2], [0.55, 0.45], [0.95, 0.05]])
        result = consensus(
            {"mlp": a, "cnn": b},
            {"score": 0.7, "margin": 0.1, "scope": 0.8},
            np.array([0.9, 0.9, 0.9, 0.2]),
        )
        np.testing.assert_array_equal(result, [0, -1, -1, -1])

    def test_invalid_scores_and_policy(self):
        for p in ([[0.5, 0.4]], [[np.nan, 0.2]], [[1.1, -0.1]], [0.5, 0.5]):
            with self.assertRaises(ValueError):
                checked(p)
        with self.assertRaises(ValueError):
            decision([[0.7, 0.3]], 1.1)
        with self.assertRaises(ValueError):
            consensus(
                {"mlp": [[0.7, 0.3]], "cnn": [[0.7, 0.2, 0.1]]},
                {"score": 0.5, "margin": 0},
            )
        with self.assertRaises(ValueError):
            consensus(
                {"mlp": [[0.7, 0.3]], "cnn": [[0.7, 0.3]]},
                {"score": 0.5, "margin": 0, "scope": 0.5},
                [1.2],
            )

    def test_metrics_do_not_hide_errors(self):
        m = metrics([0, 1, 1], [0, 0, -1], [-1, 0])
        self.assertEqual(m["wrong_accepted"], 1)
        self.assertEqual(m["accepted_accuracy"], 0.5)
        self.assertEqual(m["unknown_rejection"], 0.5)
        self.assertIsNone(metrics([0], [-1])["accepted_accuracy"])

    def test_thresholds_selected_on_validation(self):
        p = np.tile([0.99, 0.01], (200, 1))
        other = np.tile([0.99, 0.01], (100, 1))
        policy, stats, met = select_policy(
            "intent",
            np.zeros(200),
            {"mlp": p, "cnn": p},
            np.ones(200),
            {"mlp": other, "cnn": other},
            np.zeros(100),
        )
        self.assertTrue(met)
        self.assertGreaterEqual(policy["scope"], 0.5)
        self.assertEqual(stats["unknown_rejection"], 1)


class ModelsTests(unittest.TestCase):
    def test_both_heads_roundtrip_and_padding(self):
        import keras
        from contextiq.models import build
        from contextiq.encoder import LENGTH, DIM

        rng = np.random.default_rng(42)
        x = np.zeros((4, LENGTH, DIM), np.float16)
        x[:, :8] = rng.normal(size=(4, 8, DIM))
        y = np.array([0, 1, 2, 1])
        for arch in ("mlp", "cnn"):
            model = build(arch, 3)
            model.train_on_batch(x, y)
            before = model(x, training=False).numpy()
            self.assertTrue(np.isfinite(model(np.zeros_like(x))).all())
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "model.keras"
                model.save(path)
                after = keras.models.load_model(path, compile=False)(
                    x, training=False
                ).numpy()
            np.testing.assert_allclose(before, after, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
