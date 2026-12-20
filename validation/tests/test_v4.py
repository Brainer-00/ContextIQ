import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from contextiq.v4.data import key, LABELS, LENGTH, DIM
from contextiq.v4.policy import agreement, choose, decisions, measure, review_non_descriptions, selective_metrics
from contextiq.v4.train import require_utf8


class V4Tests(unittest.TestCase):
    def test_key_matches_punctuation_and_truncation(self):
        self.assertEqual(key("A company!"), key("a company"))
        self.assertEqual(key("word "*LENGTH+"tail one"), key("word "*LENGTH+"tail two"))
        self.assertIsNone(key("!!!"))

    def test_label_order(self):
        self.assertEqual(len(LABELS), 14)
        self.assertEqual(LABELS[0], "Company")
        self.assertEqual(LABELS[-1], "Written Work")

    def test_agreement_requires_two_accepted_equal_labels(self):
        first = np.array([0, 1, -1, 2, 3])
        second = np.array([0, -1, 1, 3, 3])
        chosen = agreement(first, second)
        self.assertEqual(chosen.tolist(), [0, -1, -1, -1, 3])
        stats = selective_metrics(np.array([0, 1, 1, 2, 2]), chosen, np.array([-1, 0]))
        self.assertEqual(stats["wrong_accepted_known"], 1)
        self.assertEqual(stats["wrong_accepted_unknown"], 1)
        self.assertEqual(stats["coverage"], .4)

    def test_question_form_is_reviewed(self):
        texts = ["What is an album?", "A studio album contains eight songs.", "12345", "Where？"]
        self.assertEqual(review_non_descriptions([11, 11, 0, 3], texts).tolist(), [-1, 11, -1, -1])

    def test_invalid_scores_and_policy_fail_closed(self):
        for invalid in ([[float("nan"), .5]], [[.9, .9]], [[-.1, 1.1]]):
            with self.assertRaises(ValueError):
                decisions(invalid, {"score": .9, "margin": 0})
        with self.assertRaises(ValueError):
            decisions([[.9, .1]], {"score": -1, "margin": 0})

    def test_utf8_preflight(self):
        with patch("contextiq.v4.train.locale.getpreferredencoding", return_value="cp1252"):
            with self.assertRaisesRegex(SystemExit, "-X utf8"):
                require_utf8()
        with patch("contextiq.v4.train.locale.getpreferredencoding", return_value="UTF-8"):
            require_utf8()

    def test_policy_reports_rejected_known_as_not_correct(self):
        scores=np.array([[.95,.05],[.51,.49],[.89,.11]])
        unknown=np.array([[.51,.49],[.95,.05]])
        y=np.array([0,0,1])
        policy={"score":.8,"margin":.2}
        self.assertEqual(decisions(scores,policy).tolist(),[0,-1,0])
        stats=measure(y,scores,unknown,policy)
        self.assertEqual(stats["wrong_accepted_known"],1)
        self.assertEqual(stats["wrong_accepted_unknown"],1)
        self.assertAlmostEqual(stats["correct_rate"],1/3)
        self.assertAlmostEqual(stats["accepted_accuracy_mixed"],1/3)
        self.assertEqual(choose(y,scores,unknown),choose(y,scores,unknown))


@unittest.skipUnless(importlib.util.find_spec("tensorflow"),"TensorFlow unavailable")
class V4ModelTests(unittest.TestCase):
    def test_train_and_reload_both_architectures(self):
        import tensorflow as tf
        import keras
        from contextiq.models import export_model
        from contextiq.v4.models import build, vectorizer_for

        raw=tf.constant(["a dog is an animal","a regional commuter train","Łódź has a large flower"])
        vectorizer=vectorizer_for(raw)
        matrix=np.random.default_rng(42).normal(0,.05,(vectorizer.vocabulary_size(),DIM)).astype("float32")
        for architecture in ("mlp","cnn"):
            model=build(architecture,matrix)
            tokens=vectorizer(raw)
            model.train_on_batch(tokens,np.array([9,5,10]))
            output=model(tokens,training=False).numpy()
            self.assertEqual(output.shape,(3,14))
            np.testing.assert_allclose(output.sum(axis=1),1.,atol=1e-6)
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/"model.keras"
                export_model(model,vectorizer,path)
                loaded=keras.models.load_model(path,compile=False)
                np.testing.assert_allclose(output,loaded(raw,training=False).numpy(),atol=1e-5)


if __name__=="__main__":
    unittest.main()
