import unittest

import numpy as np
from sklearn.neural_network import MLPClassifier

from contextiq.v3.features import features, normalize, training_rows, typo
from contextiq.v3.policy import choose_policy, decisions, measure


class V3Tests(unittest.TestCase):
    def test_contractions(self):
        self.assertEqual(normalize("I CAN’T   go, and won't."), "i can not go, and will not.")
        self.assertEqual(normalize("I didn't pay"), "i did not pay")

    def test_features_handle_unseen_spelling(self):
        vectorizer = features()
        vectorizer.fit(["my payment declined", "where is my delivery", "set an alarm"])
        self.assertGreater(vectorizer.transform(["paymnt declind"]).nnz, 0)
        self.assertEqual(vectorizer.transform(["§§§"]).nnz, 0)

    def test_augmentation_excludes_validation_and_test(self):
        rows = {"train": [("the original sentence", ("known",)), ("unrelated", ("oos",))],
                "validation": [("How do I repair a cracked phone screen at home?", ("oos",))],
                "test": [("Can a phone battery expand in hot weather?", ("oos",))]}
        samples, counts = training_rows(rows, 42, True)
        self.assertNotIn(rows["validation"][0], samples)
        self.assertNotIn(rows["test"][0], samples)
        self.assertGreater(counts["authored_oos"], 0)
        self.assertEqual(counts["original"], 2)
        self.assertEqual(samples, training_rows(rows, 42, True)[0])

    def test_typo_preserves_length_and_word_order(self):
        self.assertEqual(typo("no way", np.random.default_rng(1)), "no way")
        text = "my payment failed"
        generated = typo(text, np.random.default_rng(1))
        self.assertEqual(len(text), len(generated))
        self.assertEqual(sorted(text), sorted(generated))

    def test_review_not_counted_as_correct_known(self):
        y = np.array([0, 0, 2, 2])
        scores = np.array([[.9,.07,.03],[.45,.4,.15],[.8,.1,.1],[.1,.1,.8]])
        policy = {"score": .7, "margin": .1}
        self.assertEqual(decisions(scores, 2, policy).tolist(), [0,-1,0,-1])
        stats = measure(y, scores, 2, policy)
        self.assertEqual(stats["supported_correct_rate"], .5)
        self.assertEqual(stats["unknown_rejection"], .5)
        self.assertEqual(stats["wrong_suggestions"], 1)
        self.assertEqual(stats["suggested_accuracy"], .5)

    def test_policy_is_deterministic(self):
        y = np.array([0, 0, 2, 2])
        scores = np.array([[.98,.01,.01],[.8,.1,.1],[.2,.4,.4],[.1,.1,.8]])
        self.assertEqual(choose_policy(y, scores, 2), choose_policy(y, scores, 2))

    def test_both_networks_fit_same_features(self):
        x = features().fit_transform(["card payment"]*3+["weather today"]*3+["fix a bike"]*3)
        for hidden in ((), (8,)):
            model = MLPClassifier(hidden_layer_sizes=hidden, max_iter=2, random_state=42).fit(x, [0]*3+[1]*3+[2]*3)
            self.assertEqual(model.predict_proba(x).shape, (9,3))
            self.assertEqual(len(model.coefs_), len(hidden)+1)


if __name__ == "__main__":
    unittest.main()
