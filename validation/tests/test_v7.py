import unittest
from unittest.mock import patch
import json

import numpy as np

from contextiq.v7.clauses import segments, conflict, rescue
from contextiq.v7.groups import Topics, GROUPS_PATH
from contextiq.v7.input import shared_problem
from contextiq.v7.intent import rank


class InputTests(unittest.TestCase):
    def test_malformed(self):
        for message in ("", "  ", None, "text\x00hidden", "x" * 4001):
            self.assertIsNotNone(shared_problem(message, None))

    def test_english_and_nonenglish(self):
        with patch("contextiq.v7.input.identifier") as identifier:
            identifier.return_value.classify.return_value = ("es", 0.999)
            self.assertIsNotNone(
                shared_problem("Esta tarjeta necesita una nueva cuenta bancaria", None)
            )
            identifier.return_value.classify.return_value = ("en", 0.999)
            self.assertIsNone(shared_problem("My card was declined in the shop", None))


class ClauseTests(unittest.TestCase):
    policy = {"scope": 0.55, "score": 0.1}

    def test_segmentation(self):
        self.assertEqual(len(segments("I lost my card. Also, I need a new PIN.")), 2)
        self.assertEqual(len(segments("My card was declined, I am worried")), 2)

    def test_conflict_and_rescue(self):
        a = {"candidate": 1, "selected": 1, "scope": 0.9, "score": 0.9}
        b = {"candidate": 2, "selected": -1, "scope": 0.8, "score": 0.3}
        self.assertTrue(conflict([a, b], self.policy))
        self.assertEqual(rescue([a, b], 1, self.policy), -1)
        b["scope"] = 0.2
        self.assertFalse(conflict([a, b], self.policy))
        self.assertEqual(rescue([a, b], 1, self.policy), 1)
        self.assertEqual(rescue([a, b], 2, self.policy), -1)


class TopicTests(unittest.TestCase):
    def setUp(self):
        groups = json.loads(GROUPS_PATH.read_text())
        self.labels = [x for group in groups.values() for x in group]
        self.topics = Topics(self.labels)

    def test_partition(self):
        self.assertEqual(len(self.labels), 77)
        self.assertEqual(len(set(self.labels)), 77)
        self.assertTrue(np.all(self.topics.matrix.sum(axis=1) == 1))
        with self.assertRaises(ValueError):
            Topics(self.labels[:-1])

    def test_topic_features(self):
        p = np.zeros(77)
        p[0] = 1
        features = self.topics.features(p, p, p, 0.9, 0.8)
        self.assertEqual(features.shape, (len(self.topics.names), 10))
        self.assertEqual(int(features[:, 1].argmax()), self.topics.group[0])
        self.assertTrue(np.isfinite(features).all())

    def test_unknown_rank(self):
        self.assertEqual(rank({"outside": True}, None, {}), (-1, None))


if __name__ == "__main__":
    unittest.main()
