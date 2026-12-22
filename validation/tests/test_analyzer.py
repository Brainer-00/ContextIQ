import unittest
from unittest.mock import patch
import json

import numpy as np

from contextiq.clauses import segments, conflict, rescue
from contextiq.groups import Topics, GROUPS_PATH
from contextiq.input import shared_problem
from contextiq.intent import rank
from contextiq.spelling import Spelling, accept_recovery
from contextiq.emotion import mixed_families
from contextiq.data import digest
from contextiq.intent_base import DESCRIPTIONS
from pathlib import Path


class InputTests(unittest.TestCase):
    def test_malformed(self):
        for message in ("", "  ", None, "text\x00hidden", "x" * 4001):
            self.assertIsNotNone(shared_problem(message))

    def test_english_and_nonenglish(self):
        with patch("contextiq.input.identifier") as identifier:
            identifier.return_value.classify.return_value = ("es", 0.999)
            self.assertIsNotNone(
                shared_problem("Esta tarjeta necesita una nueva cuenta bancaria")
            )
            identifier.return_value.classify.return_value = ("en", 0.999)
            self.assertIsNone(shared_problem("My card was declined in the shop"))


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


class RecoveryTests(unittest.TestCase):
    def test_spelling_and_agreement(self):
        spelling = Spelling()
        self.assertEqual(spelling.correct("my tranfer"), "my transfer")
        self.assertEqual(spelling.correct("ATM PIN"), "ATM PIN")
        original = {"suggestion_level": "review", "multiple_requests": False}
        repaired = {
            "suggested": "transfer",
            "multiple_requests": False,
            "evidence_score": 0.95,
            "scope_score": 0.9,
            "models": {"mlp": {"label": "transfer"}, "cnn": {"label": "transfer"}},
        }
        self.assertTrue(accept_recovery(original, repaired))
        self.assertFalse(
            accept_recovery(original | {"multiple_requests": True}, repaired)
        )
        self.assertFalse(accept_recovery(original, repaired | {"scope_score": 0.79}))
        self.assertFalse(
            accept_recovery(
                original, repaired | {"models": {"mlp": {"label": "transfer"}}}
            )
        )

    def test_mixed_requires_independent_support(self):
        def prediction(label, values):
            return {
                "suggested": [{"label": label}],
                "scores": [
                    {"label": name, "score": score} for name, score in values.items()
                ],
            }

        whole = prediction("joy", {"joy": 0.8, "fear": 0.2})
        left = prediction("joy", {"joy": 0.9})
        right = prediction("fear", {"fear": 0.8})
        self.assertEqual(mixed_families(whole, left, right), {"fear"})
        self.assertEqual(
            mixed_families(whole, left, prediction("fear", {"fear": 0.6})), set()
        )
        self.assertEqual(
            mixed_families(whole, left, prediction("neutral", {"neutral": 0.9})), set()
        )

    def test_release_mapping_checksums(self):
        self.assertEqual(
            digest(DESCRIPTIONS),
            "105e9fabae299da7e1035bd250cdb2fb9c3b00d6890982d89c1388c533009aab",
        )
        policy = json.loads(Path("docs/experiments/v7_seed42/topics.json").read_text())
        self.assertEqual(digest(GROUPS_PATH), policy["mapping_sha256"])


if __name__ == "__main__":
    unittest.main()
