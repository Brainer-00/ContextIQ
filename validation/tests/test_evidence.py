import json
import unittest

import numpy as np

from training.data import normalized
from contextiq.emotion_base import FAMILIES, LABELS, MAPPING, family_select
from training.emotion_policy import group_truth
from contextiq.intent_base import DESCRIPTIONS, ranking, suggest
from training.scope_data import hard_negatives


class IntentEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.evidence = {
            "ids": [0, 1],
            "mlp": [0.65, 0.35],
            "cnn": [0.60, 0.40],
            "nli": [[0.90, 0.01, 0.09], [0.01, 0.98, 0.01]],
            "cosine": [0.4, 0.8],
            "domain": 0.9,
            "scope": 0.99,
            "raw_top": {"mlp": 0, "cnn": 0},
        }
        self.policy = {
            "blend": 0.25,
            "weights": [0.0] * 13,
            "bias": 6,
            "threshold": 0.95,
            "target_met": True,
        }

    def test_semantic_ranking_can_change_leading_candidate(self):
        self.assertEqual(ranking(self.evidence, 0)[0], 0)
        self.assertEqual(ranking(self.evidence, 0.25)[0], 1)
        self.assertEqual(suggest(self.evidence, self.policy)[0], 1)

    def test_gate_withholds_unsupported_suggestion(self):
        for evidence, updates in (
            (None, {}),
            ({"outside": True}, {}),
            (self.evidence, {"bias": 0}),
            (self.evidence, {"target_met": False}),
        ):
            self.assertEqual(suggest(evidence, self.policy | updates)[0], -1)

    def test_nonfinite_gate_scores_fail_closed(self):
        with self.assertRaises(ValueError):
            suggest(self.evidence, self.policy | {"bias": float("nan")})

    def test_descriptions_and_unknown_split_integrity(self):
        descriptions = json.loads(DESCRIPTIONS.read_text(encoding="utf-8"))
        self.assertEqual(len(descriptions), 77)
        self.assertTrue(
            all(isinstance(s, str) and s.strip() for s in descriptions.values())
        )
        splits = [
            {normalized(t) for t, _ in hard_negatives(s)}
            for s in ("train", "val", "test")
        ]
        for i, first in enumerate(splits):
            for second in splits[i + 1 :]:
                self.assertFalse(first & second)


class EmotionTests(unittest.TestCase):
    def test_every_fine_label_has_one_family(self):
        flat = [label for group in MAPPING.values() for label in group]
        self.assertCountEqual(flat, LABELS)
        fine = np.eye(len(LABELS), dtype=bool)
        grouped = group_truth(fine)
        np.testing.assert_array_equal(grouped.sum(axis=1), 1)
        self.assertTrue(grouped[LABELS.index("nervousness"), FAMILIES.index("fear")])

    def test_neutral_excluded_when_emotion_accepted(self):
        scores = np.zeros((1, len(FAMILIES)))
        scores[0, FAMILIES.index("neutral")] = 0.99
        scores[0, FAMILIES.index("fear")] = 0.98
        accepted = family_select(scores, [0.9] * len(FAMILIES))
        self.assertFalse(accepted[0, FAMILIES.index("neutral")])
        self.assertTrue(accepted[0, FAMILIES.index("fear")])
        self.assertFalse(family_select(scores, [1.01] * len(FAMILIES)).any())

    def test_invalid_emotion_scores_rejected(self):
        with self.assertRaises(ValueError):
            family_select(np.full((1, len(FAMILIES)), np.nan), [0.9] * len(FAMILIES))
