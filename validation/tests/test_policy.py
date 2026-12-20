import json
import tempfile
import unittest
from pathlib import Path

from contextiq.policy import domain_score, features, load_policy, policy_signature
from contextiq.predict import review_task
from validation.calibrate import choose_rules, fit_scope_filter


def leading(label, score=0.95):
    return [{"label": label, "score": score}, {"label": "alternative", "score": 1 - score}]


def candidates(cnn="pending_transfer", bilstm="pending_transfer", score=0.95):
    return {"cnn": leading(cnn, score), "bilstm": leading(bilstm, score)}


class ScopePolicyTests(unittest.TestCase):
    def test_scope_rejects_generic_banking_cue(self):
        gate = {"intercept": 0.0, "weights": {"library account": -4.0, "bank transfer": 4.0}}
        policy = {"gate": gate, "rules": {"mode": "consensus", "score": 0.7, "margin": 0.45, "domain": 0.7}}
        raw = candidates()
        self.assertIsNotNone(review_task("intent", "My library account", raw, 1)["label"])
        result = review_task("intent", "My library account", raw, 1, policy)
        self.assertIsNone(result["label"])
        self.assertIn("scope filter", result["reason"])
        self.assertEqual(result["models"], raw)
        self.assertEqual(review_task("intent", "My bank transfer", raw, 1, policy)["label"], "pending_transfer")
        emotion = review_task("emotion", "My library account", raw, 1, policy)
        self.assertIsNone(emotion["scope_score"])
        self.assertEqual(emotion["decision_mode"], "consensus")

    def test_cnn_rule_does_not_claim_agreement(self):
        policy = {"rules": {"mode": "cnn_primary", "score": 0.9, "margin": 0.6, "domain": 0.7}}
        raw = candidates(bilstm="other")
        result = review_task("intent", "My bank transfer", raw, 1, policy, 0.95)
        self.assertEqual(result["label"], "pending_transfer")
        self.assertEqual(result["decision_mode"], "cnn_primary")
        self.assertIsNone(review_task("intent", "My bank transfer", raw, 1, policy, 0.1)["label"])
        self.assertIsNone(review_task("intent", "My bank transfer", raw, 1, policy, 0.95)["reason"])

    def test_selection_uses_validation_tradeoff(self):
        rows = [("bank transfer", "pending_transfer", candidates(), 1, 0.99)] * 20
        rows += [("bank transfer", "pending_transfer", candidates(bilstm="other"), 1, 0.99)] * 10
        outside = [("library account", None, candidates(), 1, 0.01)] * 10
        rules, evidence = choose_rules(rows, outside)
        self.assertEqual(rules["mode"], "cnn_primary")
        self.assertEqual(evidence["selected_banking"]["coverage"], 1)
        self.assertEqual(evidence["selected_nonbanking"]["coverage"], 0)
        self.assertEqual(evidence["baseline_nonbanking"]["wrong"], 10)
        rules, _ = choose_rules([(text, expected, raw, known, 0.01) for text, expected, raw, known, _ in rows], outside)
        self.assertIsNone(rules)

    def test_fitted_gate_is_portable(self):
        gate = fit_scope_filter(["bank transfer pending", "bank card payment"] * 5,
                                ["weather forecast tomorrow", "library account login"] * 5)
        self.assertGreater(domain_score("bank transfer pending", gate), 0.5)
        self.assertLess(domain_score("weather forecast tomorrow", gate), 0.5)
        self.assertEqual(features("Bank bank!"), ("bank", "bank bank"))

    def test_policy_cannot_be_used_with_changed_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.addCleanup(load_policy.cache_clear)
            for relative in ("settings.json", "intent/labels.json", "intent/cnn/model.keras", "intent/bilstm/model.keras"):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture")
            payload = {"signature": policy_signature(root),
                       "rules": {"mode": "consensus", "score": .7, "margin": .45, "domain": .7},
                       "gate": {"intercept": 0., "weights": {"bank": 1.}}}
            (root / "intent_policy.json").write_text(json.dumps(payload))
            self.assertEqual(load_policy(root), payload)
            (root / "intent/cnn/model.keras").write_text("changed")
            load_policy.cache_clear()
            with self.assertRaisesRegex(ValueError, "outdated"):
                load_policy(root)


if __name__ == "__main__":
    unittest.main()
