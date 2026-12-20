import importlib.util
import unittest

from predict import ARCHITECTURES, DEFAULT_ROOT, TASKS, analyze_message, review_predictions, validate_message


def candidates(name, score, second=0.1):
    return [{"label": name, "score": score}, {"label": "alternative", "score": second}]


def predictions(first="pending_transfer", second="pending_transfer", score=0.95, runner_up=0.03):
    return {
        "intent": {"cnn": candidates(first, score, runner_up), "bilstm": candidates(second, score, runner_up)},
        "emotion": {"cnn": candidates("anger", score, runner_up), "bilstm": candidates("anger", score, runner_up)},
    }


class ReviewTests(unittest.TestCase):
    def test_agreement_suggests_class(self):
        result = review_predictions("My bank transfer is pending", predictions())
        self.assertEqual(result["intent"]["label"], "pending_transfer")
        self.assertEqual(result["emotion"]["label"], "anger")

    def test_out_of_domain_high_scores_are_withheld(self):
        result = review_predictions("What is the weather tomorrow?", predictions())
        self.assertEqual(result["intent"]["status"], "review")
        self.assertIsNone(result["intent"]["label"])
        self.assertEqual(result["intent"]["models"]["cnn"][0]["label"], "pending_transfer")

    def test_disagreement_and_low_scores(self):
        for raw in (predictions(second="cancel_transfer"), predictions(score=0.6)):
            self.assertIsNone(review_predictions("My bank transfer", raw)["intent"]["label"])

    def test_competing_scores(self):
        raw = predictions(score=0.71, runner_up=0.29)
        self.assertIsNone(review_predictions("My bank transfer", raw)["intent"]["label"])

    def test_invalid_messages(self):
        for message in ("", "123", "!!!", "word " * 49, "a" * 2001):
            with self.assertRaises(ValueError):
                validate_message(message)
        self.assertEqual(validate_message(" My card "), "My card")


@unittest.skipUnless(
    importlib.util.find_spec("tensorflow") and all(
        (DEFAULT_ROOT / task / arch / "model.keras").is_file()
        for task in TASKS for arch in ARCHITECTURES
    ), "Requires TensorFlow and the preserved trained models",
)
class SavedModelTests(unittest.TestCase):
    def test_saved_models_with_new_scenarios(self):
        for message in (
            "I am furious that my bank transfer is still pending.",
            "The cash machine charged me but didn't dispense cash.",
            "I am terrified that my bank card has been stolen.",
            "What is the weather like tomorrow?",
        ):
            result = analyze_message(message)
            for task, decision in result.items():
                for architecture, candidates in decision["models"].items():
                    self.assertEqual(len(candidates), 3)
                    self.assertTrue(all(0 <= c["score"] <= 1 for c in candidates))
                    self.assertGreaterEqual(candidates[0]["score"], candidates[1]["score"])
                if decision["status"] == "review":
                    self.assertIsNone(decision["label"])
        self.assertIsNone(result["intent"]["label"])
