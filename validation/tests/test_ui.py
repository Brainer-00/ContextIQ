import importlib.util
import tempfile
import shutil
import csv
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from contextiq.predict import DEFAULT_ROOT


@unittest.skipUnless(
    importlib.util.find_spec("fastapi") and importlib.util.find_spec("httpx"),
    "Optional UI dependencies are not installed",
)
class UITests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from ui.app import create_app

        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.client = TestClient(create_app(Path(self.folder.name)))

    def test_missing_artifacts_and_invalid_input(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertNotIn("sidebar-foot", page.text)
        self.assertNotIn("Local inference", page.text)
        for emotion in ("joy", "sadness", "anger", "fear", "love", "surprise", "review"):
            self.assertIn(f'id="i-emotion-{emotion}"', page.text)
        for asset in ("style.css", "app.js", "theme.js", "logo.svg"):
            self.assertEqual(self.client.get(f"/assets/{asset}").status_code, 200)
        self.assertFalse(self.client.get("/api/status").json()["models_present"])
        with self.assertLogs("ui.app", level="ERROR"):
            self.assertEqual(self.client.get("/api/experiment").status_code, 503)
        self.assertEqual(self.client.get("/api/confusion/invalid/cnn").status_code, 404)
        for message in ("!!!", "hello " * 49, "a" * 2001):
            self.assertEqual(self.client.post("/api/analyze", json={"message": message}).status_code, 422)
        self.assertEqual(self.client.post("/api/analyze", json={}).status_code, 422)

    def test_analyze_error_recovery(self):
        with patch("ui.app.analyze_message", side_effect=ValueError("test failure")):
            with self.assertLogs("ui.app", level="ERROR"):
                response = self.client.post("/api/analyze", json={"message": "My card is blocked"})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("test failure", response.text)

    @unittest.skipUnless((DEFAULT_ROOT / "metrics.csv").is_file(), "Saved experiment not available")
    def test_saved_evaluation_files(self):
        from fastapi.testclient import TestClient
        from ui.app import create_app

        client = TestClient(create_app())
        data = client.get("/api/experiment").json()
        self.assertEqual(len(data["metrics"]), 4)
        self.assertEqual(len(data["tasks"]["intent"]["counts"]), 77)
        self.assertEqual(len(data["tasks"]["emotion"]["counts"]), 6)
        for task in ("intent", "emotion"):
            entry = data["tasks"][task]
            self.assertEqual(sum(entry["reliability"]["outcomes"].values()), entry["audit"]["test"]["kept"])
            self.assertEqual(len(entry["models"]["cnn"]["matrix"]), len(entry["counts"]))
            self.assertNotIn("misclassified", entry)
        self.assertIn("review_evaluation", data)
        self.assertEqual(client.get("/api/confusion/intent/cnn").status_code, 200)

    def test_analyze_success_passes_review_result(self):
        message = "My bank transfer is pending"
        expected = {"intent": {"status": "review", "label": None}, "emotion": {"status": "review", "label": None}}
        with patch("ui.app.analyze_message", return_value=expected) as analyze:
            response = self.client.post("/api/analyze", json={"message": message})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected)
        analyze.assert_called_once_with(message, Path(self.folder.name).resolve())

    @unittest.skipUnless((DEFAULT_ROOT / "metrics.csv").is_file(), "Saved experiment not available")
    def test_inconsistent_metrics_are_rejected(self):
        root = Path(self.folder.name)
        shutil.copytree(DEFAULT_ROOT, root, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.keras", "*.png", "misclassified.csv"))
        path = root / "metrics.csv"
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        rows[0]["accuracy"] = "0.99"
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        with self.assertLogs("ui.app", level="ERROR"):
            response = self.client.get("/api/experiment")
        self.assertEqual(response.status_code, 503)

    @unittest.skipUnless((DEFAULT_ROOT / "metrics.csv").is_file(), "Saved experiment not available")
    def test_stale_supplemental_results_are_not_displayed(self):
        from contextiq.reliability import decision_summary

        root = Path(self.folder.name)
        shutil.copytree(DEFAULT_ROOT, root, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.keras", "*.png"))
        original = self.client.get("/api/experiment").json()
        review = {}
        for task, entry in original["tasks"].items():
            review[task] = {"fingerprints_verified": False}
            for split in ("validation", "test"):
                total = entry["audit"][split]["kept"]
                review[task][split] = {**decision_summary([None] * total, ["example"] * total), "invalid_inputs": 0}
            review[task]["test"]["observed_matrices"] = {arch: entry["models"][arch]["matrix"] for arch in ("cnn", "bilstm")}
        review["intent"]["test"]["baseline"] = decision_summary([None] * review["intent"]["test"]["total"], ["label"] * review["intent"]["test"]["total"])
        review["intent"]["nonbanking"] = {"baseline": decision_summary(["label", None], [None, None]),
                                             "active": decision_summary([None, None], [None, None])}
        file = root / "review_results.json"
        signature = {"test": "matching"}
        file.write_text(json.dumps({"signature": signature, "results": review}), encoding="utf-8")
        with patch("contextiq.experiment.source_signature", return_value=signature):
            response = self.client.get("/api/experiment")
            supplemental = response.json()["review_evaluation"]["review_results"]
            self.assertIsNotNone(supplemental)
            self.assertEqual(supplemental["intent"]["nonbanking"]["active"]["reviewed"], 2)
            self.assertIn("baseline", supplemental["intent"]["test"])
            for task in review:
                self.assertTrue(supplemental[task]["reproduction"]["cnn"]["matches_saved"])
                self.assertEqual(supplemental[task]["test"]["total"], review[task]["test"]["total"])
                self.assertNotIn("observed_matrices", supplemental[task]["test"])
        with patch("contextiq.experiment.source_signature", return_value={"test": "different"}):
            response = self.client.get("/api/experiment")
            self.assertIsNone(response.json()["review_evaluation"]["review_results"])

    @unittest.skipUnless((DEFAULT_ROOT / "metrics.csv").is_file(), "Saved experiment not available")
    def test_corrupted_error_records_are_rejected(self):
        root = Path(self.folder.name)
        shutil.copytree(DEFAULT_ROOT, root, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.keras", "*.png"))
        path = root / "intent" / "cnn" / "misclassified.csv"
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows[1:])
        with self.assertLogs("ui.app", level="ERROR"):
            response = self.client.get("/api/experiment")
        self.assertEqual(response.status_code, 503)
