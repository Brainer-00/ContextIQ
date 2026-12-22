import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path("runs/v4_seed42")


@unittest.skipUnless(
    importlib.util.find_spec("fastapi") and importlib.util.find_spec("httpx"),
    "Optional UI dependencies unavailable",
)
class UITests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from ui.app import create_app

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.client = TestClient(create_app(self.root))

    def test_page_and_missing_artifacts(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("DBpedia-14", page.text)
        self.assertNotIn("BiLSTM", page.text)
        for asset in ("style.css", "app.js", "theme.js", "logo.svg"):
            self.assertEqual(self.client.get("/assets/" + asset).status_code, 200)
        self.assertFalse(self.client.get("/api/status").json()["models_present"])
        with self.assertLogs("ui.app", level="ERROR"):
            self.assertEqual(self.client.get("/api/experiment").status_code, 503)
        for text in ("!!!", "hello " * 97, "a" * 4001):
            self.assertEqual(
                self.client.post("/api/analyze", json={"message": text}).status_code,
                422,
            )

    def test_analysis_passes_consensus_through(self):
        expected = {
            "mlp": {},
            "cnn": {},
            "consensus": {"status": "review", "suggestion": None},
        }
        with patch("ui.app.analyze", return_value=expected) as mock:
            response = self.client.post(
                "/api/analyze", json={"message": "A plant grows here."}
            )
        self.assertEqual(response.json(), expected)
        mock.assert_called_once_with("A plant grows here.", self.root.resolve())

    def test_inference_error_is_not_exposed(self):
        with patch("ui.app.analyze", side_effect=ValueError("private error")):
            with self.assertLogs("ui.app", level="ERROR"):
                result = self.client.post(
                    "/api/analyze", json={"message": "A plant grows here."}
                )
        self.assertEqual(result.status_code, 503)
        self.assertNotIn("private error", result.text)

    @unittest.skipUnless(
        (ROOT / "benchmark.json").is_file(), "V4 benchmark unavailable"
    )
    def test_saved_experiment_and_stale_records(self):
        from ui.app import experiment_data

        for name in ("run.json", "benchmark.json", "mlp.keras", "cnn.keras"):
            shutil.copy(ROOT / name, self.root / name)
        data = experiment_data(self.root)
        self.assertEqual(len(data["run"]["labels"]), 14)
        self.assertEqual(set(data["benchmark"]["models"]), {"mlp", "cnn"})
        self.assertIn("consensus", data["benchmark"])
        path = self.root / "benchmark.json"
        changed = json.loads(path.read_text(encoding="utf-8"))
        changed["models"]["cnn"]["test"]["accuracy"] = 0.1
        path.write_text(json.dumps(changed), encoding="utf-8")
        with self.assertRaises(ValueError):
            experiment_data(self.root)


if __name__ == "__main__":
    unittest.main()
