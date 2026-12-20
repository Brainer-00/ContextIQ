import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from predict import DEFAULT_ROOT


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
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertFalse(self.client.get("/api/status").json()["models_present"])
        with self.assertLogs("ui.app", level="ERROR"):
            self.assertEqual(self.client.get("/api/experiment").status_code, 503)
        self.assertEqual(self.client.get("/api/confusion/invalid/cnn").status_code, 404)
        self.assertEqual(self.client.post("/api/analyze", json={"message": "!!!"}).status_code, 422)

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
        self.assertEqual(client.get("/api/confusion/intent/cnn").status_code, 200)
