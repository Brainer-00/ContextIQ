import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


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

    def artifacts(self):
        from ui.app import ARTIFACTS

        for name in ARTIFACTS:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    def test_page_and_missing_artifacts(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Message analyzer", page.text)
        self.assertNotIn("DBpedia", page.text)
        for asset in (
            "style.css",
            "app.js",
            "theme.js",
            "contextiq-mark.svg",
            "research.js",
            "components.js",
            "examples.json",
        ):
            self.assertEqual(self.client.get("/assets/" + asset).status_code, 200)
        self.assertEqual(
            self.client.get("/favicon.ico").content,
            self.client.get("/assets/contextiq-mark.svg").content,
        )
        self.assertFalse(self.client.get("/api/status").json()["models_present"])
        self.assertEqual(
            self.client.post("/api/analyze", json={"message": "hello"}).status_code, 503
        )
        for body in (
            {"message": "  "},
            {"message": "a" * 4001},
            {"message": "hello", "mode": "unknown"},
        ):
            self.assertEqual(
                self.client.post("/api/analyze", json=body).status_code, 422
            )

    def test_examples_have_unique_titles_and_valid_messages(self):
        from validation.demo import EXPECTED

        response = self.client.get("/assets/examples.json")
        self.assertEqual(response.status_code, 200)
        examples = json.loads(response.content)
        self.assertEqual(len(examples), len(EXPECTED))
        self.assertEqual({e["title"] for e in examples}, set(EXPECTED))
        for example in examples:
            self.assertTrue(example["message"].strip())
            self.assertLessEqual(len(example["message"]), 4000)

    def test_analysis_passes_mode_and_reuses_model(self):
        self.artifacts()
        result = {
            "intent": {"suggestion_level": "review"},
            "emotion": {"suggested": []},
        }
        analyzer = Mock()
        analyzer.analyze.return_value = result
        with patch("ui.app.load_analyzer", return_value=analyzer) as load:
            for mode in ("balanced", "strict"):
                response = self.client.post(
                    "/api/analyze", json={"message": "  Test text. ", "mode": mode}
                )
                self.assertEqual(response.json(), result)
                analyzer.analyze.assert_called_with("Test text.", mode)
        load.assert_called_once_with(self.root.resolve())
        self.assertTrue(self.client.get("/api/status").json()["loaded"])

    def test_inference_error_is_not_exposed(self):
        self.artifacts()
        with patch("ui.app.load_analyzer", side_effect=ValueError("private error")):
            with self.assertLogs("ui.app", level="ERROR"):
                result = self.client.post(
                    "/api/analyze", json={"message": "A plant grows here."}
                )
        self.assertEqual(result.status_code, 503)
        self.assertNotIn("private error", result.text)

    def test_reference_records_without_local_weights(self):
        res = self.client.get("/api/experiment")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(len(data["labels"]), 77)
        self.assertEqual(data["splits"]["test"], 3080)
        self.assertEqual(set(data["models"]), {"mlp", "cnn"})
        self.assertEqual(data["exact"]["strict"]["wrong_accepted"], 9)
        self.assertEqual(data["system"]["unknown_rejected"], 33)


if __name__ == "__main__":
    unittest.main()
