"""Local dashboard for the final intent and emotion analyzer."""

import logging
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ui.records import experiment_data

STATIC = Path(__file__).resolve().parent / "static"
DEFAULT_ROOT = Path("runs/v7_seed42")
ARTIFACTS = (
    "prior_intent.json",
    "intent.json",
    "clauses.json",
    "topics.json",
    "emotion_final.json",
    "emotion.json",
    "task_emotion.json",
    "intent_examples.npz",
    "emotion_weights.npz",
    "neutral_weights.npz",
    "task_emotion_weights.npz",
    "base/run.json",
    "base/intent_mlp.keras",
    "base/intent_cnn.keras",
)
log = logging.getLogger(__name__)


class Message(BaseModel):
    message: str = Field(max_length=4000)
    mode: Literal["balanced", "strict"] = "balanced"


def load_analyzer(root):
    from contextiq.analyzer import Analyzer

    return Analyzer(root)


def create_app(root=DEFAULT_ROOT):
    root = Path(root).resolve()
    app = FastAPI(title="ContextIQ", docs_url=None, redoc_url=None, openapi_url=None)
    lock = Lock()
    analyzer = None

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/favicon.ico")
    def favicon():
        return FileResponse(STATIC / "contextiq-mark.svg", media_type="image/svg+xml")

    @app.get("/api/status")
    def status():
        missing = [name for name in ARTIFACTS if not (root / name).is_file()]
        return {
            "models_present": not missing,
            "loaded": analyzer is not None,
            "missing": missing,
        }

    @app.post("/api/analyze")
    def prediction(body: Message):
        nonlocal analyzer
        text = body.message.strip()
        if not text:
            raise HTTPException(422, "Enter a message to analyze.")
        if any(not (root / name).is_file() for name in ARTIFACTS):
            raise HTTPException(
                503, "Extract the final model archive into runs/v7_seed42 and retry."
            )
        try:
            with lock:
                if analyzer is None:
                    analyzer = load_analyzer(root)
                return analyzer.analyze(text, body.mode)
        except Exception as exc:
            log.exception("Model inference failed")
            raise HTTPException(
                503,
                "Could not analyze the message. Check the saved models and pretrained asset cache.",
            ) from exc

    @app.get("/api/experiment")
    def experiment():
        try:
            return experiment_data()
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            log.exception("Experiment records are missing or inconsistent")
            raise HTTPException(
                503, "Saved evaluation records are unavailable."
            ) from exc

    app.mount("/assets", StaticFiles(directory=STATIC), name="assets")
    return app


app = create_app()


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Run ContextIQ locally.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(create_app(args.root), host="127.0.0.1", port=args.port)
