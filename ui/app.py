"""Local dashboard for the current DBpedia experiment."""
import json
import logging
from pathlib import Path
from threading import Lock

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from contextiq.v4.data import LABELS, digest
from contextiq.v4.predict import analyze, load_run

STATIC = Path(__file__).resolve().parent / "static"
DEFAULT_ROOT = Path("runs/v4_seed42")
MODELS = ("mlp", "cnn")
log = logging.getLogger(__name__)


class Message(BaseModel):
    message: str = Field(max_length=4000)


def experiment_data(root):
    run_file = root / "run.json"
    run = json.loads(run_file.read_text(encoding="utf-8"))
    benchmark = json.loads((root / "benchmark.json").read_text(encoding="utf-8"))
    if (run["version"] != 4 or tuple(run["labels"]) != LABELS
            or benchmark["run_sha256"] != digest(run_file)
            or set(run["models"]) != set(MODELS) or set(benchmark["models"]) != set(MODELS)):
        raise ValueError("Mismatched experiment records.")
    total = run["audit"]["test"]["count"]
    for name in MODELS:
        if digest(root / f"{name}.keras") != run["models"][name]["sha256"]:
            raise ValueError("Model does not match the benchmark run.")
        model = benchmark["models"][name]
        matrix = np.asarray(model["confusion_matrix"])
        counts = run["audit"]["test"]["class_counts"]
        if (matrix.shape != (14, 14) or not np.issubdtype(matrix.dtype, np.integer)
                or (matrix < 0).any() or matrix.sum() != total
                or not np.array_equal(matrix.sum(axis=1), [counts[str(i)] for i in range(14)])
                or not np.isclose(matrix.trace() / total, model["test"]["accuracy"], atol=1e-8)):
            raise ValueError("Invalid confusion matrix.")
    for name in (*MODELS, "agreement", "consensus"):
        result = benchmark["models"][name] if name in MODELS else benchmark[name]
        metrics = result["test"]
        if metrics["known_total"] != total or not all(
            0 <= metrics[k] <= 1 for k in ("coverage", "correct_rate", "unknown_rejection")):
            raise ValueError("Invalid review metrics.")
    return {"run": run, "benchmark": benchmark}


def create_app(root=DEFAULT_ROOT):
    root = Path(root).resolve()
    app = FastAPI(title="ContextIQ", docs_url=None, redoc_url=None)
    lock = Lock()

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/status")
    def status():
        return {"models_present": all((root / name).is_file()
                                      for name in ("run.json", "mlp.keras", "cnn.keras"))}

    @app.post("/api/analyze")
    def prediction(body: Message):
        text = body.message.strip()
        if not text or len(text.split()) > 96 or not any(c.isalpha() for c in text):
            raise HTTPException(422, "Enter an English description of one entity (1–96 words).")
        try:
            with lock:
                return analyze(text, root)
        except Exception as exc:
            log.exception("Model inference failed")
            raise HTTPException(503, "Model files could not be loaded or evaluated. Check the saved run.") from exc

    @app.get("/api/experiment")
    def experiment():
        try:
            return experiment_data(root)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            log.exception("Experiment records are missing or inconsistent")
            raise HTTPException(503, "Run the V4 benchmark for this model run to view its results.") from exc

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
    root = args.root.resolve()
    if all((root / name).is_file() for name in ("run.json", "mlp.keras", "cnn.keras")):
        print("Checking saved models…", flush=True)
        load_run(root)
    uvicorn.run(create_app(root), host="127.0.0.1", port=args.port)
