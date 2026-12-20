import csv
import json
import logging
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from predict import ARCHITECTURES, DEFAULT_ROOT, TASKS, analyze_message, validate_message

STATIC = Path(__file__).resolve().parent / "static"
log = logging.getLogger(__name__)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def experiment_data(root):
    data = {"metrics": read_csv(root / "metrics.csv"), "settings": read_json(root / "settings.json"), "tasks": {}}
    for task in TASKS:
        directory = root / task
        entry = {
            "counts": read_csv(directory / "class_counts.csv"),
            "audit": read_json(directory / "split_audit.json"),
            "models": {},
        }
        for architecture in ARCHITECTURES:
            path = directory / architecture
            matrix = read_csv(path / "confusion_matrix.csv")
            confusions = sorted(
                ({"actual": row[""], "predicted": label, "count": int(value)}
                 for row in matrix for label, value in row.items()
                 if label and label != row[""] and int(value)),
                key=lambda item: item["count"], reverse=True,
            )
            entry["models"][architecture] = {
                "history": read_csv(path / "history.csv"),
                "report": read_json(path / "classification_report.json"),
                "confusions": confusions[:8],
            }
        data["tasks"][task] = entry
    return data


class Message(BaseModel):
    message: str = Field(max_length=2000)


def create_app(root=DEFAULT_ROOT):
    root = Path(root).resolve()
    app = FastAPI(title="ContextIQ", docs_url=None, redoc_url=None)
    lock = Lock()

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/status")
    def status():
        paths = [root / task / "labels.json" for task in TASKS]
        paths += [root / task / arch / "model.keras" for task in TASKS for arch in ARCHITECTURES]
        return {"models_present": all(path.is_file() for path in paths)}

    @app.post("/api/analyze")
    def analyze(body: Message):
        try:
            message = validate_message(body.message)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            with lock:
                return analyze_message(message, root)
        except Exception as exc:
            log.exception("Model inference failed")
            raise HTTPException(503, "Model files could not be loaded or evaluated. Check the saved run and terminal.") from exc

    @app.get("/api/experiment")
    def experiment():
        try:
            return experiment_data(root)
        except (OSError, ValueError, KeyError) as exc:
            log.exception("Experiment files unavailable")
            raise HTTPException(503, "Evaluation files unavailable. Extract the saved run into runs/seed42.") from exc

    @app.get("/api/confusion/{task}/{architecture}")
    def confusion(task: str, architecture: str):
        if task not in TASKS or architecture not in ARCHITECTURES:
            raise HTTPException(404, "Unknown model.")
        path = root / task / architecture / "confusion_matrix.png"
        if not path.is_file():
            raise HTTPException(404, "Confusion matrix unavailable.")
        return FileResponse(path)

    app.mount("/assets", StaticFiles(directory=STATIC), name="assets")
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
