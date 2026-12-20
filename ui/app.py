import csv
import json
import logging
import math
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from predict import ARCHITECTURES, DEFAULT_ROOT, MAX_CHARS, TASKS, analyze_message, validate_message

STATIC = Path(__file__).resolve().parent / "static"
log = logging.getLogger(__name__)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


SCORE_FIELDS = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
COST_FIELDS = ("test_loss", "parameters", "training_seconds", "epochs", "cpu_inference_ms", "model_mb")


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def number(value, low=0, high=math.inf):
    value = float(value)
    require(math.isfinite(value) and low <= value <= high, "Invalid numeric experiment value")
    return value


def experiment_data(root):
    settings = read_json(root / "settings.json")
    metrics = read_csv(root / "metrics.csv")
    pairs = {(task, arch) for task in TASKS for arch in ARCHITECTURES}
    require(len(metrics) == len(pairs) and {(r["task"], r["architecture"]) for r in metrics} == pairs,
            "Expected exactly one result per task and architecture")
    by_model = {(r["task"], r["architecture"]): r for r in metrics}
    for row in metrics:
        require(int(row["seed"]) == settings["seed"], "Run seed mismatch")
        for field in SCORE_FIELDS:
            row[field] = number(row[field], high=1)
        for field in COST_FIELDS:
            row[field] = number(row[field])
        for field in ("parameters", "epochs"):
            require(row[field] >= 1 and row[field].is_integer(), "Invalid count")
            row[field] = int(row[field])

    data = {"metrics": metrics, "settings": settings, "tasks": {}}
    for task, class_count in TASKS.items():
        directory = root / task
        labels = read_json(directory / "labels.json")
        counts = read_csv(directory / "class_counts.csv")
        audit = read_json(directory / "split_audit.json")
        require(isinstance(labels, list) and len(labels) == class_count and
                all(isinstance(label, str) and label for label in labels) and len(set(labels)) == class_count,
                "Invalid labels")
        require([r[""] for r in counts] == labels, "Class counts do not match labels")
        for split in ("train", "validation", "test"):
            for row in counts:
                row[split] = int(row[split])
                require(row[split] >= 0, "Negative class count")
            require(sum(r[split] for r in counts) == audit[split]["kept"] > 0, "Split count mismatch")
        entry = {"counts": counts, "audit": audit, "models": {}}
        for architecture in ARCHITECTURES:
            path = directory / architecture
            result = by_model[task, architecture]
            matrix = read_csv(path / "confusion_matrix.csv")
            require([r[""] for r in matrix] == labels, "Confusion matrix rows do not match labels")
            require(all(set(r) == set(labels) | {""} for r in matrix), "Invalid confusion matrix columns")
            cells = [[int(row[label]) for label in labels] for row in matrix]
            require(all(v >= 0 for row in cells for v in row), "Negative confusion matrix cell")
            require([sum(row) for row in cells] == [r["test"] for r in counts], "Confusion matrix support mismatch")
            accuracy = sum(row[i] for i, row in enumerate(cells)) / audit["test"]["kept"]
            require(math.isclose(accuracy, result["accuracy"], abs_tol=1e-8), "Confusion matrix accuracy mismatch")
            report = read_json(path / "classification_report.json")
            for i, label in enumerate(labels):
                row = report[label]
                true_positive = cells[i][i]
                predicted = sum(r[i] for r in cells)
                support = counts[i]["test"]
                precision = true_positive / predicted if predicted else 0
                recall = true_positive / support if support else 0
                f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
                require(row["support"] == support and all(
                    math.isclose(number(row[key], high=1), expected, abs_tol=1e-8)
                    for key, expected in (("precision", precision), ("recall", recall), ("f1-score", f1))
                ), "Class report mismatch")
            for field, key in (("macro_precision", "precision"), ("macro_recall", "recall"), ("macro_f1", "f1-score")):
                expected = sum(report[label][key] for label in labels) / class_count
                require(math.isclose(result[field], expected, abs_tol=1e-8), "Macro score mismatch")
            history = read_csv(path / "history.csv")
            require(len(history) == result["epochs"] <= settings["epochs"], "Training history length mismatch")
            for row in history:
                for field in ("accuracy", "val_accuracy", "loss", "val_loss"):
                    row[field] = number(row[field], high=1 if "accuracy" in field else math.inf)
            confusions = sorted(
                ({"actual": labels[i], "predicted": labels[j], "count": v}
                 for i, row in enumerate(cells) for j, v in enumerate(row) if i != j and v),
                key=lambda item: item["count"], reverse=True,
            )
            entry["models"][architecture] = {
                "history": history, "report": {label: report[label] for label in labels},
                "confusions": confusions[:8],
            }
        data["tasks"][task] = entry
    return data


class Message(BaseModel):
    message: str = Field(max_length=MAX_CHARS)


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
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            log.exception("Experiment files unavailable")
            raise HTTPException(503, "Evaluation files are missing or inconsistent. Check the saved run and terminal.") from exc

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
