import logging
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from contextiq.experiment import experiment_data
from contextiq.predict import ARCHITECTURES, DEFAULT_ROOT, MAX_CHARS, TASKS, analyze_message, validate_message

STATIC = Path(__file__).resolve().parent / "static"
log = logging.getLogger(__name__)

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
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Run ContextIQ locally.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    root = parser.parse_args().root.resolve()

    paths = [root / task / arch / "model.keras" for task in TASKS for arch in ARCHITECTURES]
    if all(path.is_file() for path in paths):
        try:
            print("Loading saved models…", flush=True)
            analyze_message("My bank transfer is pending.", root)
        except Exception as exc:
            log.exception("Startup model check failed")
            raise SystemExit("Model startup failed. Run python -m validation.preflight for details.") from exc
    uvicorn.run(create_app(root), host="127.0.0.1", port=8000)
