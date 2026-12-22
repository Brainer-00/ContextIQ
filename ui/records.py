"""Read the archived measurements for the neural-head comparison."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "docs" / "experiments"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def experiment_data():
    base, final = EXPERIMENTS / "v5_seed42", EXPERIMENTS / "v7_seed42"
    run = read(base / "run.json")
    task = run["tasks"]["intent"]
    labels = task["labels"]
    splits = {
        k: v["count"] for k, v in run["manifest"]["tasks"]["intent"]["splits"].items()
    }
    raw = read(base / "live_intent.json")["test"]["models"]
    intent = read(final / "intent.json")
    groups = read(ROOT / "contextiq" / "intent_groups.json")
    if (
        len(labels) != 77
        or sorted(labels) != sorted(x for g in groups.values() for x in g)
        or intent["labels"] != labels
        or intent["base_model_sha256"]
        != {k: v["sha256"] for k, v in task["models"].items()}
    ):
        raise ValueError("Inconsistent reference experiment")
    models = {}
    for name in ("mlp", "cnn"):
        result, spec = raw[name], task["models"][name]
        matrix = np.asarray(result["confusion_matrix"])
        if (
            matrix.shape != (77, 77)
            or not np.issubdtype(matrix.dtype, np.integer)
            or (matrix < 0).any()
            or matrix.sum() != splits["test"]
            or not np.all(matrix.sum(axis=1) == 40)
        ):
            raise ValueError("Invalid reference confusion matrix")
        diagonal = matrix.diagonal()
        f1 = (
            2 * diagonal / np.maximum(matrix.sum(axis=0) + matrix.sum(axis=1), 1)
        ).mean()
        if not np.isclose(
            diagonal.sum() / matrix.sum(), result["accuracy"]
        ) or not np.isclose(f1, result["macro_f1"]):
            raise ValueError("Reference metrics do not match matrix")
        models[name] = result | {
            k: spec[k] for k in ("parameters", "seconds", "history")
        }
    return {
        "seed": run["seed"],
        "labels": labels,
        "groups": groups,
        "splits": splits,
        "models": models,
        "exact": {
            "balanced": intent["test"]["balanced"]["v7"],
            "strict": intent["test"]["strict"]["v6"],
        },
        "topics": read(final / "topics.json")["test"],
        "emotion": read(final / "emotion_general.json")["test"],
        "system": read(final / "final_system.json")["summary"]["final"],
        "stress": read(final / "final_stress.json")["summary"],
        "spelling": read(final / "spelling_evaluation.json")["results"]["test"],
        "neutral": {
            k: v["support"]
            for k, v in read(final / "emotion_guard.json")["results"]["test"].items()
        },
        "mixed": read(final / "mixed_emotion.json")["results"]["test"],
        "emotion_training": read(final / "emotion_final.json")["training_counts"],
    }
