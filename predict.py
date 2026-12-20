import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

TASKS = {"intent": 77, "emotion": 6}
ARCHITECTURES = ("cnn", "bilstm")
DEFAULT_ROOT = Path(__file__).resolve().parent / "runs" / "seed42"
MIN_SCORE = 0.70
MIN_MARGIN = 0.45
MAX_WORDS = 48
MAX_CHARS = 2000
BANKING_WORDS = re.compile(
    r"\b(?:bank(?:ing|s)?|card(?:s)?|account(?:s)?|transfer(?:s|red|ring)?|payment(?:s)?|"
    r"pay(?:ing|ment|ments)?|paid|refund(?:s|ed)?|cash|atm(?:s)?|pin|passcode|"
    r"balance|money|withdraw(?:al|als|ing)?|deposit(?:s|ed)?|transaction(?:s)?|"
    r"exchange|currency|currencies|contactless|top[ -]?up|debit|credit|beneficiary|"
    r"identity|verification|verify|cheque|charge(?:s|d)?|statement|revolut|visa|mastercard)\b",
    re.IGNORECASE,
)


def validate_message(message):
    if not isinstance(message, str) or not re.search(r"[A-Za-z]", message):
        raise ValueError("Enter an English message containing words.")
    message = message.strip()
    if len(message) > MAX_CHARS or len(message.split()) > MAX_WORDS:
        raise ValueError(f"Use at most {MAX_WORDS} words and {MAX_CHARS} characters.")
    return message


@lru_cache(maxsize=2)
def load_models(root):
    import keras

    root = Path(root)
    models = {}
    for task, count in TASKS.items():
        task_dir = root / task
        labels = json.loads((task_dir / "labels.json").read_text(encoding="utf-8"))
        if not isinstance(labels, list) or len(labels) != count or len(set(labels)) != count:
            raise ValueError(f"Invalid {task} label map.")
        models[task] = {}
        for architecture in ARCHITECTURES:
            model = keras.models.load_model(
                task_dir / architecture / "model.keras", compile=False,
            )
            if model.output_shape[-1] != count:
                raise ValueError(f"Unexpected output size for {task}/{architecture}.")
            models[task][architecture] = (model, labels)
    return models


def predict_message(message, root=DEFAULT_ROOT):
    import tensorflow as tf

    message = validate_message(message)
    result = {}
    text = tf.constant([message])
    for task, models in load_models(Path(root).resolve()).items():
        result[task] = {}
        for architecture, (model, labels) in models.items():
            probabilities = model(text, training=False).numpy()[0]
            if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                    or (probabilities > 1).any() or not np.isclose(probabilities.sum(), 1, atol=1e-4)):
                raise ValueError(f"Invalid scores from {task}/{architecture}.")
            top = probabilities.argsort()[-3:][::-1]
            result[task][architecture] = [
                {"label": labels[i], "score": float(probabilities[i])} for i in top
            ]
    return result


def review_predictions(message, predictions):
    message = validate_message(message)
    decisions = {}
    for task in TASKS:
        cnn, bilstm = (predictions[task][name] for name in ARCHITECTURES)
        label = cnn[0]["label"]
        if task == "intent" and not BANKING_WORDS.search(message):
            reason = "No clear banking context. The intent may be outside the supported domain."
        elif label != bilstm[0]["label"]:
            reason = "The two architectures disagree on the leading class."
        elif min(cnn[0]["score"], bilstm[0]["score"]) < MIN_SCORE:
            reason = "At least one model has a low leading score."
        elif min(cnn[0]["score"] - cnn[1]["score"], bilstm[0]["score"] - bilstm[1]["score"]) < MIN_MARGIN:
            reason = "At least one model has closely competing classes."
        else:
            reason = None
        decisions[task] = {
            "status": "review" if reason else "suggested",
            "label": None if reason else label,
            "reason": reason,
            "models": predictions[task],
        }
    return decisions


def analyze_message(message, root=DEFAULT_ROOT):
    message = validate_message(message)
    return review_predictions(message, predict_message(message, root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("message")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    try:
        print(json.dumps(analyze_message(args.message, args.root), indent=2))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Unable to analyze: {exc}\n")
