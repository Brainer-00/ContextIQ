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
MIN_KNOWN_FRACTION = 0.60
BANKING_WORDS = re.compile(
    r"\b(?:bank(?:ing|s)?|card(?:s)?|account(?:s)?|transfer(?:s|red|ring)?|payment(?:s)?|"
    r"pay(?:ing|ment|ments)?|paid|refund(?:s|ed)?|cash|atm(?:s)?|pin|passcode|"
    r"balance|money|withdraw(?:al|als|ing)?|deposit(?:s|ed)?|transaction(?:s)?|"
    r"exchange|currency|currencies|contactless|top[ -]?up|debit|credit|beneficiary|"
    r"identity|verification|verify|cheque|charge(?:s|d|back)?|statement|revolut|visa|mastercard|"
    r"iban|bic|swift|otp|cashpoint|overdraft|fee(?:s)?|recipient)\b",
    re.IGNORECASE,
)


def validate_message(message):
    if not isinstance(message, str) or not re.search(r"[A-Za-z]", message):
        raise ValueError("Enter an English message containing words.")
    if len(message) > MAX_CHARS or len(message.split()) > MAX_WORDS:
        raise ValueError(f"Use at most {MAX_WORDS} words and {MAX_CHARS} characters.")
    return " ".join(message.split())


@lru_cache(maxsize=2)
def load_models(root):
    import keras

    root = Path(root)
    models = {}
    for task, count in TASKS.items():
        task_dir = root / task
        labels = json.loads((task_dir / "labels.json").read_text(encoding="utf-8"))
        if (not isinstance(labels, list) or len(labels) != count
                or any(not isinstance(label, str) or not label for label in labels)
                or len(set(labels)) != count):
            raise ValueError(f"Invalid {task} label map.")
        models[task] = {}
        vocabulary = None
        for architecture in ARCHITECTURES:
            model = keras.models.load_model(
                task_dir / architecture / "model.keras", compile=False,
            )
            if model.output_shape[-1] != count:
                raise ValueError(f"Unexpected output size for {task}/{architecture}.")
            vectorizers = [layer for layer in model.layers if isinstance(layer, keras.layers.TextVectorization)]
            if len(vectorizers) != 1 or not any(
                isinstance(layer, keras.Model) and layer.name == architecture for layer in model.layers
            ):
                raise ValueError(f"Unexpected model structure for {task}/{architecture}.")
            vectorizer = vectorizers[0]
            config = vectorizer.get_config()
            if (config["output_sequence_length"], config["output_mode"], config["standardize"], config["split"]) != (
                MAX_WORDS, "int", "lower_and_strip_punctuation", "whitespace"
            ):
                raise ValueError(f"Unexpected preprocessing for {task}/{architecture}.")
            current_vocabulary = vectorizer.get_vocabulary()
            if vocabulary is not None and current_vocabulary != vocabulary:
                raise ValueError(f"Vocabulary mismatch for {task}.")
            vocabulary = current_vocabulary
            models[task][architecture] = (model, labels, vectorizer)
    return models


def vocabulary_coverage(tokens):
    tokens = np.asarray(tokens)
    nonpadding = tokens[tokens != 0]
    return float(np.mean(nonpadding != 1)) if nonpadding.size else 0.0


def predict_message(message, root=DEFAULT_ROOT):
    message = validate_message(message)

    import tensorflow as tf
    result, coverage = {}, {}
    text = tf.constant([message])
    for task, models in load_models(Path(root).resolve()).items():
        result[task] = {}
        vectorizer = models[ARCHITECTURES[0]][2]
        coverage[task] = vocabulary_coverage(vectorizer(text).numpy())
        for architecture, (model, labels, _) in models.items():
            probabilities = model(text, training=False).numpy()[0]
            if (probabilities.shape != (len(labels),) or not np.isfinite(probabilities).all() or (probabilities < 0).any()
                    or (probabilities > 1).any() or not np.isclose(probabilities.sum(), 1, atol=1e-4)):
                raise ValueError(f"Invalid scores from {task}/{architecture}.")
            top = probabilities.argsort()[-3:][::-1]
            result[task][architecture] = [
                {"label": labels[i], "score": float(probabilities[i])} for i in top
            ]
    return result, coverage


def review_predictions(message, predictions, coverage):
    message = validate_message(message)
    decisions = {}
    for task in TASKS:
        cnn, bilstm = (predictions[task][name] for name in ARCHITECTURES)
        label = cnn[0]["label"]
        if not 0 <= coverage[task] <= 1:
            raise ValueError(f"Invalid vocabulary coverage for {task}.")
        if coverage[task] < MIN_KNOWN_FRACTION:
            reason = "Too many words are unfamiliar to the training vocabulary."
        elif task == "intent" and not BANKING_WORDS.search(message):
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
            "vocabulary_coverage": coverage[task],
        }
    return decisions


def analyze_message(message, root=DEFAULT_ROOT):
    message = validate_message(message)
    predictions, coverage = predict_message(message, root)
    return review_predictions(message, predictions, coverage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("message")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    try:
        print(json.dumps(analyze_message(args.message, args.root), indent=2))
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(1, f"Unable to analyze: {exc}\n")
