import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from contextiq.policy import domain_score, load_policy

TASKS = {"intent": 77, "emotion": 6}
ARCHITECTURES = ("cnn", "bilstm")
DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "runs" / "seed42"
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


def predict_task(models, messages):
    """Return raw probabilities and per-message vocabulary coverage for one task."""
    import tensorflow as tf

    text = tf.constant(messages)
    tokens = models[ARCHITECTURES[0]][2](text).numpy()
    coverage = np.array([vocabulary_coverage(row) for row in tokens])
    probabilities = {}
    for architecture, (model, labels, _) in models.items():
        scores = model(text, training=False).numpy()
        if (scores.shape != (len(messages), len(labels)) or not np.isfinite(scores).all()
                or (scores < 0).any() or (scores > 1).any()
                or not np.allclose(scores.sum(axis=1), 1, atol=1e-4)):
            raise ValueError(f"Invalid scores from {architecture}.")
        probabilities[architecture] = scores
    return probabilities, coverage


def top_candidates(probabilities, labels):
    return {
        architecture: [{"label": labels[i], "score": float(scores[i])}
                       for i in scores.argsort()[-3:][::-1]]
        for architecture, scores in probabilities.items()
    }


def predict_message(message, root=DEFAULT_ROOT):
    message = validate_message(message)
    result, coverage = {}, {}
    for task, models in load_models(Path(root).resolve()).items():
        scores, known = predict_task(models, [message])
        result[task] = top_candidates({arch: values[0] for arch, values in scores.items()}, models["cnn"][1])
        coverage[task] = float(known[0])
    return result, coverage


def review_task(task, message, predictions, coverage, policy=None, scope_score=None):
    cnn, bilstm = (predictions[name] for name in ARCHITECTURES)
    label = cnn[0]["label"]
    if not 0 <= coverage <= 1:
        raise ValueError(f"Invalid vocabulary coverage for {task}.")
    rules = policy["rules"] if task == "intent" and policy else None
    if rules and scope_score is None:
        scope_score = domain_score(message, policy["gate"])
    mode = rules["mode"] if rules else "consensus"
    threshold = rules["score"] if rules else MIN_SCORE
    margin = rules["margin"] if rules else MIN_MARGIN
    required = (cnn, bilstm) if mode == "consensus" else (cnn,)
    if coverage < MIN_KNOWN_FRACTION:
        reason = "Too many words are unfamiliar to the training vocabulary."
    elif task == "intent" and not BANKING_WORDS.search(message):
        reason = "No clear banking context. The intent may be outside the supported domain."
    elif rules and scope_score < rules["domain"]:
        reason = "The scope filter does not recognize a sufficiently banking-related request."
    elif mode == "consensus" and label != bilstm[0]["label"]:
        reason = "The two architectures disagree on the leading class."
    elif min(model[0]["score"] for model in required) < threshold:
        reason = "A required model has a low leading score."
    elif min(model[0]["score"] - model[1]["score"] for model in required) < margin:
        reason = "A required model has closely competing classes."
    else:
        reason = None
    return {
        "status": "review" if reason else "suggested",
        "label": None if reason else label,
        "reason": reason,
        "models": predictions,
        "vocabulary_coverage": coverage,
        "decision_mode": mode,
        "scope_score": scope_score if rules else None,
    }


def review_predictions(message, predictions, coverage, policy=None):
    message = validate_message(message)
    return {task: review_task(task, message, predictions[task], coverage[task], policy) for task in TASKS}


def analyze_message(message, root=DEFAULT_ROOT):
    message = validate_message(message)
    root = Path(root).resolve()
    predictions, coverage = predict_message(message, root)
    return review_predictions(message, predictions, coverage, load_policy(root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("message")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    try:
        print(json.dumps(analyze_message(args.message, args.root), indent=2))
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(1, f"Unable to analyze: {exc}\n")
