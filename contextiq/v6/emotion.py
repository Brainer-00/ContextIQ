"""Multi-label expressed-emotion recognition; no inference of hidden feelings."""

import numpy as np

from contextiq.v5.predict import input_problem
from .onnx_model import OnnxClassifier, MAX_TOKENS

LABELS = (
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
)
DISPLAY = {
    "nervousness": "Worry / nervousness",
    "annoyance": "Annoyance / frustration",
    "fear": "Fear",
    "sadness": "Sadness",
    "anger": "Anger",
}
NEUTRAL = LABELS.index("neutral")


def predict_scores(model, texts):
    logits = model.logits(list(texts))
    if logits.shape[1] != len(LABELS):
        raise ValueError("Emotion label count mismatch")
    return 1 / (1 + np.exp(-np.clip(logits, -60, 60)))


def selection(scores, thresholds):
    p = np.asarray(scores)
    t = np.asarray(thresholds)
    if p.ndim != 2 or p.shape[1] != len(LABELS) or t.shape != (len(LABELS),):
        raise ValueError("Invalid emotion scores or policy")
    if (
        not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
        or not np.isfinite(t).all()
        or (t < 0).any()
        or (t > 1.01).any()
    ):
        raise ValueError("Invalid emotion scores or policy")
    selected = p >= t[None, :]
    # Neutral is incompatible with an affirmative emotion suggestion.
    selected[:, NEUTRAL] &= ~selected[:, :NEUTRAL].any(axis=1)
    return selected


def calibrate(y, scores, target=0.90, min_count=12):
    """Choose per-label thresholds using development labels only."""
    thresholds = np.full(len(LABELS), 1.01)
    for i in range(len(LABELS)):
        best = None
        for threshold in np.r_[np.arange(0.10, 0.96, 0.025), 0.97, 0.98, 0.99]:
            chosen = scores[:, i] >= threshold
            count = int(chosen.sum())
            if count < min_count:
                continue
            correct = int((chosen & y[:, i]).sum())
            if correct / count >= target:
                rank = (correct, count, -threshold)
                if best is None or rank > best[0]:
                    best = rank, float(threshold)
        if best:
            thresholds[i] = best[1]
    return thresholds.tolist()


def analyze(model, text, thresholds):
    problem = input_problem(text, model, MAX_TOKENS)
    if problem:
        return {"suggested": [], "reason": problem, "scores": []}
    scores = predict_scores(model, [text])
    chosen = selection(scores, thresholds)[0]
    ranked = scores[0].argsort()[::-1]
    return {
        "suggested": [LABELS[i] for i in ranked if chosen[i]],
        "reason": "Expressed emotion score passes its validation threshold."
        if chosen.any()
        else "No emotion has sufficient validated evidence.",
        "scores": [
            {
                "label": LABELS[i],
                "display": DISPLAY.get(LABELS[i], LABELS[i].capitalize()),
                "score": float(scores[0, i]),
            }
            for i in ranked
        ],
    }


# The GoEmotions authors' Ekman mapping; the neutral label is kept separately.
FAMILIES = ("anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise")
MAPPING = {
    "anger": ("anger", "annoyance", "disapproval"),
    "disgust": ("disgust",),
    "fear": ("fear", "nervousness"),
    "joy": (
        "joy",
        "amusement",
        "approval",
        "excitement",
        "gratitude",
        "love",
        "optimism",
        "relief",
        "pride",
        "admiration",
        "desire",
        "caring",
    ),
    "neutral": ("neutral",),
    "sadness": ("sadness", "disappointment", "embarrassment", "grief", "remorse"),
    "surprise": ("surprise", "realization", "confusion", "curiosity"),
}
FAMILY_DISPLAY = {
    "anger": "Anger / frustration",
    "fear": "Fear / worry",
    "joy": "Joy / positive emotion",
    "surprise": "Surprise / curiosity",
    "neutral": "Neutral",
    "sadness": "Sadness / disappointment",
    "disgust": "Disgust",
}


def group_truth(y):
    return np.stack(
        [y[:, [LABELS.index(l) for l in MAPPING[g]]].any(axis=1) for g in FAMILIES],
        axis=1,
    )


def family_scores(fine, basic, method):
    grouped = np.stack(
        [fine[:, [LABELS.index(l) for l in MAPPING[g]]].max(axis=1) for g in FAMILIES],
        axis=1,
    )
    union = np.stack(
        [
            1 - np.prod(1 - fine[:, [LABELS.index(l) for l in MAPPING[g]]], axis=1)
            for g in FAMILIES
        ],
        axis=1,
    )
    if method == "basic":
        return basic
    if method == "fine_max":
        return grouped
    if method == "fine_union":
        return union
    if method == "blend":
        return (grouped + basic) / 2
    if method == "blend_union":
        return (union + basic) / 2
    raise ValueError("Unknown emotion aggregation")


def family_select(scores, thresholds):
    p, t = np.asarray(scores), np.asarray(thresholds)
    if p.ndim != 2 or p.shape[1] != len(FAMILIES) or t.shape != (len(FAMILIES),):
        raise ValueError("Invalid family scores or thresholds")
    if (
        not np.isfinite(p).all()
        or not np.isfinite(t).all()
        or (p < 0).any()
        or (p > 1).any()
        or (t < 0).any()
        or (t > 1.01).any()
    ):
        raise ValueError("Invalid family scores or thresholds")
    accepted = p >= t
    neutral = FAMILIES.index("neutral")
    other = [i for i in range(len(FAMILIES)) if i != neutral]
    accepted[:, neutral] &= ~accepted[:, other].any(axis=1)
    return accepted


def family_calibrate(y, scores, target=0.90):
    thresholds = np.full(len(FAMILIES), 1.01)
    for i in range(len(FAMILIES)):
        options = []
        for t in np.r_[np.arange(0.05, 0.975, 0.025), 0.98, 0.99, 0.995]:
            mask = scores[:, i] >= t
            count = int(mask.sum())
            correct = int((mask & y[:, i]).sum())
            if count >= 10 and correct / count >= target:
                options.append((correct, count, -t))
        if options:
            thresholds[i] = -max(options)[2]
    return thresholds.tolist()


class EmotionFamilies:
    def __init__(self, policy, cache):
        from .assets import ASSETS
        from .onnx_model import softmax

        self.policy = policy
        if policy["labels"] != list(FAMILIES):
            raise ValueError("Incompatible emotion family labels")
        expected = {
            n: ASSETS[n][1]
            for n in (
                "emotion.onnx",
                "emotion_tokenizer.json",
                "basic.onnx",
                "basic_tokenizer.json",
            )
        }
        if policy["asset_sha256"] != expected:
            raise ValueError("Emotion asset revision differs from benchmark")
        self.fine = OnnxClassifier("emotion", cache)
        self.basic = OnnxClassifier("basic", cache)
        self.softmax = softmax

    def analyze(self, text):
        problem = input_problem(text, self.fine, MAX_TOKENS) or input_problem(
            text, self.basic, MAX_TOKENS
        )
        if problem:
            return {"suggested": [], "reason": problem, "scores": [], "fine_scores": []}
        fine = predict_scores(self.fine, [text])
        basic = self.softmax(self.basic.logits([text]))
        if "methods" in self.policy:
            methods = self.policy["methods"]
            variants = {m: family_scores(fine, basic, m) for m in set(methods)}
            p = np.stack([variants[m][:, i] for i, m in enumerate(methods)], axis=1)
        else:
            p = family_scores(fine, basic, self.policy["method"])
        chosen = family_select(p, self.policy["thresholds"])[0]
        order = p[0].argsort()[::-1]
        return {
            "suggested": [
                {"label": FAMILIES[i], "display": FAMILY_DISPLAY[FAMILIES[i]]}
                for i in order
                if chosen[i]
            ],
            "reason": "Emotion family meets its validation-selected threshold."
            if chosen.any()
            else "Needs review: insufficient evidence for an emotion family.",
            "scores": [
                {
                    "label": FAMILIES[i],
                    "display": FAMILY_DISPLAY[FAMILIES[i]],
                    "score": float(p[0, i]),
                }
                for i in order
            ],
            "fine_scores": [
                {
                    "label": LABELS[i],
                    "display": DISPLAY.get(LABELS[i], LABELS[i].capitalize()),
                    "score": float(fine[0, i]),
                }
                for i in fine[0].argsort()[-5:][::-1]
            ],
        }
