"""Multi-label expressed-emotion recognition; no inference of hidden feelings."""

import numpy as np

from .onnx_model import OnnxClassifier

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
