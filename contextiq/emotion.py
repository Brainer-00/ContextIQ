"""A domain-aware text evidence classifier alongside the frozen emotion models."""

import re

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer

from contextiq.emotion_base import (
    FAMILIES,
    family_scores,
    family_select,
    predict_scores,
    EmotionFamilies,
    FAMILY_DISPLAY,
    LABELS,
    DISPLAY,
)
from contextiq.onnx_model import MAX_TOKENS
from contextiq.input import input_problem
from contextiq.data import digest

WIDTH = 2**16
VARIANTS = (
    "fine_max",
    "fine_union",
    "basic",
    "blend",
    "blend_union",
    "text",
    "text_basic",
    "text_fine",
    "text_ensemble",
)


def text_features(texts):
    word = HashingVectorizer(
        n_features=WIDTH,
        ngram_range=(1, 2),
        alternate_sign=False,
        token_pattern=r"(?u)\b[\w']+\b",
        dtype=np.float32,
    )
    char = HashingVectorizer(
        n_features=WIDTH,
        ngram_range=(3, 5),
        analyzer="char_wb",
        alternate_sign=False,
        dtype=np.float32,
    )
    return hstack((word.transform(texts), char.transform(texts)), format="csr")


def lexical_scores(texts, weights, bias):
    x = text_features(texts)
    logit = x @ weights.T + bias
    return 1 / (1 + np.exp(-np.clip(logit, -60, 60)))


def evidence(fine, basic, lexical):
    prior = {m: family_scores(fine, basic, m) for m in VARIANTS[:5]}
    return prior | {
        "text": lexical,
        "text_basic": (lexical + basic) / 2,
        "text_fine": (lexical + prior["fine_union"]) / 2,
        "text_ensemble": (lexical + basic + prior["fine_union"]) / 3,
    }


def combine(variants, methods):
    return np.stack([variants[m][:, i] for i, m in enumerate(methods)], axis=1)


class CustomerEmotion(EmotionFamilies):
    def __init__(self, policy, weights_path, cache):
        super().__init__(policy, cache)
        if policy["version"] != 7 or digest(weights_path) != policy["weights_sha256"]:
            raise ValueError("Emotion weights do not match the evaluation manifest")
        with np.load(weights_path, allow_pickle=False) as weights:
            self.weights = weights["weights"]
            self.bias = weights["bias"]
        if (
            self.weights.shape != (len(FAMILIES), WIDTH * 2)
            or self.bias.shape != (len(FAMILIES),)
            or not np.isfinite(self.weights).all()
            or not np.isfinite(self.bias).all()
        ):
            raise ValueError("Invalid emotion text classifier")
        if len(policy["methods"]) != len(FAMILIES) or any(
            m not in VARIANTS for m in policy["methods"]
        ):
            raise ValueError("Invalid emotion evidence methods")
        family_select(np.zeros((1, len(FAMILIES))), policy["thresholds"])


def mixed_families(whole, left, right, threshold=0.7, whole_min=0.05):
    """Add a second supported family only with independent contrast evidence."""

    def labels(result):
        return {r["label"] for r in result["suggested"]}

    original = labels(whole)
    a, b = labels(left) - {"neutral"}, labels(right) - {"neutral"}
    if len(a) != 1 or len(b) != 1 or a == b:
        return set()
    if not original & (a | b) or not original <= (a | b):
        return set()
    whole_scores = {r["label"]: r["score"] for r in whole["scores"]}
    scores = left["scores"] + right["scores"]
    return {
        family
        for family in (a | b) - original
        if max((r["score"] for r in scores if r["label"] == family), default=0)
        >= threshold
        and whole_scores.get(family, 0) >= whole_min
    }


class SupportEmotion(CustomerEmotion):
    def __init__(
        self,
        policy,
        weights_path,
        neutral_path,
        cache,
        strict_policy=None,
        task_policy=None,
        task_path=None,
    ):
        super().__init__(policy, weights_path, cache)
        self.strict_policy = strict_policy or policy
        if (
            self.strict_policy["weights_sha256"] != policy["weights_sha256"]
            or self.strict_policy["asset_sha256"] != policy["asset_sha256"]
            or self.strict_policy["labels"] != policy["labels"]
        ):
            raise ValueError("Strict emotion policy differs from the validated model")
        if digest(neutral_path) != policy["neutral_weights_sha256"]:
            raise ValueError("Neutral specialist checksum mismatch")
        with np.load(neutral_path, allow_pickle=False) as data:
            self.neutral_weights = data["weights"]
            self.neutral_bias = data["bias"]
        if (
            self.neutral_weights.shape != (WIDTH * 2,)
            or self.neutral_bias.shape != ()
            or not np.isfinite(self.neutral_weights).all()
            or not np.isfinite(self.neutral_bias)
        ):
            raise ValueError("Invalid neutral classifier weights")

        self.task_policy = task_policy
        if task_policy is not None:
            if digest(task_path) != task_policy["weights_sha256"]:
                raise ValueError("Task emotion weights checksum mismatch")
            with np.load(task_path, allow_pickle=False) as data:
                self.task_weights, self.task_bias = data["weights"], data["bias"]
            if (
                self.task_weights.shape != self.weights.shape
                or self.task_bias.shape != self.bias.shape
            ):
                raise ValueError("Invalid task emotion weights")
            if (
                not np.isfinite(self.task_weights).all()
                or not np.isfinite(self.task_bias).all()
            ):
                raise ValueError("Invalid task emotion weights")
            if len(task_policy["methods"]) != len(FAMILIES) or any(
                m not in VARIANTS for m in task_policy["methods"]
            ):
                raise ValueError("Invalid task emotion evidence methods")
            family_select(np.zeros((1, len(FAMILIES))), task_policy["thresholds"])

    def analyze(self, text, task_scope=False, mode="balanced"):
        result = self._analyze(text, task_scope, mode)
        if task_scope or mode != "balanced" or not result["suggested"]:
            return result
        parts = re.split(r"\s+but\s+", text, flags=re.IGNORECASE)
        if len(parts) != 2 or any(len(part.split()) < 4 for part in parts):
            return result
        extra = mixed_families(result, *(self._analyze(part) for part in parts))
        if extra:
            accepted = {row["label"] for row in result["suggested"]} | extra
            result["suggested"] = [
                {"label": row["label"], "display": row["display"]}
                for row in result["scores"]
                if row["label"] in accepted
            ]
            result["reason"] = (
                "Independent emotional clauses support multiple families."
            )
        return result

    def _analyze(self, text, task_scope=False, mode="balanced"):
        from .neutral import NEUTRAL, neutral_scores

        problem = input_problem(text, self.fine, MAX_TOKENS) or input_problem(
            text, self.basic, MAX_TOKENS
        )
        if problem:
            return {"suggested": [], "reason": problem, "scores": [], "fine_scores": []}
        fine = predict_scores(self.fine, [text])
        basic = self.softmax(self.basic.logits([text]))
        lexical = lexical_scores([text], self.weights, self.bias)
        profile = self.strict_policy if mode == "strict" else self.policy
        adapted = task_scope and mode == "balanced" and self.task_policy is not None
        if adapted:
            profile = self.task_policy
        scores = (
            lexical_scores([text], self.task_weights, self.task_bias)
            if adapted
            else lexical
        )
        p = combine(evidence(fine, basic, scores), profile["methods"])
        chosen = family_select(p, profile["thresholds"])[0]
        neutral = neutral_scores(
            [text],
            fine,
            basic,
            lexical,
            self.neutral_weights,
            self.neutral_bias,
            self.policy["neutral"],
        )[0]
        reason = None
        cutoff = self.policy["neutral"][
            "threshold" if mode == "strict" else "task_threshold"
        ]
        if task_scope and neutral >= cutoff:
            other = chosen.copy()
            other[NEUTRAL] = False
            if other.any():
                # Contradictory evidence is not a basis for confidently calling
                # the message neutral or emotional.
                chosen[:] = False
                reason = "Review: neutral and emotional evidence disagree."
            else:
                chosen[NEUTRAL] = True
            p[0, NEUTRAL] = max(p[0, NEUTRAL], neutral)
        if adapted:
            general = combine(evidence(fine, basic, lexical), self.policy["methods"])[0]
            other = np.arange(len(FAMILIES)) != NEUTRAL
            before = chosen.copy()
            chosen[other] &= general[other] >= 0.35
            chosen[NEUTRAL] &= neutral >= 0.75
            if before.any() and not chosen.any():
                reason = "Review: insufficient independent emotion evidence."
        order = p[0].argsort()[::-1]
        return {
            "suggested": [
                {"label": FAMILIES[i], "display": FAMILY_DISPLAY[FAMILIES[i]]}
                for i in order
                if chosen[i]
            ],
            "reason": reason
            or (
                "Emotion family meets its validated evidence threshold."
                if chosen.any()
                else "Needs review: insufficient evidence for an emotion family."
            ),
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
            "neutral_evidence": float(neutral),
        }
