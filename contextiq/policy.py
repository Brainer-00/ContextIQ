"""Runtime score validation and scope evidence."""

import numpy as np


def pooled(features):
    features = np.asarray(features, dtype=np.float32)
    mask = np.any(features != 0, axis=-1)
    mean = features.sum(axis=1) / np.maximum(mask.sum(axis=1, keepdims=True), 1)
    return mean / np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-8)


def scope_features(features, batch=256):
    return np.concatenate(
        [pooled(features[i : i + batch]) for i in range(0, len(features), batch)]
    )


def scope_scores(features, gate):
    x = scope_features(features)
    logits = x @ np.asarray(gate["weights"]) + gate["bias"]
    return 1 / (1 + np.exp(-np.clip(logits, -60, 60)))


def checked(scores):
    scores = np.asarray(scores)
    if (
        scores.ndim != 2
        or scores.shape[1] < 2
        or not np.isfinite(scores).all()
        or (scores < 0).any()
        or (scores > 1).any()
        or not np.allclose(scores.sum(axis=1), 1, atol=1e-5)
    ):
        raise ValueError("Invalid classifier scores")
    return scores
