"""Validation-only selective decisions; abstention is not a label."""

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


def decision(scores, threshold, margin=0.0):
    p = checked(scores)
    if not 0 <= threshold <= 1 or not 0 <= margin <= 1:
        raise ValueError("Invalid decision policy")
    best = p.argmax(axis=1)
    top = np.sort(p, axis=1)[:, -2:]
    return np.where(
        (top[:, 1] >= threshold) & (top[:, 1] - top[:, 0] >= margin), best, -1
    )


def consensus(probs, policy, scope=None):
    a, b = (
        decision(probs[k], policy["score"], policy["margin"]) for k in ("mlp", "cnn")
    )
    if (
        a.shape != b.shape
        or np.asarray(probs["mlp"]).shape != np.asarray(probs["cnn"]).shape
    ):
        raise ValueError("Classifier output shapes differ")
    result = np.where((a >= 0) & (a == b), a, -1)
    if scope is not None:
        scope = np.asarray(scope)
        if (
            scope.shape != result.shape
            or not np.isfinite(scope).all()
            or (scope < 0).any()
            or (scope > 1).any()
            or not 0 <= policy["scope"] <= 1
        ):
            raise ValueError("Invalid scope scores")
        result = np.where(scope >= policy["scope"], result, -1)
    return result


def metrics(y, selected, outside=None):
    y, selected = np.asarray(y), np.asarray(selected)
    if y.shape != selected.shape or not len(y):
        raise ValueError("Invalid benchmark rows")
    good = int((selected == y).sum())
    accepted = int((selected >= 0).sum())
    result = {
        "known_total": len(y),
        "accepted": accepted,
        "correct": good,
        "wrong_accepted": accepted - good,
        "reviewed": len(y) - accepted,
        "coverage": accepted / len(y),
        "correct_rate": good / len(y),
        "accepted_accuracy": good / accepted if accepted else None,
    }
    if outside is not None:
        outside = np.asarray(outside)
        wrong = int((outside >= 0).sum())
        result.update(
            unknown_total=len(outside),
            unknown_wrong_accepted=wrong,
            unknown_rejection=1 - wrong / len(outside),
        )
    return result


def select_policy(task, y, probs, scope=None, outside_probs=None, outside_scope=None):
    """Maximize valid coverage subject to fixed validation reliability targets."""
    target = 0.99 if task == "intent" else 0.85
    best = None
    for threshold in (0.0, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.9, 0.95, 0.98):
        for margin in (0.0, 0.1, 0.2):
            for gate in (0.5, 0.7, 0.85, 0.95, 0.98) if task == "intent" else (0.0,):
                p = {"score": threshold, "margin": margin, "scope": gate}
                pred = consensus(probs, p, scope)
                other = (
                    consensus(outside_probs, p, outside_scope)
                    if outside_probs is not None
                    else None
                )
                m = metrics(y, pred, other)
                accuracy = m["accepted_accuracy"] or 0.0
                rejection = m.get("unknown_rejection", 1.0)
                feasible = (
                    accuracy >= target and rejection >= 0.99 and m["accepted"] > 0
                )
                rank = (
                    feasible,
                    m["correct_rate"]
                    if feasible
                    else min(accuracy / target, rejection / 0.99),
                    m["coverage"],
                    accuracy,
                )
                if best is None or rank > best[0]:
                    best = rank, p, m
    return best[1], best[2], best[0][0]
