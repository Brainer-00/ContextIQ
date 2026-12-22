"""Selective classification for 14 known entity types; rejection is not a class."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def decisions(scores, policy):
    scores = np.asarray(scores)
    if (scores.ndim != 2 or scores.shape[1] < 2 or not np.isfinite(scores).all()
            or (scores < 0).any() or (scores > 1).any()
            or not np.allclose(scores.sum(axis=1), 1, atol=1e-5)):
        raise ValueError("Invalid class scores.")
    if not all(0 <= policy[k] <= 1 for k in ("score", "margin")):
        raise ValueError("Invalid review thresholds.")
    top = np.sort(scores, axis=1)[:, -2:]
    allowed = (top[:, 1] >= policy["score"]) & (top[:, 1]-top[:, 0] >= policy["margin"])
    return np.where(allowed, scores.argmax(axis=1), -1)


def agreement(first, second):
    """Accept only when both models independently pass their own policy and agree."""
    first, second = np.asarray(first), np.asarray(second)
    if first.shape != second.shape:
        raise ValueError("Prediction shapes differ.")
    return np.where((first >= 0) & (first == second), first, -1)


def description_form(text):
    """Reject explicit questions and text with no letters; not a semantic scope detector."""
    return any(c.isalpha() for c in text) and not text.rstrip().endswith(("?", "？"))


def review_non_descriptions(selected, texts):
    allowed = np.asarray([description_form(text) for text in texts], dtype=bool)
    if np.asarray(selected).shape != allowed.shape:
        raise ValueError("Prediction and text counts differ.")
    return np.where(allowed, selected, -1)


def selective_metrics(y, predicted, unknown):
    y, predicted, unknown = map(np.asarray, (y, predicted, unknown))
    if y.shape != predicted.shape or not y.size or not unknown.size:
        raise ValueError("Invalid evaluation inputs.")
    accepted = predicted >= 0
    correct = predicted == y
    false_accept = unknown >= 0
    coverage = float(accepted.mean())
    correct_rate = float(correct.mean())
    rejection = float((~false_accept).mean())
    prior_accuracy = .8*correct_rate/(.8*coverage+.2*(1-rejection)) if coverage or rejection < 1 else 0.
    count = int(accepted.sum()+false_accept.sum())
    return {"coverage": coverage, "correct_rate": correct_rate,
            "accepted_accuracy_known": float(correct.sum()/accepted.sum()) if accepted.any() else None,
            "accepted_accuracy_mixed": float(correct.sum()/count) if count else None,
            "prior_adjusted_accuracy": prior_accuracy, "unknown_rejection": rejection,
            "wrong_accepted_known": int((accepted & ~correct).sum()),
            "wrong_accepted_unknown": int(false_accept.sum()),
            "known_total": len(y), "unknown_total": len(unknown)}


def measure(y, scores, unknown_scores, policy):
    return {"accuracy": float(accuracy_score(y, scores.argmax(axis=1))),
            "macro_f1": float(f1_score(y, scores.argmax(axis=1), average="macro")),
            **selective_metrics(y, decisions(scores, policy), decisions(unknown_scores, policy))}


def choose(y, scores, unknown_scores):
    best = None
    for score in (.50,.60,.70,.80,.85,.90,.93,.95,.97,.99):
        for margin in (0.,.15,.30):
            policy = {"score": score, "margin": margin}
            m = measure(y, scores, unknown_scores, policy)
            rank = (m["coverage"] >= .85 and m["prior_adjusted_accuracy"] >= .95,
                    (m["correct_rate"]+m["unknown_rejection"])/2, m["prior_adjusted_accuracy"])
            if best is None or rank > best[0]:
                best = rank, policy, m
    return best[1], best[2]
