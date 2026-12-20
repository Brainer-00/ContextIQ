"""Selective classification for 14 known entity types; rejection is not a class."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def decisions(scores, policy):
    top = np.sort(scores, axis=1)[:, -2:]
    allowed = (top[:, 1] >= policy["score"]) & (top[:, 1]-top[:, 0] >= policy["margin"])
    return np.where(allowed, scores.argmax(axis=1), -1)


def measure(y, scores, unknown_scores, policy):
    predicted = decisions(scores, policy)
    unknown = decisions(unknown_scores, policy)
    accepted = predicted >= 0
    correct = predicted == y
    false_accept = unknown >= 0
    coverage = float(accepted.mean())
    correct_rate = float(correct.mean())
    rejection = float((~false_accept).mean())
    prior_accuracy = .8*correct_rate/(.8*coverage+.2*(1-rejection)) if coverage or rejection < 1 else 0.
    count = int(accepted.sum()+false_accept.sum())
    return {"accuracy": float(accuracy_score(y, scores.argmax(axis=1))),
            "macro_f1": float(f1_score(y, scores.argmax(axis=1), average="macro")),
            "coverage": coverage, "correct_rate": correct_rate,
            "accepted_accuracy_known": float(correct.sum()/accepted.sum()) if accepted.any() else None,
            "accepted_accuracy_mixed": float(correct.sum()/count) if count else None,
            "prior_adjusted_accuracy": prior_accuracy, "unknown_rejection": rejection,
            "wrong_accepted_known": int((accepted & ~correct).sum()),
            "wrong_accepted_unknown": int(false_accept.sum()),
            "known_total": len(y), "unknown_total": len(unknown)}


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
