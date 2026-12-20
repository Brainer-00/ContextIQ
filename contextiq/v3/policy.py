"""Validation-selected abstention. Scores are not guarantees of correctness."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

OOS_PRIOR = .20


def decisions(scores, oos, policy):
    leading = scores.argmax(axis=1)
    top = np.sort(scores, axis=1)[:, -2:]
    accept = (leading != oos) & (top[:, 1] >= policy["score"]) & (top[:, 1]-top[:, 0] >= policy["margin"])
    return np.where(accept, leading, -1)


def measure(y, scores, oos, policy):
    predicted = decisions(scores, oos, policy)
    known = y != oos
    agreed = predicted >= 0
    correct = agreed & (predicted == y)
    if not known.any() or known.all():
        raise ValueError("Evaluation requires known and out-of-scope examples.")
    coverage = float(agreed[known].mean())
    success = float(correct[known].mean())
    rejection = float((~agreed[~known]).mean())
    total_accept = coverage*(1-OOS_PRIOR) + (1-rejection)*OOS_PRIOR
    adjusted = success*(1-OOS_PRIOR)/total_accept if total_accept else 0.
    return {"known_accuracy": float(accuracy_score(y[known], scores[known].argmax(axis=1))),
            "accuracy": float(accuracy_score(y, scores.argmax(axis=1))),
            "macro_f1": float(f1_score(y, scores.argmax(axis=1), average="macro", zero_division=0)),
            "supported_coverage": coverage, "supported_correct_rate": success,
            "unknown_rejection": rejection, "suggested_accuracy": float(correct.sum()/agreed.sum()) if agreed.any() else None,
            "prior_adjusted_accuracy": adjusted, "wrong_suggestions": int((agreed & ~correct).sum()),
            "supported_total": int(known.sum()), "unknown_total": int((~known).sum()),
            "suggested": int(agreed.sum()), "correct": int(correct.sum())}


def choose_policy(y, scores, oos):
    # Fixed acceptance requirements; never choose a policy using test predictions.
    # The assumed 20% unfamiliar-input prior prevents the small official validation
    # OOS split from making precision look better than it would in a mixed workload.
    known = y != oos
    top = np.sort(scores, axis=1)[:, -2:]
    leading = scores.argmax(axis=1)
    best = None
    for score in np.arange(.20, 1.0, .05):
        for margin in (0., .10, .20, .30):
            accept = (leading != oos) & (top[:, 1] >= score) & (top[:, 1]-top[:, 0] >= margin)
            cov = accept[known].mean()
            success = (accept[known] & (leading[known] == y[known])).mean()
            rejection = (~accept[~known]).mean()
            denominator = cov*(1-OOS_PRIOR)+(1-rejection)*OOS_PRIOR
            precision = success*(1-OOS_PRIOR)/denominator if denominator else 0.
            rank = (precision >= .95 and cov >= .75, (success+rejection)/2, precision, cov)
            if best is None or rank > best[0]:
                best = rank, {"score": round(float(score), 2), "margin": margin}
    return best[1], measure(y, scores, oos, best[1])
