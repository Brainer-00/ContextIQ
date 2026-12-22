"""Emotion annotation grouping and threshold fitting."""

import numpy as np
from contextiq.emotion_base import LABELS, NEUTRAL, FAMILIES, MAPPING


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


def group_truth(y):
    return np.stack(
        [y[:, [LABELS.index(l) for l in MAPPING[g]]].any(axis=1) for g in FAMILIES],
        axis=1,
    )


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


def choose_emotions(p, thresholds, neutral, threshold):
    from contextiq.emotion_base import family_select
    from contextiq.neutral import NEUTRAL

    selected = family_select(p, thresholds)
    # A strong independently calibrated neutral signal may supersede weak
    # affect-based suggestions; avoid forcing neutral when both are strong.
    neutral_pass = neutral >= threshold
    other = [i for i in range(len(FAMILIES)) if i != NEUTRAL]
    selected[:, NEUTRAL] = neutral_pass & ~selected[:, other].any(axis=1)
    return selected
