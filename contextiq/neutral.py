"""Neutral evidence trained on real task dialogue annotations."""

import numpy as np

from .emotion import text_features
from contextiq.emotion_base import FAMILIES

NEUTRAL = FAMILIES.index("neutral")


def neutral_scores(texts, fine, basic, lexical, weights, bias, policy):
    x = text_features(texts)
    task = 1 / (1 + np.exp(-np.clip(x @ weights + bias, -60, 60)))
    inputs = np.column_stack(
        (
            task,
            fine[:, -1],
            basic[:, NEUTRAL],
            lexical[:, NEUTRAL],
            fine[:, :-1].max(axis=1),
            np.delete(basic, NEUTRAL, axis=1).max(axis=1),
        )
    )
    p = inputs @ np.asarray(policy["weights"]) + policy["bias"]
    return 1 / (1 + np.exp(-np.clip(p, -60, 60)))


def choose_emotions(p, thresholds, neutral, threshold):
    from contextiq.emotion_base import family_select

    selected = family_select(p, thresholds)
    # A strong independently calibrated neutral signal may supersede weak
    # affect-based suggestions; avoid forcing neutral when both are strong.
    neutral_pass = neutral >= threshold
    other = [i for i in range(len(FAMILIES)) if i != NEUTRAL]
    selected[:, NEUTRAL] = neutral_pass & ~selected[:, other].any(axis=1)
    return selected
