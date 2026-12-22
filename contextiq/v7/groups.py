"""A separate, calibrated banking topic fallback; not a 77-class prediction."""

import json
from pathlib import Path

import numpy as np

from contextiq.v5.data import digest

GROUPS_PATH = Path(__file__).with_name("intent_groups.json")


class Topics:
    def __init__(self, labels, policy=None):
        contents = json.loads(GROUPS_PATH.read_text(encoding="utf-8"))
        self.names = list(contents)
        flat = [x for members in contents.values() for x in members]
        if sorted(flat) != sorted(labels):
            raise ValueError("Topic mapping must partition the 77 trained labels")
        self.group = np.array(
            [
                next(i for i, m in enumerate(contents.values()) if label in m)
                for label in labels
            ]
        )
        self.matrix = np.eye(len(self.names), dtype=np.float32)[self.group]
        self.policy = policy
        if policy is not None:
            if (
                policy["mapping_sha256"] != digest(GROUPS_PATH)
                or policy["names"] != self.names
            ):
                raise ValueError("Topic policy mapping mismatch")

    def features(self, a, b, nearest, scope, domain):
        ap = np.asarray(a) @ self.matrix
        bp = np.asarray(b) @ self.matrix
        near = np.array(
            [np.max(nearest[self.group == i]) for i in range(len(self.names))]
        )
        mean = (ap + bp) / 2
        return np.column_stack(
            (
                np.log(np.maximum(mean, 1e-8)),
                ap,
                bp,
                mean,
                abs(ap - bp),
                near,
                near - near.max(),
                mean - mean.max(),
                np.full(len(mean), scope),
                np.full(len(mean), domain),
            )
        )

    def rank(self, features):
        logit = features @ np.asarray(self.policy["weights"]) + self.policy["bias"]
        if not np.isfinite(logit).all():
            raise ValueError("Invalid topic scores")
        s = 1 / (1 + np.exp(-np.clip(logit, -60, 60)))
        i = int(s.argmax())
        return i, float(s[i])

    def decide(self, features, mode="balanced"):
        i, score = self.rank(features)
        cutoff = self.policy["policies"][mode]
        agreed = int(features[:, 1].argmax()) == int(features[:, 2].argmax()) == i
        supported = features[0, 8] >= cutoff["scope"]
        return (
            i
            if cutoff["target_met"]
            and score >= cutoff["threshold"]
            and agreed
            and supported
            else -1
        ), score
