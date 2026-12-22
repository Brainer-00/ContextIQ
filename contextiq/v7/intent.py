"""Retrieve relevant labeled training examples and rank existing neural candidates."""

import numpy as np

from contextiq.v5.policy import pooled
from contextiq.v5.data import digest
from contextiq.v6.intent import Intent
from contextiq.v5.predict import input_problem


class Examples:
    def __init__(self, path, sha256, label_count=77):
        if digest(path) != sha256:
            raise ValueError("Intent example index checksum mismatch")
        with np.load(path, allow_pickle=False) as data:
            self.vectors = data["vectors"].astype(np.float32)
            self.labels = data["labels"]
        if (
            self.vectors.ndim != 2
            or self.vectors.shape[1] != 384
            or self.labels.shape != (len(self.vectors),)
            or not np.isfinite(self.vectors).all()
            or set(self.labels.tolist()) != set(range(label_count))
        ):
            raise ValueError("Invalid intent example index")
        self.groups = [np.flatnonzero(self.labels == i) for i in range(label_count)]

    def similarity(self, vectors):
        vectors = np.asarray(vectors, dtype=np.float32)
        output = []
        for start in range(0, len(vectors), 128):
            sim = vectors[start : start + 128] @ self.vectors.T
            best = np.stack([sim[:, g].max(axis=1) for g in self.groups], axis=1)
            output.append(best)
        return np.concatenate(output)


def candidate_features(e, neighbors):
    ids = np.asarray(e["ids"], dtype=int)
    a, b = np.asarray(e["mlp"]), np.asarray(e["cnn"])
    nli = np.asarray(e["nli"])
    near = np.asarray(neighbors)[ids]
    mean = (a + b) / 2
    return np.column_stack(
        (
            np.log(np.maximum(mean, 1e-8)),
            np.log(np.maximum(a, 1e-8)),
            np.log(np.maximum(b, 1e-8)),
            mean,
            abs(a - b),
            nli[:, 1],
            nli[:, 0],
            np.log(np.maximum(nli[:, 1], 1e-8)),
            e["cosine"],
            near,
            near - np.max(neighbors),
            near
            - np.max(
                np.where(
                    np.arange(len(neighbors))[None, :] == ids[:, None], -2, neighbors
                ),
                axis=1,
            ),
            np.full(len(ids), e["domain"]),
            np.full(len(ids), e["scope"]),
            ids == e["raw_top"]["mlp"],
            ids == e["raw_top"]["cnn"],
        )
    )


def rank(e, neighbors, policy):
    if not e or e.get("outside"):
        return -1, None
    x = candidate_features(e, neighbors)
    logits = x @ np.asarray(policy["weights"]) + policy["bias"]
    if not np.isfinite(logits).all():
        raise ValueError("Invalid intent ranking evidence")
    scores = 1 / (1 + np.exp(-np.clip(logits, -60, 60)))
    i = int(scores.argmax())
    return e["ids"][i], float(scores[i])


def decide(e, neighbors, policy, threshold):
    label, score = rank(e, neighbors, policy)
    if score is None or not policy["target_met"] or score < threshold:
        return -1, label, score
    return label, label, score


class RetrievedIntent(Intent):
    def __init__(self, base, cache, index, sha256):
        super().__init__(base, cache)
        self.examples = Examples(index, sha256, len(self.labels))

    def evidence(self, text, a, b, cosine, scope):
        evidence = super().evidence(text, a, b, cosine, scope)
        evidence["probabilities"] = {"mlp": a, "cnn": b}
        return evidence

    def inspect(self, text, gate):
        # One encoder call is reused for both the neural heads and retrieval.
        # The base method's scope and input checks remain authoritative.
        problem = input_problem(text, self.encoder)
        if problem:
            return None, None, problem
        features = self.encoder.encode([text])
        e, reason = super().inspect(text, gate, features)
        if not e or e.get("outside"):
            return e, None, reason
        near = self.examples.similarity(pooled(features))[0]
        return e, near, reason
