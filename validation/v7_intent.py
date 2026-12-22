"""Train the candidate ranker on validation fit rows, calibrate on separate rows."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from contextiq.data import CACHE as V5_CACHE, digest
from training.data import banking, outsiders, fingerprint, normalized
from contextiq.policy import scope_features
from training.policy import metrics
from training.train import write_json
from contextiq.assets import CACHE as V6_CACHE, ASSETS
from contextiq.intent_base import Intent, DESCRIPTIONS, suggest
from training.scope_data import massive, hard_negatives
from contextiq.intent import Examples, candidate_features, rank
from validation.v6_intent_benchmark import (
    GROUPS,
    evidence_data,
    encode,
    split_validation,
)


def index_examples(model, bank, root):
    entry = model.manifest["manifest"]["tasks"]["intent"]["splits"]["train"]
    path = V5_CACHE / entry["features"]
    if path.exists():
        if digest(path) != entry["sha256"]:
            raise ValueError("Training cache hash mismatch")
        x = np.load(path, mmap_mode="r")
        vectors = scope_features(x).astype(np.float32)
    else:
        vectors = np.concatenate(
            [
                scope_features(
                    model.encoder.encode([t for t, _ in bank["train"][i : i + 128]])
                )
                for i in range(0, len(bank["train"]), 128)
            ]
        ).astype(np.float32)
    labels = np.array([model.labels.index(l) for _, l in bank["train"]], np.int16)
    if len(vectors) != len(labels):
        raise ValueError("Training rows do not match example index")
    p = root / "intent_examples.npz"
    np.savez_compressed(p, vectors=vectors.astype(np.float16), labels=labels)
    return Examples(p, digest(p)), digest(p)


def cached_evidence(model, groups, split, gate):
    # The V6 reference cache contains the same exact ordered rows and scope gate.
    # New or mismatched caches fall back to the reference evaluation program.
    p = V6_CACHE / f"evidence_{split}.json"
    if p.exists():
        archive = json.loads(p.read_text(encoding="utf-8"))
        signature = archive["signature"]
        if signature["gate"] == gate and signature["splits"] == {
            k: fingerprint(v) for k, v in groups.items()
        }:
            rows = archive["rows"]
            if [(r["text"], r["group"], r["truth"]) for r in rows] == [
                (t, k, model.labels.index(l) if k == "known" else -1)
                for k, v in groups.items()
                for t, l in v
            ]:
                return rows
    return evidence_data(model, groups, V6_CACHE, split, gate)


def attach_neighbors(model, examples, groups, split, gate):
    rows = cached_evidence(model, groups, split, gate)
    pos = 0
    for group, entries in groups.items():
        features = encode(model, entries, V6_CACHE, split, group)
        neighbors = examples.similarity(scope_features(features))
        for row, near in zip(rows[pos : pos + len(entries)], neighbors, strict=True):
            row["neighbors"] = near
        pos += len(entries)
    return rows


def fit_ranker(rows):
    x, y, weights = [], [], []
    for row in rows:
        e = row["evidence"]
        if not e or e.get("outside"):
            continue
        x.extend(candidate_features(e, row["neighbors"]))
        y.extend(int(i == row["truth"]) for i in e["ids"])
        weights.extend([3.0 if row["group"] == "hard" else 1.0] * len(e["ids"]))
    model = LogisticRegression(C=1, max_iter=800, random_state=42)
    model.fit(np.asarray(x), y, sample_weight=weights)
    return {
        "weights": model.coef_[0].tolist(),
        "bias": float(model.intercept_[0]),
        "target_met": True,
    }


def evaluate(rows, prediction):
    truth = np.array([r["truth"] for r in rows])
    known = truth >= 0
    result = metrics(truth[known], prediction[known], prediction[~known])
    result["outside_by_group"] = {}
    for group in GROUPS[1:]:
        mask = np.array([r["group"] == group for r in rows])
        wrong = int((prediction[mask] >= 0).sum())
        result["outside_by_group"][group] = {
            "total": int(mask.sum()),
            "wrong": wrong,
            "rejection": 1 - wrong / int(mask.sum()),
        }
    return result


def ranked(rows, policy):
    rankings = [rank(r["evidence"], r["neighbors"], policy) for r in rows]
    return np.array([i for i, _ in rankings]), np.array([s or 0 for _, s in rankings])


def choose(rows, raw, scores, target):
    best = None
    for t in np.r_[np.arange(0.4, 0.99, 0.0025), 0.99, 0.995, 0.999]:
        p = np.where(scores >= t, raw, -1)
        m = evaluate(rows, p)
        if (
            (m["accepted_accuracy"] or 0) >= target
            and m["unknown_rejection"] >= 0.99
            and m["outside_by_group"]["hard"]["rejection"] >= 0.98
        ):
            candidate = (m["correct_rate"], -t)
            if best is None or candidate > best:
                best = candidate
    if best is None:
        return {"threshold": 1.01, "target_met": False}
    return {"threshold": float(-best[1]), "target_met": True}


def run(base, root):
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    root.mkdir(exist_ok=True, parents=True)
    model = Intent(base / "base")
    old = json.loads((base / "intent.json").read_text(encoding="utf-8"))
    bank, _ = banking(V5_CACHE, 42)
    clinc = outsiders(V5_CACHE, bank, 42)
    extra = massive(V6_CACHE)
    hard = {s: hard_negatives(s) for s in ("train", "val", "test")}
    known = {normalized(t) for v in bank.values() for t, _ in v}
    for corpus in (extra, hard):
        for s in corpus:
            corpus[s] = [r for r in corpus[s] if normalized(r[0]) not in known]
    index, sha = index_examples(model, bank, root)
    groups = {
        s: {"known": bank[s], "clinc": clinc[s], "massive": extra[s], "hard": hard[s]}
        for s in ("val", "test")
    }
    val = attach_neighbors(model, index, groups["val"], "val", old["scope_gate"])
    fit, cal = split_validation(val)
    policy = fit_ranker(fit)
    raw, score = ranked(cal, policy)
    policies = {
        m: choose(cal, raw, score, target)
        for m, target in (("balanced", 0.985), ("strict", 0.99))
    }
    result = {
        "version": 7,
        "labels": model.labels,
        "base_model_sha256": old["base_model_sha256"],
        "descriptions_sha256": digest(DESCRIPTIONS),
        "nli_sha256": {k: ASSETS[k][1] for k in ("nli.onnx", "nli_tokenizer.json")},
        "index_sha256": sha,
        "index_count": len(index.labels),
        "scope_gate": old["scope_gate"],
        "ranker": policy,
        "policies": policies,
    }
    for split, rows in (
        ("validation", cal),
        (
            "test",
            attach_neighbors(model, index, groups["test"], "test", old["scope_gate"]),
        ),
    ):
        raw, score = ranked(rows, policy)
        result[split] = {}
        for mode, p in policies.items():
            selected = np.where((score >= p["threshold"]) & p["target_met"], raw, -1)
            prior = old["balanced_policy"] if mode == "balanced" else old["policy"]
            baseline = np.array([suggest(r["evidence"], prior)[0] for r in rows])
            result[split][mode] = {
                "v7": evaluate(rows, selected),
                "v6": evaluate(rows, baseline),
            }
        print(split, json.dumps(result[split]), flush=True)
    write_json(root / "intent.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("runs/v6_seed42"))
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    run(a.base, a.root)
