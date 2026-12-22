"""Fit an evidence gate on validation, then evaluate independent test rows."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from contextiq.v5.data import (
    CACHE as V5_CACHE,
    banking,
    outsiders,
    fingerprint,
    normalized,
    digest,
)
from contextiq.v5.policy import pooled, scope_features, scope_scores, consensus, metrics
from contextiq.v5.predict import input_problem
from contextiq.v5.train import predict_batches, write_json
from contextiq.v6.assets import CACHE, ASSETS
from contextiq.v6.intent import Intent, DESCRIPTIONS, ranking, suggest
from contextiq.v6.scope_data import massive, hard_negatives

GROUPS = ("known", "clinc", "massive", "hard")


def encode(model, rows, cache, split, group):
    fingerprint_id = fingerprint(rows)[:16]
    old_group = {"known": "intent", "clinc": "outside"}.get(group)
    if old_group:
        old = V5_CACHE / f"live_{old_group}_{split}_{fingerprint_id}.npy"
        if old.exists():
            return np.load(old, mmap_mode="r")
    path = cache / f"live_{group}_{split}_{fingerprint_id}.npy"
    if not path.exists():
        model.encoder.embeddings(rows, path, batch=1)
    return np.load(path, mmap_mode="r")


def fit_scope(model, bank, clinc, extra, hard):
    features = []
    for name, rows in (("intent", bank["train"]), ("outside", clinc["train"])):
        entry = model.manifest["manifest"]["tasks"][name]["splits"]["train"]
        path = V5_CACHE / entry["features"]
        if path.exists():
            from contextiq.v5.data import digest

            if entry.get("sha256") and digest(path) != entry["sha256"]:
                raise ValueError(
                    "Cached base features differ from the training archive"
                )
            features.append(scope_features(np.load(path, mmap_mode="r")))
        else:
            features.append(
                np.concatenate(
                    [
                        pooled(model.encoder.encode([t for t, _ in rows[i : i + 128]]))
                        for i in range(0, len(rows), 128)
                    ]
                )
            )
    for rows in (extra, hard):
        features.append(
            np.concatenate(
                [
                    pooled(model.encoder.encode([t for t, _ in rows[i : i + 128]]))
                    for i in range(0, len(rows), 128)
                ]
            )
        )
    y = np.r_[np.ones(len(features[0])), np.zeros(sum(map(len, features[1:])))]
    weights = np.r_[
        np.ones(sum(map(len, features[:3]))), np.full(len(features[3]), 8.0)
    ]
    model_lr = LogisticRegression(
        C=10, class_weight="balanced", max_iter=500, random_state=42
    )
    model_lr.fit(np.concatenate(features), y, sample_weight=weights)
    return {
        "weights": model_lr.coef_[0].tolist(),
        "bias": float(model_lr.intercept_[0]),
    }


def collect(model, rows, cache, split, group, gate):
    x = encode(model, rows, cache, split, group)
    probs = {k: predict_batches(m, x) for k, m in model.models.items()}
    scope = scope_scores(x, gate)
    old_scope = scope_scores(x, model.manifest["scope_gate"])
    baseline = consensus(probs, model.spec["policy"], old_scope)
    parts = []
    # Each row is verified with exactly the same text-pair batch as live inference.
    for i, (text, label) in enumerate(rows):
        evidence = None
        invalid = input_problem(text, model.encoder)
        if not invalid and scope[i] >= 0.10:
            a, b = probs["mlp"][i], probs["cnn"][i]
            cos = (pooled(x[i : i + 1]) @ model.prototype.T)[0]
            evidence = model.evidence(text, a, b, cos, scope[i])
        elif not invalid:
            evidence = {"outside": True, "scope": float(scope[i])}
        parts.append(
            {
                "text": text,
                "group": group,
                "truth": model.labels.index(label) if group == "known" else -1,
                "baseline": int(baseline[i]) if not invalid else -1,
                "evidence": evidence,
                "raw_mlp": int(probs["mlp"][i].argmax()),
                "raw_cnn": int(probs["cnn"][i].argmax()),
            }
        )
        if (i + 1) % 500 == 0:
            print(split, group, i + 1, len(rows), flush=True)
    return parts


def evidence_data(model, rows, cache, split, gate):
    path = cache / f"evidence_{split}.json"
    signature = {
        "version": 6,
        "gate": gate,
        "splits": {k: fingerprint(v) for k, v in rows.items()},
        "base_model_sha256": {
            a: model.spec["models"][a]["sha256"] for a in model.models
        },
        "descriptions_sha256": digest(DESCRIPTIONS),
        "nli_sha256": {k: ASSETS[k][1] for k in ("nli.onnx", "nli_tokenizer.json")},
    }
    if path.exists():
        prior = json.loads(path.read_text())
        if prior["signature"] == signature:
            return prior["rows"]
    items = []
    for group, entries in rows.items():
        items += collect(model, entries, cache, split, group, gate)
    write_json(path, {"signature": signature, "rows": items})
    return items


def split_validation(items):
    rng = np.random.default_rng(42)
    fit, cal = [], []
    for group in GROUPS:
        rows = [r for r in items if r["group"] == group]
        ids = rng.permutation(len(rows))
        fit.extend(rows[i] for i in ids[: len(ids) // 2])
        cal.extend(rows[i] for i in ids[len(ids) // 2 :])
    return fit, cal


def evaluated(rows, policy, baseline=False):
    y = np.array([r["truth"] for r in rows])
    predictions = np.array(
        [r["baseline"] if baseline else suggest(r["evidence"], policy)[0] for r in rows]
    )
    known = y >= 0
    outcome = metrics(y[known], predictions[known], predictions[~known])
    outcome["outside_by_group"] = {}
    for group in GROUPS[1:]:
        mask = np.array([r["group"] == group for r in rows])
        wrong = int((predictions[mask] >= 0).sum())
        outcome["outside_by_group"][group] = {
            "total": int(mask.sum()),
            "wrong": wrong,
            "rejection": 1 - wrong / int(mask.sum()),
        }
    return outcome


def fit_policy(fit, cal, target=0.99):
    use = [r for r in fit if r["evidence"] and not r["evidence"].get("outside")]
    known = [r for r in use if r["truth"] >= 0]
    # Choose only on fitting subset; hold the other validation half for risk thresholds.
    blend = max(
        (0.0, 0.25, 0.5, 1.0, 2.0),
        key=lambda b: sum(ranking(r["evidence"], b)[0] == r["truth"] for r in known),
    )
    ranks = [ranking(r["evidence"], blend) for r in use]
    x = np.stack([f for _, f in ranks])
    y = np.array([idx == r["truth"] for (idx, _), r in zip(ranks, use)], dtype=int)
    weights = np.array([3.0 if r["group"] == "hard" else 1.0 for r in use])
    gate = LogisticRegression(C=1, max_iter=500, random_state=42)
    gate.fit(x, y, sample_weight=weights)
    policy = {
        "blend": blend,
        "weights": gate.coef_[0].tolist(),
        "bias": float(gate.intercept_[0]),
        "threshold": 0.5,
        "target_met": True,
    }
    # Precompute risk scores to choose a cutoff without repeatedly reranking.
    scored = []
    for r in cal:
        e = r["evidence"]
        if not e or e.get("outside"):
            scored.append((-1, 0.0))
        else:
            ix, f = ranking(e, blend)
            scored.append((ix, float(gate.predict_proba(f[None, :])[0, 1])))
    raw = np.array([i for i, _ in scored])
    score = np.array([s for _, s in scored])
    truth = np.array([r["truth"] for r in cal])
    known_mask = truth >= 0
    hard_mask = np.array([r["group"] == "hard" for r in cal])
    best = None
    for threshold in np.r_[np.arange(0.4, 0.99, 0.005), 0.99, 0.995, 0.999]:
        selected = np.where(score >= threshold, raw, -1)
        m = metrics(truth[known_mask], selected[known_mask], selected[~known_mask])
        hard_reject = 1 - (selected[hard_mask] >= 0).mean()
        acc = m["accepted_accuracy"] or 0.0
        feasible = (
            acc >= target
            and m["unknown_rejection"] >= 0.99
            and hard_reject >= 0.98
            and m["accepted"] > 0
        )
        rank = (
            feasible,
            m["correct_rate"]
            if feasible
            else min(acc / target, m["unknown_rejection"] / 0.99, hard_reject / 0.98),
            m["coverage"],
        )
        if best is None or rank > best[0]:
            best = rank, float(threshold)
    policy.update(threshold=best[1], target_met=bool(best[0][0]))
    return policy


def run(base, root, cache=CACHE):
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    model = Intent(base, cache)
    bank, _ = banking(V5_CACHE, 42)
    clinc = outsiders(V5_CACHE, bank, 42)
    extra = massive(cache)
    hard = {s: hard_negatives(s) for s in ("train", "val", "test")}
    known_keys = {normalized(t) for v in bank.values() for t, _ in v}
    for corpus in (extra, hard):
        for s in corpus:
            corpus[s] = [r for r in corpus[s] if normalized(r[0]) not in known_keys]
    print("Fitting scope gate", flush=True)
    train_gate = fit_scope(model, bank, clinc, extra["train"], hard["train"])
    splits = {
        s: {"known": bank[s], "clinc": clinc[s], "massive": extra[s], "hard": hard[s]}
        for s in ("val", "test")
    }
    val = evidence_data(model, splits["val"], cache, "val", train_gate)
    fit, cal = split_validation(val)
    policy = fit_policy(fit, cal)
    validation = evaluated(cal, policy)
    print(
        "Policy",
        policy["blend"],
        policy["threshold"],
        policy["target_met"],
        validation,
        flush=True,
    )
    balanced = fit_policy(fit, cal, 0.985)
    # Both policies are selected before any test evidence is consulted.
    test = evidence_data(model, splits["test"], cache, "test", train_gate)
    result = {
        "version": 6,
        "descriptions_sha256": digest(DESCRIPTIONS),
        "labels": model.labels,
        "scope_gate": train_gate,
        "policy": policy,
        "balanced_policy": balanced,
        "balanced_validation": evaluated(cal, balanced),
        "balanced_test": evaluated(test, balanced),
        "base_model_sha256": {
            a: model.spec["models"][a]["sha256"] for a in model.models
        },
        "train_counts": {
            "known": len(bank["train"]),
            "clinc": len(clinc["train"]),
            "massive": len(extra["train"]),
            "hard": len(hard["train"]),
        },
        "validation": validation,
        "baseline_validation": evaluated(cal, policy, True),
        "test": evaluated(test, policy),
        "baseline_test": evaluated(test, policy, True),
    }
    result["raw_test"] = {
        a: float(
            np.mean(
                [r["raw_" + a] == r["truth"] for r in test if r["group"] == "known"]
            )
        )
        for a in model.models
    }
    pre = [r for r in test if r["group"] == "known"]
    result["reranked_correct_rate"] = sum(
        r["evidence"]
        and not r["evidence"].get("outside")
        and ranking(r["evidence"], policy["blend"])[0] == r["truth"]
        for r in pre
        if r["evidence"] is not None
    ) / len(pre)
    print("Test", result["test"], "Baseline", result["baseline_test"], flush=True)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "intent.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=CACHE)
    a = p.parse_args()
    run(a.base, a.root, a.cache)
