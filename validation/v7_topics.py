"""Fit and evaluate the broader topic as an explicit fallback, never an exact intent."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from contextiq.data import CACHE as V5_CACHE, digest
from training.data import banking, outsiders, normalized
from training.train import predict_batches, write_json
from contextiq.assets import CACHE
from contextiq.intent_base import Intent, suggest
from training.scope_data import massive, hard_negatives
from contextiq.intent import Examples, rank
from contextiq.groups import Topics, GROUPS_PATH
from validation.v7_intent import attach_neighbors, evaluate
from validation.v6_intent_benchmark import encode, split_validation


def all_rows(model, examples, groups, split, gate, topics):
    rows = attach_neighbors(model, examples, groups, split, gate)
    pos = 0
    for name, entries in groups.items():
        x = encode(model, entries, CACHE, split, name)
        a, b = (predict_batches(m, x) for m in model.models.values())
        for i, row in enumerate(rows[pos : pos + len(entries)]):
            row["exact_truth"] = row["truth"]
            if row["truth"] >= 0:
                row["truth"] = int(topics.group[row["truth"]])
            e = row["evidence"]
            if e and not e.get("outside"):
                row["features"] = topics.features(
                    a[i], b[i], row["neighbors"], e["scope"], e["domain"]
                )
        pos += len(entries)
    return rows


def fit_ranker(rows):
    x, y, weights = [], [], []
    for r in rows:
        if "features" not in r:
            continue
        f = r["features"]
        x.extend(f)
        y.extend(int(i == r["truth"]) for i in range(len(f)))
        weights.extend([3 if r["group"] == "hard" else 1] * len(f))
    model = LogisticRegression(C=1, max_iter=500, random_state=42)
    model.fit(x, y, sample_weight=weights)
    return {"weights": model.coef_[0].tolist(), "bias": float(model.intercept_[0])}


def ranked(rows, topics, intent, prior, mode):
    raw, score, exact, scope, agreement = [], [], [], [], []
    for r in rows:
        e = r["evidence"]
        if mode == "balanced":
            label, risk = rank(e, r["neighbors"], intent["ranker"])
            policy = intent["policies"]["balanced"]
            s = (
                label
                if risk is not None
                and policy["target_met"]
                and risk >= policy["threshold"]
                else -1
            )
        else:
            s, _ = suggest(e, prior["policy"])
        exact.append(topics.group[s] if s >= 0 else -1)
        if "features" in r:
            i, p = topics.rank(r["features"])
            raw.append(i)
            score.append(p)
            f = r["features"]
            scope.append(f[0, 8])
            agreement.append(int(f[:, 1].argmax()) == int(f[:, 2].argmax()) == i)
        else:
            raw.append(-1)
            score.append(0)
            scope.append(0)
            agreement.append(False)
    return (
        np.array(exact),
        np.array(raw),
        np.array(score),
        np.array(scope),
        np.array(agreement),
    )


def choose(rows, exact, raw, score, scope, agreement, target):
    best = None
    truth = np.array([r["truth"] for r in rows])
    known = truth >= 0
    hard = np.array([r["group"] == "hard" for r in rows])
    # Judge the fallback on its own accepted rows, so correct exact predictions
    # cannot conceal a weak broad-topic suggestion.
    for minimum_scope in (0.90, 0.95, 0.98, 0.99):
        for t in np.r_[np.arange(0.80, 0.99, 0.005), 0.99, 0.995, 0.999]:
            fallback = (exact < 0) & (score >= t) & (scope >= minimum_scope) & agreement
            offered = fallback & known
            n = int(offered.sum())
            good = int((offered & (raw == truth)).sum())
            if (
                n >= 15
                and good / n >= target
                and not (fallback & hard).any()
                and (fallback & ~known).sum() <= 1
            ):
                candidate = (good, -t, minimum_scope)
                if best is None or candidate > best:
                    best = candidate
    return {
        "threshold": float(-best[1]) if best else 1.01,
        "target_met": bool(best),
        "scope": best[2] if best else 1.0,
    }


def run(root, base):
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    model = Intent(base / "base")
    intent = json.loads((root / "intent.json").read_text(encoding="utf-8"))
    prior = json.loads((base / "intent.json").read_text(encoding="utf-8"))
    examples = Examples(root / "intent_examples.npz", intent["index_sha256"])
    topics = Topics(model.labels)
    bank, _ = banking(V5_CACHE, 42)
    clinc = outsiders(V5_CACHE, bank, 42)
    extra = massive(CACHE)
    hard = {s: hard_negatives(s) for s in ("train", "val", "test")}
    known = {normalized(t) for v in bank.values() for t, _ in v}
    for corpus in (extra, hard):
        for s in corpus:
            corpus[s] = [r for r in corpus[s] if normalized(r[0]) not in known]
    groups = {
        s: {"known": bank[s], "clinc": clinc[s], "massive": extra[s], "hard": hard[s]}
        for s in ("val", "test")
    }
    val = all_rows(model, examples, groups["val"], "val", intent["scope_gate"], topics)
    fit, cal = split_validation(val)
    policy = fit_ranker(fit)
    topics.policy = policy
    policy.update(names=topics.names, mapping_sha256=digest(GROUPS_PATH), policies={})
    for mode, target in (("balanced", 0.985), ("strict", 0.99)):
        exact, raw, score, scope, agreement = ranked(cal, topics, intent, prior, mode)
        policy["policies"][mode] = choose(
            cal, exact, raw, score, scope, agreement, target
        )
    print("Selected thresholds", policy["policies"], flush=True)
    for split, rows in (
        ("validation", cal),
        (
            "test",
            all_rows(
                model, examples, groups["test"], "test", intent["scope_gate"], topics
            ),
        ),
    ):
        policy[split] = {}
        for mode, p in policy["policies"].items():
            exact, raw, score, scope, agreement = ranked(
                rows, topics, intent, prior, mode
            )
            selected = np.where(
                exact >= 0,
                exact,
                np.where(
                    (score >= p["threshold"])
                    & (scope >= p["scope"])
                    & agreement
                    & p["target_met"],
                    raw,
                    -1,
                ),
            )
            policy[split][mode] = evaluate(rows, selected)
            truth = np.array([r["truth"] for r in rows])
            fallback = (exact < 0) & (selected >= 0)
            known = fallback & (truth >= 0)
            policy[split][mode]["fallback"] = {
                "known_accepted": int(known.sum()),
                "known_correct": int((known & (selected == truth)).sum()),
                "unknown_accepted": int((fallback & (truth < 0)).sum()),
            }
        print(split, policy[split], flush=True)
    write_json(root / "topics.json", policy)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--base", type=Path, default=Path("runs/v6_seed42"))
    a = p.parse_args()
    run(a.root, a.base)
