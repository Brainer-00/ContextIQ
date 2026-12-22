"""Fit the neutral specialist on task dialogue training data, then test all domains."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import SGDClassifier, LogisticRegression

from contextiq.data import digest
from training.data import normalized
from contextiq.input import input_problem
from training.train import write_json
from contextiq.assets import CACHE as V6_CACHE
from contextiq.emotion_base import FAMILIES, family_select
from contextiq.onnx_model import OnnxClassifier, MAX_TOKENS
from training.dialogue import CACHE, daily_splits
from contextiq.emotion import text_features, lexical_scores, combine
from contextiq.neutral import NEUTRAL, neutral_scores
from training.emotion_policy import choose_emotions
from training.support import support_splits, SHA
from validation.v6_family_benchmark import cached_scores, measure
from validation.v7_emotion import all_data, add_variants, select_policy, train_rows


def data_for(rows, fine, basic, cache, split):
    texts = [t for t, _ in rows]
    signature = hashlib.sha256(
        json.dumps(texts, ensure_ascii=False).encode()
    ).hexdigest()[:16]
    tag = f"support_{split}_{signature}"
    return {
        "texts": texts,
        "neutral": np.array([y for _, y in rows], bool),
        "fine": cached_scores(fine, "emotion", texts, cache, tag),
        "basic": cached_scores(basic, "basic", texts, cache, tag),
        "valid": np.array(
            [
                not (
                    input_problem(t, fine, MAX_TOKENS)
                    or input_problem(t, basic, MAX_TOKENS)
                )
                for t in texts
            ]
        ),
    }


def neutral_inputs(d, weights, bias):
    task = 1 / (
        1 + np.exp(-np.clip(text_features(d["texts"]) @ weights + bias, -60, 60))
    )
    return np.column_stack(
        (
            task,
            d["fine"][:, -1],
            d["basic"][:, NEUTRAL],
            d["lexical"][:, NEUTRAL],
            d["fine"][:, :-1].max(axis=1),
            np.delete(d["basic"], NEUTRAL, axis=1).max(axis=1),
        )
    )


def neutral_stats(d, pred):
    y = d["neutral"]
    pred = pred & d["valid"]
    true = int((pred & y).sum())
    accepted = int(pred.sum())
    return {
        "total": len(y),
        "true_neutral": int(y.sum()),
        "suggested_neutral": accepted,
        "correct_neutral": true,
        "false_neutral": accepted - true,
        "precision": true / accepted if accepted else None,
        "recall": true / int(y.sum()) if y.any() else None,
    }


def run(root, base, cache=CACHE):
    old = json.loads((base / "families_cross_domain.json").read_text(encoding="utf-8"))
    first = json.loads((root / "emotion.json").read_text(encoding="utf-8"))
    daily = daily_splits(cache)
    support = support_splits(cache)
    corpora = train_rows(cache, daily)
    held = {normalized(t) for s in ("validation", "test") for t, _ in support[s]}
    # Exclude all cross-corpus held-out duplicates before training.
    existing = {normalized(t) for rows in corpora.values() for t, _ in rows}
    from validation.v6_emotion_benchmark import load_rows
    from validation.v6_emotion_cross_domain import dair_rows

    evaluation = {
        normalized(t) for split in ("validation", "test") for t, _ in daily[split]
    }
    for gs, ds in (("dev", "validation"), ("test", "test")):
        evaluation.update(normalized(t) for t in load_rows(V6_CACHE, gs)[0])
        evaluation.update(normalized(t) for t in dair_rows(V6_CACHE, ds)[0])
    texts, labels, sw = [], [], []
    for name, rows in corpora.items():
        for t, y in rows:
            if normalized(t) not in held:
                texts.append(t)
                labels.append(bool(y[NEUTRAL]))
                sw.append({"go": 1.0, "dair": 1.0, "daily": 3.0}[name])
    for t, y in support["train"]:
        if normalized(t) not in evaluation and normalized(t) not in existing:
            texts.append(t)
            labels.append(bool(y))
            sw.append(3.0)
    model = SGDClassifier(
        loss="log_loss", alpha=2e-5, max_iter=60, random_state=42, average=True
    )
    model.fit(text_features(texts), labels, sample_weight=np.array(sw))
    weights = model.coef_[0].astype(np.float32)
    bias = np.float32(model.intercept_[0])
    np.savez_compressed(root / "neutral_weights.npz", weights=weights, bias=bias)
    with np.load(root / "emotion_weights.npz", allow_pickle=False) as f:
        lexical_weights, lexical_bias = f["weights"], f["bias"]
    fine = OnnxClassifier("emotion", V6_CACHE, threads=4)
    basic = OnnxClassifier("basic", V6_CACHE, threads=4)
    dev = all_data(daily, cache, fine, basic, "validation")
    add_variants(dev, lexical_weights, lexical_bias)
    # Preserve common-label calibration on the two established family corpora.
    methods, thresholds = select_policy({k: dev[k] for k in ("go", "dair")})
    dev["support"] = data_for(support["validation"], fine, basic, cache, "validation")
    for n, d in dev.items():
        if n != "support":
            d["neutral"] = d["y"][:, NEUTRAL]
        d["lexical"] = lexical_scores(d["texts"], lexical_weights, lexical_bias)
        d["x"] = neutral_inputs(d, weights, bias)
    # Fit the score combiner on half of each development source, independently
    # select its threshold on the other half. Each domain receives equal weight.
    fit_x, fit_y, fit_w = [], [], []
    calibration = {}
    for name, d in dev.items():
        fit, cal = np.array_split(
            np.random.default_rng(21).permutation(len(d["texts"])), 2
        )
        fit = fit[d["valid"][fit]]
        fit_x.extend(d["x"][fit])
        fit_y.extend(d["neutral"][fit])
        fit_w.extend([1000 / len(fit)] * len(fit))
        calibration[name] = {
            k: (v[cal] if isinstance(v, np.ndarray) else v) for k, v in d.items()
        }
    combine_model = LogisticRegression(C=10, max_iter=500, random_state=42)
    combine_model.fit(fit_x, fit_y, sample_weight=fit_w)
    neutral_policy = {
        "weights": combine_model.coef_[0].tolist(),
        "bias": float(combine_model.intercept_[0]),
    }
    candidates = []
    for t in np.r_[np.arange(0.3, 0.99, 0.005), 0.99, 0.995]:
        stats = {}
        for name, d in calibration.items():
            p = combine_model.predict_proba(d["x"])[:, 1]
            stats[name] = neutral_stats(d, p >= t)
        represented = [v for v in stats.values() if v["true_neutral"] >= 20]
        if represented and all(
            v["suggested_neutral"] >= 5 and v["precision"] >= 0.83 for v in represented
        ):
            c = sum(v["correct_neutral"] for v in represented)
            n = sum(v["suggested_neutral"] for v in represented)
            if c / n >= 0.90:
                candidates.append(
                    (np.mean([v["recall"] for v in represented]), c / n, -t)
                )
    threshold = float(-max(candidates)[2]) if candidates else 1.01
    neutral_policy["threshold"] = threshold
    # The task-dialogue operating point is calibrated separately. Only use it
    # for banking-scope input, not arbitrary general text.
    sd = calibration["support"]
    sp = combine_model.predict_proba(sd["x"])[:, 1]
    task = []
    for t in np.r_[np.arange(0.30, 0.99, 0.005), 0.99, 0.995]:
        stats = neutral_stats(sd, sp >= t)
        if stats["suggested_neutral"] >= 20 and (stats["precision"] or 0) >= 0.95:
            task.append((stats["correct_neutral"], -t))
    neutral_policy["task_threshold"] = float(-max(task)[1]) if task else 1.01
    print(
        "Neutral threshold",
        threshold,
        "methods",
        methods,
        "family thresholds",
        thresholds,
        flush=True,
    )
    final = {
        **first,
        "methods": methods,
        "thresholds": thresholds,
        "neutral": neutral_policy,
        "neutral_weights_sha256": digest(root / "neutral_weights.npz"),
        "support_sha256": SHA,
        "neutral_train_total": len(texts),
    }
    for split, data in (
        ("validation", dev),
        ("test", all_data(daily, cache, fine, basic, "test")),
    ):
        if split == "test":
            add_variants(data, lexical_weights, lexical_bias)
            data["support"] = data_for(support["test"], fine, basic, cache, "test")
        result = {}
        for name, d in data.items():
            if name != "support":
                d["neutral"] = d["y"][:, NEUTRAL]
            lex = lexical_scores(d["texts"], lexical_weights, lexical_bias)
            neutral = neutral_scores(
                d["texts"], d["fine"], d["basic"], lex, weights, bias, neutral_policy
            )
            result[name] = {
                "specialist": neutral_stats(d, neutral >= threshold),
                "prior_neutral": neutral_stats(
                    d, d["fine"][:, -1] >= old["thresholds"][NEUTRAL]
                ),
                "task_specialist": neutral_stats(
                    d, neutral >= neutral_policy["task_threshold"]
                ),
            }
            if name != "support":
                p = combine(d["variants"], methods)
                oldp = combine(d["variants"], old["methods"])
                selected = (
                    choose_emotions(p, thresholds, neutral, threshold)
                    & d["valid"][:, None]
                )
                result[name]["v7"] = measure(
                    d["y"],
                    selected,
                    np.column_stack(
                        [
                            p[:, i] if i != NEUTRAL else neutral
                            for i in range(len(FAMILIES))
                        ]
                    ),
                )
                result[name]["v6"] = measure(
                    d["y"],
                    family_select(oldp, old["thresholds"]) & d["valid"][:, None],
                    oldp,
                )
        final[split] = result
        print(
            split,
            {
                k: {
                    m: {
                        a: v.get(a)
                        for a in (
                            "coverage",
                            "precision",
                            "recall",
                            "correct_neutral",
                            "false_neutral",
                        )
                    }
                    for m, v in r.items()
                }
                for k, r in result.items()
            },
            flush=True,
        )
    write_json(root / "emotion_final.json", final)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--base", type=Path, default=Path("runs/v6_seed42"))
    a = p.parse_args()
    run(a.root, a.base)
