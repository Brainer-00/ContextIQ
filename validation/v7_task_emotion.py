"""Train on composed task messages; development/test pairs use disjoint human labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import SGDClassifier

from contextiq.data import digest
from training.data import normalized
from contextiq.input import input_problem
from training.train import write_json
from contextiq.assets import CACHE as V6_CACHE
from contextiq.emotion_base import FAMILIES, family_select
from training.emotion_policy import group_truth
from contextiq.onnx_model import OnnxClassifier, MAX_TOKENS
from training.dialogue import daily_splits, CACHE
from contextiq.emotion import text_features, lexical_scores
from training.support import support_splits
from validation.v7_emotion import train_rows, onehot
from validation.v6_emotion_benchmark import load_rows
from validation.v6_emotion_cross_domain import dair_rows
from validation.v6_family_benchmark import cached_scores, measure

NEUTRAL = FAMILIES.index("neutral")


def pairs(source, neutrals, cap, seed):
    rng = np.random.default_rng(seed)
    result = []
    for i, g in enumerate(FAMILIES):
        if g == "neutral":
            idx = rng.choice(len(neutrals), min(cap * 2, len(neutrals)), replace=False)
            result.extend((neutrals[j], onehot(["neutral"])[0]) for j in idx)
            continue
        rows = [
            (t, y)
            for t, y in source
            if y[i] and y.sum() == 1 and 3 <= len(t.split()) <= 16
        ]
        for idx in rng.choice(len(rows), min(len(rows), cap), replace=False):
            t, y = rows[idx]
            n = neutrals[int(rng.integers(len(neutrals)))]
            t = t.strip(" .!?")
            n = n.strip(" .!?")
            text = n + ". " + t + "." if rng.random() < 0.5 else t + ". " + n + "?"
            result.append((text, y))
    rng.shuffle(result)
    return result


def real_rows(split):
    gs = "dev" if split == "validation" else "test"
    t, y = load_rows(V6_CACHE, gs)
    out = list(zip(t, group_truth(y), strict=True))
    t, y = dair_rows(V6_CACHE, split)
    out += list(zip(t, y, strict=True))
    return out


def fit(root, support, daily):
    corpora = train_rows(CACHE, daily)
    held = {normalized(t) for s in ("validation", "test") for t, _ in support[s]}
    source = [
        (t, y)
        for rows in corpora.values()
        for t, y in rows
        if normalized(t) not in held
    ]
    neutral = [t for t, y in support["train"] if y == 1 and 4 <= len(t.split()) <= 18]
    composed = pairs(source, neutral, 1500, 358)
    rng = np.random.default_rng(498)
    base = []
    for i in range(len(FAMILIES)):
        eligible = [(t, y) for t, y in source if y[i]]
        base.extend(
            eligible[j]
            for j in rng.choice(len(eligible), min(2500, len(eligible)), replace=False)
        )
    rows = base + composed
    x = text_features([t for t, _ in rows])
    y = np.stack([y for _, y in rows])
    weight = np.r_[np.ones(len(base)), np.full(len(composed), 3.0)]
    w, b = [], []
    for i, g in enumerate(FAMILIES):
        model = SGDClassifier(
            loss="log_loss", alpha=2e-5, max_iter=60, random_state=42, average=True
        )
        model.fit(x, y[:, i], sample_weight=weight)
        w.append(model.coef_[0].astype(np.float32))
        b.append(model.intercept_[0])
    out = root / "task_emotion_weights.npz"
    w = np.stack(w)
    b = np.array(b, np.float32)
    np.savez_compressed(out, weights=w, bias=b)
    return w, b, len(base), len(composed)


def points(texts, y, model, basic, lexical, cache, split):
    sig = hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()[
        :16
    ]
    tag = f"task_{split}_{sig}"
    fine = cached_scores(model, "emotion", texts, cache, tag)
    b = cached_scores(basic, "basic", texts, cache, tag)
    valid = np.array(
        [
            not (
                input_problem(t, model, MAX_TOKENS)
                or input_problem(t, basic, MAX_TOKENS)
            )
            for t in texts
        ]
    )
    return {
        "texts": texts,
        "y": y,
        "fine": fine,
        "basic": b,
        "valid": valid,
        "lexical": lexical,
    }


def run(root):
    from contextiq.emotion import evidence, combine

    support = support_splits()
    daily = daily_splits()
    w, b, n, m = fit(root, support, daily)
    fine = OnnxClassifier("emotion", V6_CACHE, threads=4)
    basic = OnnxClassifier("basic", V6_CACHE, threads=4)
    old = json.loads((root / "emotion_final.json").read_text(encoding="utf-8"))
    with np.load(root / "emotion_weights.npz", allow_pickle=False) as f:
        ow, ob = f["weights"], f["bias"]
    policy = {
        "version": 7,
        "weights_sha256": digest(root / "task_emotion_weights.npz"),
        "real_training_rows": n,
        "composed_training_rows": m,
    }
    for split, seed in (("validation", 641), ("test", 942)):
        neutral = [t for t, l in support[split] if l == 1 and 4 <= len(t.split()) <= 18]
        rows = pairs(real_rows(split), neutral, 100, seed)
        texts = [t for t, _ in rows]
        y = np.stack([y for _, y in rows])
        lex = lexical_scores(texts, w, b)
        d = points(texts, y, fine, basic, lex, CACHE, split)
        variants = evidence(d["fine"], d["basic"], lex)
        before = combine(
            evidence(d["fine"], d["basic"], lexical_scores(texts, ow, ob)),
            old["methods"],
        )
        if split == "validation":
            methods = []
            thresholds = []
            for i, g in enumerate(FAMILIES):
                options = []
                for name, p in variants.items():
                    for t in np.r_[np.arange(0.25, 0.99, 0.025), 0.99, 0.995]:
                        mask = (p[:, i] >= t) & d["valid"]
                        count = int(mask.sum())
                        correct = int((mask & y[:, i]).sum())
                        if count >= 12 and correct / count >= 0.95:
                            options.append((correct, correct / count, -t, name))
                if options:
                    _, _, t, name = max(options)
                    methods.append(name)
                    thresholds.append(float(-t))
                else:
                    methods.append("fine_max")
                    thresholds.append(1.01)
            policy.update(methods=methods, thresholds=thresholds)
            print("Task policy", methods, thresholds, flush=True)
        p = combine(variants, policy["methods"])
        policy[split] = {
            "adapted": measure(
                y, family_select(p, policy["thresholds"]) & d["valid"][:, None], p
            ),
            "reference": measure(
                y,
                family_select(before, old["thresholds"]) & d["valid"][:, None],
                before,
            ),
        }
        print(
            split,
            {
                k: {n: v[n] for n in ("coverage", "precision", "recall")}
                for k, v in policy[split].items()
            },
            flush=True,
        )
    write_json(root / "task_emotion.json", policy)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    run(a.root)
