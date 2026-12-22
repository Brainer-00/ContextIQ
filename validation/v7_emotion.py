"""Fit independent lexical evidence on training data; calibrate on development only."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import SGDClassifier

from contextiq.v5.data import digest, normalized
from contextiq.v5.predict import input_problem
from contextiq.v5.train import write_json
from contextiq.v6.assets import ASSETS, CACHE as V6_CACHE
from contextiq.v6.emotion import FAMILIES, LABELS, group_truth, family_select
from contextiq.v6.onnx_model import OnnxClassifier, MAX_TOKENS
from contextiq.v7.dialogue import CACHE, daily_splits, HASHES
from contextiq.v7.emotion import text_features, lexical_scores, evidence, combine
from validation.v6_emotion_benchmark import load_rows
from validation.v6_emotion_cross_domain import dair_rows, datasets, scores
from validation.v6_family_benchmark import cached_scores, measure

TRAIN = {
    "go-train.tsv": (
        "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/train.tsv",
        "1c254a142be5c00e80d819b9ae1bbd36d94b2eeb8f4b1271846508d57e57d9c5",
    ),
    "dair-train.parquet": (
        "https://huggingface.co/datasets/dair-ai/emotion/resolve/cab853a1dbdf4c42c2b3ef2173804746df8825fe/split/train-00000-of-00001.parquet",
        "10817f0f2ea42358bc62f69a09dfb8bd71701727df6d5a387bea742f3ea06417",
    ),
}


def fetch_train(name, cache):
    path = cache / name
    if not path.exists():
        temp = path.with_suffix(".part")
        urlretrieve(TRAIN[name][0], temp)
        if digest(temp) != TRAIN[name][1]:
            temp.unlink()
            raise ValueError("Training dataset checksum mismatch")
        temp.replace(path)
    if digest(path) != TRAIN[name][1]:
        raise ValueError("Training dataset checksum mismatch")
    return path


def onehot(labels):
    return np.eye(len(FAMILIES), dtype=bool)[[FAMILIES.index(x) for x in labels]]


def train_rows(cache, daily):
    # Training-only; remove normalized overlap with every downstream validation/test corpus.
    held = set()
    for go_split, dair_split in (("dev", "validation"), ("test", "test")):
        for texts, _ in (
            load_rows(V6_CACHE, go_split),
            dair_rows(V6_CACHE, dair_split),
        ):
            held.update(normalized(t) for t in texts)
        held.update(normalized(t) for t, _ in daily[dair_split])
    go = []
    for row in (
        fetch_train("go-train.tsv", cache).read_text(encoding="utf-8").splitlines()
    ):
        text, labels, _ = row.split("\t")
        y = np.zeros(len(LABELS), bool)
        y[list(map(int, labels.split(",")))] = True
        go.append((text, group_truth(y[None, :])[0]))
    table = pq.read_table(fetch_train("dair-train.parquet", cache))
    map_dair = ("sadness", "joy", "joy", "anger", "fear", "surprise")
    dair = list(
        zip(
            table["text"].to_pylist(),
            onehot([map_dair[i] for i in table["label"].to_pylist()]),
            strict=True,
        )
    )
    dialogue = [(t, onehot([l])[0]) for t, l in daily["train"]]
    result = {}
    seen = held.copy()
    for name, rows in (("go", go), ("dair", dair), ("daily", dialogue)):
        dedup = {}
        for t, y in rows:
            key = normalized(t)
            if key and key not in seen:
                dedup.setdefault(key, []).append((t, y))
        result[name] = [
            v[0]
            for v in dedup.values()
            if all(np.array_equal(y, v[0][1]) for _, y in v)
        ]
        seen.update(dedup)
    return result


def fit_lexical(cache, daily, root):
    corpora = train_rows(cache, daily)
    texts, labels, weights = [], [], []
    for name, rows in corpora.items():
        weight = {"go": 1.0, "dair": 1.5, "daily": 4.0}[name]
        texts.extend(t for t, _ in rows)
        labels.extend(y for _, y in rows)
        weights.extend([weight] * len(rows))
    print("Training rows", {k: len(v) for k, v in corpora.items()}, flush=True)
    x = text_features(texts)
    y = np.stack(labels)
    coefs, biases = [], []
    for i, family in enumerate(FAMILIES):
        model = SGDClassifier(
            loss="log_loss",
            alpha=2e-5,
            max_iter=35,
            tol=1e-4,
            random_state=42,
            average=True,
        )
        model.fit(x, y[:, i], sample_weight=np.asarray(weights))
        coefs.append(model.coef_[0].astype(np.float32))
        biases.append(model.intercept_[0])
        print("Trained", family, flush=True)
    p = root / "emotion_weights.npz"
    np.savez_compressed(
        p, weights=np.stack(coefs), bias=np.array(biases, dtype=np.float32)
    )
    return (
        {k: len(v) for k, v in corpora.items()},
        np.stack(coefs),
        np.array(biases, dtype=np.float32),
    )


def all_data(daily, cache, fine, basic, split):
    go_split = "dev" if split == "validation" else "test"
    result = datasets(V6_CACHE, fine, basic, split, go_split)
    result["go"]["texts"] = load_rows(V6_CACHE, go_split)[0]
    result["dair"]["texts"] = dair_rows(V6_CACHE, split)[0]
    texts = [t for t, _ in daily[split]]
    y = onehot([l for _, l in daily[split]])
    signature = hashlib.sha256(
        json.dumps(texts, ensure_ascii=False).encode()
    ).hexdigest()[:16]
    tag = f"daily_{split}_{signature}"
    p = cached_scores(fine, "emotion", texts, cache, tag)
    b = cached_scores(basic, "basic", texts, cache, tag)
    valid = np.array(
        [
            not (
                input_problem(t, fine, MAX_TOKENS)
                or input_problem(t, basic, MAX_TOKENS)
            )
            for t in texts
        ]
    )
    result["daily"] = {"texts": texts, "y": y, "fine": p, "basic": b, "valid": valid}
    return result


def add_variants(data, weights, bias):
    for d in data.values():
        d["variants"] = evidence(
            d["fine"], d["basic"], lexical_scores(d["texts"], weights, bias)
        )


def select_policy(data, target=0.90):
    methods, cutoffs = [], []
    for i, family in enumerate(FAMILIES):
        options = []
        for method in data["go"]["variants"]:
            for threshold in np.r_[np.arange(0.10, 0.98, 0.025), 0.98, 0.99, 0.995]:
                counts = []
                for name, d in data.items():
                    y = d["y"][:, i]
                    if y.sum() < 20:
                        continue
                    accept = (d["variants"][method][:, i] >= threshold) & d["valid"]
                    counts.append(
                        (int(y.sum()), int((accept & y).sum()), int(accept.sum()))
                    )
                if not counts or any(n < 5 or c / n < 0.82 for _, c, n in counts):
                    continue
                precision = sum(c for _, c, _ in counts) / sum(n for _, _, n in counts)
                if precision >= target:
                    options.append(
                        (
                            np.mean([c / k for k, c, _ in counts]),
                            precision,
                            -threshold,
                            method,
                        )
                    )
        if options:
            _, _, negative, method = max(options)
            methods.append(method)
            cutoffs.append(float(-negative))
        else:
            methods.append("fine_max")
            cutoffs.append(1.01)
        print("Calibrated", family, methods[-1], cutoffs[-1], flush=True)
    return methods, cutoffs


def report(data, methods, thresholds, old):
    result = {}
    for name, d in data.items():
        p = combine(d["variants"], methods)
        before = scores(d, old["methods"])
        result[name] = {
            "v7": measure(
                d["y"], family_select(p, thresholds) & d["valid"][:, None], p
            ),
            "v6": measure(
                d["y"],
                family_select(before, old["thresholds"]) & d["valid"][:, None],
                before,
            ),
        }
    print(
        {
            n: {
                k: {m: v[m] for m in ("coverage", "precision", "macro_recall")}
                for k, v in r.items()
            }
            for n, r in result.items()
        },
        flush=True,
    )
    return result


def run(root, base, cache=CACHE):
    root.mkdir(parents=True, exist_ok=True)
    daily = daily_splits(cache)
    train_counts, weights, bias = fit_lexical(cache, daily, root)
    fine = OnnxClassifier("emotion", V6_CACHE, threads=4)
    basic = OnnxClassifier("basic", V6_CACHE, threads=4)
    old = json.loads((base / "families_cross_domain.json").read_text(encoding="utf-8"))
    dev = all_data(daily, cache, fine, basic, "validation")
    add_variants(dev, weights, bias)
    methods, thresholds = select_policy(dev)
    policy = {
        "version": 7,
        "labels": list(FAMILIES),
        "methods": methods,
        "thresholds": thresholds,
        "asset_sha256": {
            k: ASSETS[k][1]
            for k in (
                "emotion.onnx",
                "emotion_tokenizer.json",
                "basic.onnx",
                "basic_tokenizer.json",
            )
        },
        "weights_sha256": digest(root / "emotion_weights.npz"),
        "training_counts": train_counts,
        "daily_sha256": HASHES,
        "source_sha256": {n: h for n, (_, h) in TRAIN.items()},
    }
    policy["validation"] = report(dev, methods, thresholds, old)
    test = all_data(daily, cache, fine, basic, "test")
    add_variants(test, weights, bias)
    policy["test"] = report(test, methods, thresholds, old)
    write_json(root / "emotion.json", policy)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--base", type=Path, default=Path("runs/v6_seed42"))
    a = p.parse_args()
    run(a.root, a.base)
