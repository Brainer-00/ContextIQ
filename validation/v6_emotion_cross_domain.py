"""Audit emotion evidence on the original six-label Twitter task as well as GoEmotions."""

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from contextiq.input import input_problem
from training.train import write_json
from contextiq.assets import CACHE, ASSETS, fetch
from contextiq.emotion_base import FAMILIES, family_scores, family_select
from training.emotion_policy import group_truth
from contextiq.onnx_model import OnnxClassifier, MAX_TOKENS
from validation.v6_emotion_benchmark import load_rows
from validation.v6_family_benchmark import cached_scores, measure

METHODS = ("fine_max", "fine_union", "basic", "blend", "blend_union")


def dair_rows(cache, split):
    table = pq.read_table(fetch(f"dair-{split}.parquet", cache))
    labels = ("sadness", "joy", "joy", "anger", "fear", "surprise")
    y = np.zeros((len(table), len(FAMILIES)), bool)
    for i, v in enumerate(table["label"].to_pylist()):
        y[i, FAMILIES.index(labels[v])] = True
    return table["text"].to_pylist(), y


def datasets(cache, model, basic, split, go_split):
    data = {}
    for name, (texts, y), tag in (
        ("go", load_rows(cache, go_split), go_split),
        ("dair", dair_rows(cache, split), f"dair_{split}"),
    ):
        if name == "go":
            y = group_truth(y)
        fine = cached_scores(model, "emotion", texts, cache, tag)
        b = cached_scores(basic, "basic", texts, cache, tag)
        valid = np.array([input_problem(t, model, MAX_TOKENS) is None for t in texts])
        data[name] = {"y": y, "fine": fine, "basic": b, "valid": valid}
    return data


def scores(data, methods):
    variants = {m: family_scores(data["fine"], data["basic"], m) for m in set(methods)}
    return np.stack([variants[m][:, i] for i, m in enumerate(methods)], axis=1)


def fit(dev):
    # Per-family selection: require good precision across both development
    # domains where the family is actually represented, with a support floor.
    methods = []
    thresholds = []
    for i, g in enumerate(FAMILIES):
        best = None
        for method in METHODS:
            groups = [
                (
                    d["y"][:, i],
                    family_scores(d["fine"], d["basic"], method)[:, i],
                    d["valid"],
                )
                for d in dev.values()
            ]
            for t in np.r_[np.arange(0.05, 0.98, 0.025), 0.98, 0.99, 0.995]:
                stats = []
                for y, p, valid in groups:
                    chosen = (p >= t) & valid
                    n = int(chosen.sum())
                    correct = int((chosen & y).sum())
                    stats.append((int(y.sum()), correct, n))
                sample = sum(v[2] for v in stats)
                correct = sum(v[1] for v in stats)
                if sample < 12:
                    continue
                # DAIR has no neutral or disgust labels; no claim can be made
                # about these families there, but erroneous DAIR suggestions count.
                represented = [
                    (support, c, n) for support, c, n in stats if support >= 20
                ]
                # A dataset without this label cannot calibrate its sensitivity or precision.
                # Use only datasets that annotate the family; report both test outcomes.
                if len(represented) < len(stats):
                    represented_count = sum(n for _, _, n in represented)
                    if represented_count < 12:
                        continue
                    precision = sum(c for _, c, _ in represented) / represented_count
                else:
                    precision = correct / sample
                if not represented:
                    continue
                robust = all(n >= 6 and c / n >= 0.82 for _, c, n in represented)
                feasible = precision >= 0.90 and robust
                balance = np.mean([c / support for support, c, _ in represented])
                rank = (
                    feasible,
                    balance
                    if feasible
                    else min(
                        precision / 0.90,
                        min((c / n if n else 0) / 0.82 for _, c, n in represented),
                    ),
                    correct,
                )
                if best is None or rank > best[0]:
                    best = rank, method, float(t), precision, stats
        if best is None or not best[0][0]:
            methods.append(best[1] if best else "fine_union")
            thresholds.append(1.01)
        else:
            methods.append(best[1])
            thresholds.append(best[2])
        print(g, best, "selected", methods[-1], thresholds[-1], flush=True)
    return methods, thresholds


def evaluate(root, cache=CACHE):
    model = OnnxClassifier("emotion", cache, threads=3)
    basic = OnnxClassifier("basic", cache, threads=3)
    dev = datasets(cache, model, basic, "validation", "dev")
    methods, thresholds = fit(dev)
    policy = {
        "labels": list(FAMILIES),
        "methods": methods,
        "thresholds": thresholds,
        "asset_sha256": {
            n: ASSETS[n][1]
            for n in (
                "emotion.onnx",
                "emotion_tokenizer.json",
                "basic.onnx",
                "basic_tokenizer.json",
            )
        },
    }
    for split, data in (
        ("validation", dev),
        ("test", datasets(cache, model, basic, "test", "test")),
    ):
        report = {}
        for corpus, d in data.items():
            p = scores(d, methods)
            report[corpus] = measure(
                d["y"], family_select(p, thresholds) & d["valid"][:, None], p
            )
        policy[split] = report
        print(
            split,
            {
                k: {
                    m: v[m]
                    for m in ("coverage", "precision", "raw_top1_hit", "macro_recall")
                }
                for k, v in report.items()
            },
            flush=True,
        )
    write_json(root / "families_cross_domain.json", policy)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=CACHE)
    a = p.parse_args()
    evaluate(a.root, a.cache)
