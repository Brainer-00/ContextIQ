"""Compare grouped emotion evidence on development and lock a policy."""

import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score, recall_score

from contextiq.v5.predict import input_problem
from contextiq.v5.train import write_json
from contextiq.v6.assets import ASSETS, CACHE
from contextiq.v6.emotion import (
    FAMILIES,
    group_truth,
    family_scores,
    family_select,
    family_calibrate,
)
from contextiq.v6.onnx_model import OnnxClassifier, MAX_TOKENS
from validation.v6_emotion_benchmark import load_rows


def measure(y, chosen, raw):
    correct = y & chosen
    covered = chosen.any(axis=1)
    wrong = chosen & ~y
    accepted = int(chosen.sum())
    return {
        "total": len(y),
        "coverage": float(covered.mean()),
        "suggested_messages": int(covered.sum()),
        "correct_labels": int(correct.sum()),
        "wrong_labels": int(wrong.sum()),
        "label_predictions": accepted,
        "precision": float(correct.sum() / accepted) if accepted else None,
        "recall": float(recall_score(y, chosen, average="micro", zero_division=0)),
        "macro_recall": float(
            recall_score(y, chosen, average="macro", zero_division=0)
        ),
        "micro_f1": float(f1_score(y, chosen, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y, chosen, average="macro", zero_division=0)),
        "raw_top1_hit": float(y[np.arange(len(y)), raw.argmax(axis=1)].mean()),
        "wrong_messages": int(wrong.any(axis=1).sum()),
        "all_suggestions_correct_messages": int((covered & ~wrong.any(axis=1)).sum()),
        "per_family": {
            g: {
                "known": int(y[:, i].sum()),
                "accepted": int(chosen[:, i].sum()),
                "correct": int(correct[:, i].sum()),
            }
            for i, g in enumerate(FAMILIES)
        },
    }


def cached_scores(model, name, texts, cache, split):
    from contextiq.v6.emotion import predict_scores
    from contextiq.v6.onnx_model import softmax

    path = cache / f"{name}_{split}_singleton.npy"
    if not path.exists():
        result = []
        for i, text in enumerate(texts):
            result.append(
                (
                    predict_scores(model, [text])
                    if name == "emotion"
                    else softmax(model.logits([text]))
                )[0]
            )
            if (i + 1) % 1000 == 0:
                print(name, split, i + 1, flush=True)
        np.save(path, np.array(result))
    return np.load(path)


def evaluate(root, cache=CACHE):
    model = OnnxClassifier("emotion", cache)
    basic_model = OnnxClassifier("basic", cache)
    options = {}
    for split in ("dev", "test"):
        texts, y = load_rows(cache, split)
        y = group_truth(y)
        fine = cached_scores(model, "emotion", texts, cache, split)
        basic = cached_scores(basic_model, "basic", texts, cache, split)
        valid = np.array([input_problem(t, model, MAX_TOKENS) is None for t in texts])
        if split == "dev":
            for method in ("fine_max", "fine_union", "basic", "blend", "blend_union"):
                p = family_scores(fine, basic, method)
                thresholds = family_calibrate(y[valid], p[valid])
                result = measure(y, family_select(p, thresholds) & valid[:, None], p)
                options[method] = {"thresholds": thresholds, "metrics": result}
                print(
                    method,
                    {
                        k: result[k]
                        for k in (
                            "coverage",
                            "precision",
                            "macro_recall",
                            "raw_top1_hit",
                        )
                    },
                    "enabled",
                    sum(t <= 1 for t in thresholds),
                    flush=True,
                )
            method = max(
                options,
                key=lambda m: (
                    sum(t <= 1 for t in options[m]["thresholds"]),
                    options[m]["metrics"]["macro_recall"],
                    options[m]["metrics"]["coverage"],
                ),
            )
            thresholds = options[method]["thresholds"]
            print("Selected", method, thresholds, flush=True)
        else:
            p = family_scores(fine, basic, method)
            test = measure(y, family_select(p, thresholds) & valid[:, None], p)
    report = {
        "labels": list(FAMILIES),
        "method": method,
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
        "validation": options[method]["metrics"],
        "development_options": options,
        "test": test,
    }
    print("Emotion test", test, flush=True)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "families.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=CACHE)
    a = p.parse_args()
    evaluate(a.root, a.cache)
