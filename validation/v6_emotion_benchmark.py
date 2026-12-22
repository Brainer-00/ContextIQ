"""Evaluate a fixed multi-label emotion policy on the official GoEmotions split."""

import argparse
from pathlib import Path
import csv

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from contextiq.input import input_problem
from training.train import write_json
from contextiq.assets import CACHE, ASSETS, fetch
from contextiq.emotion_base import LABELS, predict_scores
from training.emotion_policy import selection, calibrate
from contextiq.onnx_model import OnnxClassifier, MAX_TOKENS


def load_rows(cache, split):
    assert fetch("emotions.txt", cache).read_text().splitlines() == list(LABELS)
    with fetch(split + ".tsv", cache).open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    y = np.zeros((len(rows), len(LABELS)), dtype=bool)
    for i, (_, labels, _) in enumerate(rows):
        y[i, [int(label) for label in labels.split(",")]] = True
    return [r[0] for r in rows], y


def measure(y, chosen):
    correct = (y & chosen).sum()
    predicted = int(chosen.sum())
    covered = chosen.any(axis=1)
    wrong_messages = (chosen & ~y).any(axis=1)
    return {
        "messages": len(y),
        "suggested_messages": int(covered.sum()),
        "reviewed_messages": int((~covered).sum()),
        "coverage": float(covered.mean()),
        "label_predictions": predicted,
        "correct_labels": int(correct),
        "wrong_labels": int(predicted - correct),
        "precision": float(correct / predicted) if predicted else None,
        "recall": float(recall_score(y, chosen, average="micro", zero_division=0)),
        "micro_f1": float(f1_score(y, chosen, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y, chosen, average="macro", zero_division=0)),
        "messages_with_wrong_suggestion": int(wrong_messages.sum()),
        "all_suggestions_correct_messages": int((covered & ~wrong_messages).sum()),
        "per_label": {
            label: {
                "support": int(y[:, i].sum()),
                "predicted": int(chosen[:, i].sum()),
                "correct": int((y[:, i] & chosen[:, i]).sum()),
                "precision": float(
                    precision_score(y[:, i], chosen[:, i], zero_division=0)
                ),
                "recall": float(recall_score(y[:, i], chosen[:, i], zero_division=0)),
            }
            for i, label in enumerate(LABELS)
        },
    }


def evaluate(root, cache=CACHE):
    model = OnnxClassifier("emotion", cache)
    report = {
        "model": "SamLowe/roberta-base-go_emotions-onnx",
        "labels": list(LABELS),
        "asset_sha256": {
            n: ASSETS[n][1] for n in ("emotion.onnx", "emotion_tokenizer.json")
        },
        "encoding": "singleton",
    }
    for split in ("dev", "test"):
        texts, y = load_rows(cache, split)
        path = cache / f"emotion_{split}_singleton.npy"
        if path.exists():
            p = np.load(path)
            if p.shape != y.shape:
                raise ValueError("Invalid cached emotion scores")
        else:
            scores = []
            for i, text in enumerate(texts):
                scores.append(predict_scores(model, [text])[0])
                if (i + 1) % 1000 == 0:
                    print(split, i + 1, len(texts), flush=True)
            p = np.array(scores)
            np.save(path, p)
        valid = np.array([input_problem(t, model, MAX_TOKENS) is None for t in texts])
        if split == "dev":
            thresholds = calibrate(y[valid], p[valid])
            report["thresholds"] = thresholds
            report["disabled_labels"] = [l for l, t in zip(LABELS, thresholds) if t > 1]
        chosen = selection(p, thresholds) & valid[:, None]
        metrics = measure(y, chosen)
        metrics["raw_top1_hit"] = float(y[np.arange(len(y)), p.argmax(axis=1)].mean())
        metrics["default_0_5"] = measure(y, selection(p, [0.5] * len(LABELS)))
        report[split] = metrics
        print(
            split,
            {k: v for k, v in metrics.items() if k not in ("per_label", "default_0_5")},
            flush=True,
        )
        if split == "dev":
            print("Disabled labels", report["disabled_labels"], flush=True)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "emotion.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=CACHE)
    args = p.parse_args()
    evaluate(args.root, args.cache)
