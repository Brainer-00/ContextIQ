"""Test compositional emotion inference on disjoint human-labeled source utterances."""

import argparse
import json
from pathlib import Path

import numpy as np

from contextiq.v5.train import write_json
from contextiq.v6.assets import CACHE
from contextiq.v6.emotion import FAMILIES
from contextiq.v7.emotion import SupportEmotion
from contextiq.v7.composition import clause_candidate
from contextiq.v7.support import support_splits
from validation.v6_emotion_cross_domain import dair_rows


def cases(split, seed, support):
    rng = np.random.default_rng(seed)
    texts, y = dair_rows(CACHE, split)
    neutral = [t for t, label in support if label == 1 and 4 <= len(t.split()) <= 15]
    result = []
    for i, g in enumerate(FAMILIES):
        if g in ("neutral", "disgust"):
            continue
        ids = [j for j, t in enumerate(texts) if y[j, i] and 4 <= len(t.split()) <= 20]
        for j in rng.choice(ids, min(35, len(ids)), replace=False):
            plain = neutral[int(rng.integers(len(neutral)))].rstrip(".!?")
            result.append((plain + ". " + texts[j], g))
    return result


def run(root):
    policy = json.loads((root / "emotion_final.json").read_text(encoding="utf-8"))
    model = SupportEmotion(
        policy, root / "emotion_weights.npz", root / "neutral_weights.npz", CACHE
    )
    support = support_splits()
    report = {}
    for split, seed in (("validation", 604), ("test", 1280)):
        rows = []
        for text, label in cases(split, seed, support[split]):
            whole = model.analyze(text, task_scope=True)
            candidate = clause_candidate(model, text, whole)
            rows.append(
                {
                    "text": text,
                    "expected": label,
                    "whole": [e["label"] for e in whole["suggested"]],
                    "candidate": candidate,
                }
            )
        if split == "validation":
            candidates = []
            for threshold in np.r_[np.arange(0.55, 0.99, 0.01), 0.99, 0.995]:
                selected = [
                    r
                    for r in rows
                    if r["candidate"] and r["candidate"]["score"] >= threshold
                ]
                correct = sum(
                    r["candidate"]["label"] == r["expected"] for r in selected
                )
                if len(selected) >= 6 and correct / len(selected) >= 0.90:
                    candidates.append((correct, -threshold))
            report["enabled"] = bool(candidates)
            report["threshold"] = float(-max(candidates)[1]) if candidates else 1.01
        for r in rows:
            c = r["candidate"]
            r["composed"] = (
                [c["label"]]
                if c and report["enabled"] and c["score"] >= report["threshold"]
                else r["whole"]
            )
        metrics = {}
        for key in ("whole", "composed"):
            metrics[key] = {
                "total": len(rows),
                "correct": sum(set(r[key]) == {r["expected"]} for r in rows),
                "wrong": sum(bool(set(r[key]) - {r["expected"]}) for r in rows),
                "review": sum(not r[key] for r in rows),
            }
        report[split] = {"metrics": metrics, "cases": rows}
        print(split, metrics, flush=True)
    write_json(root / "composition_strict.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    run(a.root)
