"""Compare the frozen emotion policy with the semantic experiment on new messages."""

import argparse
import json
from pathlib import Path

import numpy as np

from contextiq.v5.predict import input_problem
from contextiq.v5.train import write_json
from contextiq.v6.assets import CACHE
from contextiq.v6.emotion import (
    FAMILIES,
    EmotionFamilies,
    family_select,
    predict_scores,
)
from contextiq.v6.onnx_model import MAX_TOKENS, OnnxClassifier, softmax
from validation.v6_emotion_cross_domain import scores
from validation.v6_emotion_verify import HYPOTHESES, features


def evaluate(root, cache):
    old = json.loads((root / "families_cross_domain.json").read_text(encoding="utf-8"))
    candidate = json.loads((root / "emotion_semantic.json").read_text(encoding="utf-8"))
    model = EmotionFamilies(old, cache)
    verifier = OnnxClassifier("nli", cache)
    cases = json.loads(
        Path(__file__).with_name("v6_emotion_holdout.json").read_text(encoding="utf-8")
    )
    rows = []
    for text, expected in cases:
        row = {"text": text, "expected": expected, "prior": [], "semantic": []}
        if not (
            input_problem(text, model.fine, MAX_TOKENS)
            or input_problem(text, model.basic, MAX_TOKENS)
        ):
            fine = predict_scores(model.fine, [text])
            basic = softmax(model.basic.logits([text]))
            prior = scores({"fine": fine, "basic": basic}, old["methods"])
            nli = softmax(verifier.logits([(text, h) for h in HYPOTHESES]))
            x = features(fine, basic, nli[None, :, :])
            logits = x @ np.asarray(candidate["weights"]).T + np.asarray(
                candidate["bias"]
            )
            semantic = 1 / (1 + np.exp(-np.clip(logits, -60, 60)))
            p = np.where(np.array(candidate["methods"]) == "semantic", semantic, prior)
            for label, values, thresholds in (
                ("prior", prior, old["thresholds"]),
                ("semantic", p, candidate["thresholds"]),
            ):
                row[label] = [
                    g
                    for g, ok in zip(FAMILIES, family_select(values, thresholds)[0])
                    if ok
                ]
        rows.append(row)
    summary = {}
    for key in ("prior", "semantic"):
        known = [r for r in rows if r["expected"] is not None]
        unknown = [r for r in rows if r["expected"] is None]
        summary[key] = {
            "correct": sum(
                bool(r[key]) and set(r[key]) <= set(r["expected"]) for r in known
            ),
            "wrong": sum(bool(set(r[key]) - set(r["expected"])) for r in known),
            "reviewed": sum(not r[key] for r in known),
            "unknown_reviewed": sum(not r[key] for r in unknown),
            "total": len(known),
            "unknown_total": len(unknown),
        }
    print(json.dumps(summary, indent=2))
    write_json(root / "emotion_holdout.json", {"summary": summary, "cases": rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=CACHE)
    a = p.parse_args()
    evaluate(a.root, a.cache)
