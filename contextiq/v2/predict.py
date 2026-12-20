"""Run the candidate models offline; raw scores and decisions stay separate."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from contextiq.v2.evaluate import intent_decisions


@lru_cache(maxsize=4)
def load_run(root):
    import keras

    root = Path(root)
    tasks = json.loads((root / "complete.json").read_text())["tasks"]
    models = {}
    for task in tasks:
        path = root / task
        names = json.loads((path / "labels.json").read_text())
        models[task] = {}
        for arch in ("cnn", "bilstm"):
            folder = path / arch
            model = keras.models.load_model(folder / "model.keras", compile=False)
            settings = json.loads((folder / "evaluation.json").read_text())
            models[task][arch] = (model, names, settings)
    return models


def analyze(text, root):
    import tensorflow as tf

    if not text.strip() or len(text.split()) > 64 or len(text) > 3000:
        raise ValueError("Enter 1–64 words (at most 3,000 characters).")
    result = {}
    for task, architectures in load_run(Path(root).resolve()).items():
        result[task] = {}
        for arch, (model, names, cfg) in architectures.items():
            score = model(tf.constant([text]), training=False).numpy()[0]
            if not np.isfinite(score).all():
                raise ValueError("Invalid model scores.")
            order = np.argsort(-score)
            if task == "intent":
                index = intent_decisions(score[None, :], names.index("oos"), cfg["threshold"])[0]
                suggestion = names[index] if index >= 0 else None
                result[task][arch] = {"suggestion": suggestion,
                                    "raw_top3": [{"label": names[i], "score": float(score[i])} for i in order[:3]]}
            else:
                suggestion = [names[i] for i in order if score[i] >= cfg["thresholds"][i]]
                result[task][arch] = {"suggestions": suggestion,
                                     "raw_scores": {names[i]: float(score[i]) for i in order}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.text, args.root), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
