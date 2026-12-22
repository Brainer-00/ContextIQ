"""Measure the deployed non-banking emotion policy without changing thresholds."""

import argparse
import json
from pathlib import Path

import numpy as np

from contextiq.v5.train import write_json
from contextiq.v6.assets import CACHE as V6_CACHE
from contextiq.v6.emotion import family_select
from contextiq.v6.onnx_model import OnnxClassifier
from contextiq.v7.dialogue import CACHE, daily_splits
from contextiq.v7.emotion import combine
from validation.v6_family_benchmark import measure
from validation.v7_emotion import all_data, add_variants


def run(root):
    policy = json.loads((root / "emotion_final.json").read_text(encoding="utf-8"))
    strict = json.loads((root / "emotion.json").read_text(encoding="utf-8"))
    with np.load(root / "emotion_weights.npz", allow_pickle=False) as f:
        weights, bias = f["weights"], f["bias"]
    daily = daily_splits()
    fine = OnnxClassifier("emotion", V6_CACHE, threads=4)
    basic = OnnxClassifier("basic", V6_CACHE, threads=4)
    result = {}
    for split in ("validation", "test"):
        data = all_data(daily, CACHE, fine, basic, split)
        add_variants(data, weights, bias)
        result[split] = {}
        for name, d in data.items():
            result[split][name] = {}
            for mode, profile in (("balanced", policy), ("strict", strict)):
                p = combine(d["variants"], profile["methods"])
                selected = family_select(p, profile["thresholds"]) & d["valid"][:, None]
                result[split][name][mode] = measure(d["y"], selected, p)
        print(
            split,
            {
                name: {
                    mode: {k: v[k] for k in ("coverage", "precision", "recall")}
                    for mode, v in modes.items()
                }
                for name, modes in result[split].items()
            },
            flush=True,
        )
    write_json(root / "emotion_general.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)
