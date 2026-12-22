"""Validate a conservative task-emotion corroboration rule on held-out data."""

import argparse
import json
from pathlib import Path
import numpy as np
from training.train import write_json
from contextiq.assets import CACHE as V6_CACHE
from contextiq.emotion_base import FAMILIES, family_select
from contextiq.onnx_model import OnnxClassifier
from training.dialogue import CACHE
from contextiq.emotion import lexical_scores, evidence, combine
from contextiq.neutral import NEUTRAL, neutral_scores
from training.support import support_splits
from validation.v7_task_emotion import pairs, real_rows, points
from validation.v7_support_emotion import data_for
from validation.v6_family_benchmark import measure


def run(root):
    general = json.loads((root / "emotion_final.json").read_text())
    task = json.loads((root / "task_emotion.json").read_text())

    def weights(name):
        with np.load(root / name, allow_pickle=False) as f:
            return f["weights"], f["bias"]

    w, b = weights("emotion_weights.npz")
    tw, tb = weights("task_emotion_weights.npz")
    nw, nb = weights("neutral_weights.npz")
    fine = OnnxClassifier("emotion", V6_CACHE, threads=4)
    basic = OnnxClassifier("basic", V6_CACHE, threads=4)
    support = support_splits()
    other = np.arange(len(FAMILIES)) != NEUTRAL

    def scores(d):
        lex = lexical_scores(d["texts"], w, b)
        tasklex = lexical_scores(d["texts"], tw, tb)
        p = combine(evidence(d["fine"], d["basic"], tasklex), task["methods"])
        g = combine(evidence(d["fine"], d["basic"], lex), general["methods"])
        neutral = neutral_scores(
            d["texts"], d["fine"], d["basic"], lex, nw, nb, general["neutral"]
        )
        selected = family_select(p, task["thresholds"])
        conflict = (neutral >= general["neutral"]["task_threshold"]) & selected[
            :, other
        ].any(axis=1)
        selected[conflict] = False
        selected[:, NEUTRAL] |= (
            neutral >= general["neutral"]["task_threshold"]
        ) & ~conflict
        selected &= d["valid"][:, None]
        return p, g, neutral, selected

    results = {}
    for split, seed in [("validation", 641), ("test", 942)]:
        neutral = [t for t, l in support[split] if l == 1 and 4 <= len(t.split()) <= 18]
        rows = pairs(real_rows(split), neutral, 100, seed)
        texts = [t for t, _ in rows]
        y = np.stack([y for _, y in rows])
        d = points(texts, y, fine, basic, lexical_scores(texts, tw, tb), CACHE, split)
        s = data_for(support[split], fine, basic, CACHE, split)
        p, g, n, chosen = scores(d)
        sp, sg, sn, sc = scores(s)

        def evaluate(threshold, neutral_min):
            c = chosen.copy()
            c[:, other] &= g[:, other] >= threshold
            cc = sc.copy()
            cc[:, other] &= sg[:, other] >= threshold
            c[:, NEUTRAL] &= n >= neutral_min
            cc[:, NEUTRAL] &= sn >= neutral_min
            z = s["neutral"]
            explicit = cc[:, other].any(axis=1)
            false = int((explicit & z).sum())
            true = int((explicit & ~z).sum())
            return {
                "composed": measure(y, c, p),
                "support": {
                    "neutral": int(z.sum()),
                    "emotional": int((~z).sum()),
                    "false_emotion": false,
                    "true_emotion": true,
                    "wrong_neutral": int((cc[:, NEUTRAL] & ~z).sum()),
                    "correct_neutral": int((cc[:, NEUTRAL] & z).sum()),
                },
            }

        baseline = evaluate(0.0, 0.0)
        if split == "validation":
            options = []
            for t in np.r_[0.0, np.arange(0.05, 0.65, 0.05)]:
                for nmax in (0.75, 0.8, 0.85, 0.9, 0.92, 0.95, 0.97, 0.99):
                    r = evaluate(t, nmax)
                    nc = r["support"]["correct_neutral"]
                    nwrong = r["support"]["wrong_neutral"]
                    if (
                        nc >= 100
                        and nc / (nc + nwrong) >= 0.90
                        and r["composed"]["precision"]
                        >= baseline["composed"]["precision"]
                        and r["composed"]["correct_labels"]
                        >= baseline["composed"]["correct_labels"] * 0.75
                    ):
                        options.append(
                            (
                                r["composed"]["correct_labels"],
                                r["support"]["true_emotion"],
                                -r["support"]["false_emotion"],
                                float(t),
                                nmax,
                            )
                        )
            best = max(options, default=(0, 0, 0, 0.0, 0.0))
            policy = {"general_min": best[-2], "neutral_min": best[-1]}
            print("policy", policy, flush=True)
        result = evaluate(policy["general_min"], policy["neutral_min"])
        results[split] = {"baseline": baseline, "guarded": result}
        for name, r in results[split].items():
            print(
                split,
                name,
                {
                    k: r["composed"][k]
                    for k in ("precision", "coverage", "correct_labels", "wrong_labels")
                },
                r["support"],
                flush=True,
            )
    write_json(root / "emotion_guard.json", {"policy": policy, "results": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/v7_seed42"))
    run(p.parse_args().root)
