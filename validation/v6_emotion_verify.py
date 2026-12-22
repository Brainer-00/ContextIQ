"""Test a semantic emotion evidence calibrator on disjoint development and test samples."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from contextiq.v5.predict import input_problem
from contextiq.v5.train import write_json
from contextiq.v6.assets import CACHE
from contextiq.v6.emotion import FAMILIES, group_truth, family_select
from contextiq.v6.onnx_model import OnnxClassifier, softmax, MAX_TOKENS
from validation.v6_emotion_benchmark import load_rows
from validation.v6_emotion_cross_domain import dair_rows, scores
from validation.v6_family_benchmark import measure

HYPOTHESES = (
    "The writer expresses anger, irritation or frustration.",
    "The writer expresses disgust or revulsion.",
    "The writer expresses fear, anxiety or worry.",
    "The writer expresses joy, affection, appreciation or relief.",
    "The writer is asking a factual question or making a factual statement without expressing an emotion.",
    "The writer expresses sadness, grief or disappointment.",
    "The writer expresses surprise, astonishment or curiosity.",
)


def semantic(model, texts):
    result = np.empty((len(texts), len(FAMILIES), 3), dtype=np.float32)
    for i, text in enumerate(texts):
        try:
            result[i] = softmax(model.logits([(text, h) for h in HYPOTHESES]))
        except ValueError:
            result[i] = 0
        if (i + 1) % 500 == 0:
            print("Semantic", i + 1, len(texts), flush=True)
    return result


def features(fine, basic, nli):
    return np.column_stack((fine, basic, nli.reshape(len(fine), -1)))


def sample(cache, model, verifier, split, seed, limit):
    output = {}
    for name, go_split, dair_split in (
        ("go", "dev" if split == "dev" else "test", None),
        ("dair", None, "validation" if split == "dev" else "test"),
    ):
        texts, y = (
            load_rows(cache, go_split) if name == "go" else dair_rows(cache, dair_split)
        )
        if name == "go":
            y = group_truth(y)
        tag = go_split if name == "go" else "dair_" + dair_split
        ids = np.random.default_rng(seed).choice(
            len(texts), min(limit, len(texts)), replace=False
        )
        fine = np.load(cache / f"emotion_{tag}_singleton.npy")[ids]
        basic = np.load(cache / f"basic_{tag}_singleton.npy")[ids]
        texts = [texts[i] for i in ids]
        y = y[ids]
        valid = np.array([input_problem(t, model, MAX_TOKENS) is None for t in texts])
        path = cache / f"emotion_nli_{name}_{split}_{seed}_{len(ids)}.npy"
        if not path.exists():
            np.save(path, semantic(verifier, texts))
        nli = np.load(path)
        output[name] = {
            "y": y,
            "valid": valid,
            "fine": fine,
            "basic": basic,
            "x": features(fine, basic, nli),
        }
    return output


def evaluate(root, cache):
    old = json.loads((root / "families_cross_domain.json").read_text())
    emo = OnnxClassifier("emotion", cache, threads=2)
    nli = OnnxClassifier("nli", cache, threads=4)
    dev = sample(cache, emo, nli, "dev", 6502, 1800)
    groups = {}
    for name, d in dev.items():
        ids = np.random.default_rng(42).permutation(len(d["y"]))
        # Separate fitting and calibration rows.
        train, cal = np.split(ids, [len(ids) // 2])
        groups[name] = (train, cal)
    x = np.concatenate([d["x"][groups[k][0]] for k, d in dev.items()])
    y = np.concatenate([d["y"][groups[k][0]] for k, d in dev.items()])
    models = []
    for i, g in enumerate(FAMILIES):
        lr = LogisticRegression(C=1.0, max_iter=500, random_state=42)
        lr.fit(x, y[:, i])
        models.append(lr)

    policy = {
        "methods": [],
        "thresholds": [],
        "weights": [m.coef_[0].tolist() for m in models],
        "bias": [float(m.intercept_[0]) for m in models],
        "hypotheses": list(HYPOTHESES),
    }
    for i, g in enumerate(FAMILIES):
        cal_rows = []
        for name, d in dev.items():
            ids = groups[name][1]
            prior = scores(d, old["methods"])[ids, i]
            new = models[i].predict_proba(d["x"][ids])[:, 1]
            cal_rows.append((d["y"][ids, i], prior, new, d["valid"][ids]))

        def stats(method, threshold):
            result = []
            for labels, prior, new, valid in cal_rows:
                selected = (
                    prior >= threshold if method == "prior" else new >= threshold
                ) & valid
                result.append(
                    (
                        int(labels.sum()),
                        int((labels & selected).sum()),
                        int(selected.sum()),
                    )
                )
            known = [v for v in result if v[0] >= 10]
            count = sum(v[2] for v in known)
            correct = sum(v[1] for v in known)
            precision = correct / count if count else 0.0
            return correct, count, precision, known

        prior = stats("prior", old["thresholds"][i])
        options = []
        for threshold in np.r_[np.arange(0.30, 0.98, 0.025), 0.98, 0.99, 0.995]:
            correct, count, precision, known = stats("semantic", threshold)
            if (
                count >= 10
                and precision >= 0.90
                and all(n >= 3 and c / n >= 0.82 for _, c, n in known)
            ):
                options.append((correct, precision, -threshold))
        best = max(options) if options else None
        # A new label policy must improve coverage on the calibration sample,
        # with a measured precision floor. Otherwise preserve the prior.
        if best and best[0] > prior[0]:
            policy["methods"].append("semantic")
            policy["thresholds"].append(float(-best[2]))
        else:
            policy["methods"].append("prior")
            policy["thresholds"].append(old["thresholds"][i])
        print(
            g,
            "prior",
            prior,
            "new",
            best,
            "selected",
            policy["methods"][-1],
            flush=True,
        )
    test = sample(cache, emo, nli, "test", 6511, 1000)
    for split, datasets in (("calibration", dev), ("test", test)):
        report = {}
        for k, d in datasets.items():
            rows = groups[k][1] if split == "calibration" else np.arange(len(d["y"]))
            prior = scores(d, old["methods"])
            p = np.stack(
                [
                    models[i].predict_proba(d["x"])[:, 1]
                    if policy["methods"][i] == "semantic"
                    else prior[:, i]
                    for i in range(len(FAMILIES))
                ],
                axis=1,
            )
            report[k] = {
                "new": measure(
                    d["y"][rows],
                    family_select(p[rows], policy["thresholds"])
                    & d["valid"][rows, None],
                    p[rows],
                ),
                "prior": measure(
                    d["y"][rows],
                    family_select(prior[rows], old["thresholds"])
                    & d["valid"][rows, None],
                    prior[rows],
                ),
            }
        policy[split] = report
        print(
            split,
            {
                k: {
                    m: {n: v[n] for n in ("coverage", "precision", "macro_recall")}
                    for m, v in r.items()
                }
                for k, r in report.items()
            },
            flush=True,
        )
    policy["seed_dev"] = 6502
    policy["seed_test"] = 6511
    policy["dev_per_corpus"] = 1800
    policy["test_per_corpus"] = 1000
    write_json(root / "emotion_semantic.json", policy)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=CACHE)
    a = p.parse_args()
    evaluate(a.root, a.cache)
