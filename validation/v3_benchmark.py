"""Evaluate locked V3 models; test and authored challenges never select a recipe."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from threadpoolctl import threadpool_limits

from contextiq.v2.data import CACHE
from contextiq.v3.features import NEGATIVES, training_rows, typo, feature_key
from contextiq.v3.policy import measure, decisions
from contextiq.v3.predict import load_run
from contextiq.v3.train import dataset, encode, digest, write_json

CASES = Path(__file__).with_name("v3_challenges.json")


def run(root, cache):
    config, vectorizer, models = load_run(root.resolve())
    rows, names, audit = dataset(cache)
    if names != config["labels"] or digest(cache/"clinc.json") != config["dataset_sha256"] or audit != config["split_audit"]:
        raise ValueError("Dataset differs from the training run.")
    if digest(NEGATIVES) != config["hard_negatives_sha256"]:
        raise ValueError("Training augmentation file differs from the training run.")
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    seen = {feature_key(t) for split in rows.values() for t, _ in split} | {feature_key(t) for t in NEGATIVES.read_text(encoding="utf-8").splitlines()}
    for text, _ in training_rows(rows, config["seed"], config["selected_recipe"] == "augmented")[0]:
        seen.add(feature_key(text))
    for label, message in cases:
        key = feature_key(message)
        if label not in names or not key or key in seen:
            raise ValueError(f"Invalid or overlapping challenge: {message}")
        seen.add(key)
    result = {"version": 3, "run_sha256": digest(root/"run.json"), "challenge_sha256": digest(CASES), "models": {}}
    test = rows["test"]
    y = encode(test, names)
    x = vectorizer.transform([t for t, _ in test])
    challenge = vectorizer.transform([message for _, message in cases])
    oos = names.index("oos")
    rng = np.random.default_rng(2026)
    perturbed = []
    for i, (message, _) in enumerate(test):
        changed = typo(message, rng)
        key = feature_key(changed)
        if key and key not in seen:
            perturbed.append((i, changed))
            seen.add(key)
    indices = np.array([i for i, _ in perturbed])
    typo_x = vectorizer.transform([message for _, message in perturbed])
    for name, model in models.items():
        policy = config["models"][name]["policy"]
        with threadpool_limits(limits=2):
            scores = model.predict_proba(x)
            challenge_scores = model.predict_proba(challenge)
            typo_scores = model.predict_proba(typo_x)
        pred = decisions(challenge_scores, oos, policy)
        details = []
        for (expected, text), selected, probabilities in zip(cases, pred, challenge_scores):
            suggestion = names[selected] if selected >= 0 else None
            passed = (suggestion is None) if expected == "oos" else (suggestion == expected)
            details.append({"text": text, "expected": expected, "suggestion": suggestion,
                            "raw_label": names[probabilities.argmax()], "matched": bool(passed)})
        summary = measure(y, scores, oos, policy)
        challenge_summary = {"known_correct": sum(r["matched"] for r in details if r["expected"] != "oos"),
                             "known_total": sum(r["expected"] != "oos" for r in details),
                             "unknown_rejected": sum(r["matched"] for r in details if r["expected"] == "oos"),
                             "unknown_total": sum(r["expected"] == "oos" for r in details)}
        typo_result = {"count": len(indices), "clean": measure(y[indices], scores[indices], oos, policy),
                       "perturbed": measure(y[indices], typo_scores, oos, policy)}
        result["models"][name] = {"test": summary, "typo_test": typo_result, "challenge": challenge_summary, "rows": details,
                                 "confusion_matrix": confusion_matrix(y, scores.argmax(axis=1), labels=range(len(names))).tolist(),
                                 "report": classification_report(y, scores.argmax(axis=1), labels=range(len(names)),
                                                                 target_names=names, output_dict=True, zero_division=0)}
        print(json.dumps({"model": name, "test": summary, "challenge": challenge_summary, "typo_test": typo_result}, indent=2))
    write_json(root/"benchmark.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    run(args.root, args.cache)


if __name__ == "__main__":
    main()
