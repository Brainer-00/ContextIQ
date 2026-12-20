"""Fit a small non-banking scope filter and select a review rule on validation only."""
import argparse
import json
from itertools import product
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from contextiq.data import load_task, split_fingerprints
from contextiq.experiment import experiment_data
from contextiq.policy import POLICY_FILE, features, policy_signature
from contextiq.predict import DEFAULT_ROOT, load_models
from validation.benchmark import verify_splits
from validation.scope_data import CONFIG, NON_BANKING, SOURCE, collect_predictions, load_scope_negatives, review_rows


def fit_scope_filter(positive, negative):
    vectorizer = CountVectorizer(analyzer=features, binary=True, min_df=2, max_features=20000)
    matrix = vectorizer.fit_transform(positive + negative)
    model = LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)
    model.fit(matrix, [1] * len(positive) + [0] * len(negative))
    return {"intercept": float(model.intercept_[0]),
            "weights": {term: float(model.coef_[0, index]) for term, index in vectorizer.vocabulary_.items()}}


def choose_rules(bank_rows, negative_rows):
    baseline = review_rows(bank_rows)
    baseline_negative = review_rows(negative_rows)
    if baseline["suggested_accuracy"] is None:
        raise ValueError("Baseline validation has no suggestions.")
    target_accuracy = max(0.97, baseline["suggested_accuracy"])
    min_coverage = max(0, baseline["coverage"] - 0.03)
    max_negative_acceptance = min(0.05, baseline_negative["coverage"])
    best = None
    for mode, scores, margins in (
        ("consensus", (0.60, 0.65, 0.70, 0.75, 0.80), (0.25, 0.35, 0.45, 0.55)),
        ("cnn_primary", (0.85, 0.90, 0.95, 0.98), (0.50, 0.60, 0.70)),
    ):
        for score, margin, domain in product(scores, margins, (0.50, 0.70, 0.85, 0.95)):
            rules = {"mode": mode, "score": score, "margin": margin, "domain": domain}
            policy = {"rules": rules}
            bank = review_rows(bank_rows, policy)
            if (bank["suggested_accuracy"] is None or bank["suggested_accuracy"] < target_accuracy
                    or bank["coverage"] < min_coverage):
                continue
            negative = review_rows(negative_rows, policy)
            if negative["coverage"] > max_negative_acceptance:
                continue
            rank = (bank["coverage"], bank["suggested_accuracy"], -negative["coverage"], mode == "consensus")
            if best is None or rank > best[0]:
                best = (rank, rules, bank, negative)
    evidence = {"baseline_banking": baseline, "baseline_nonbanking": baseline_negative,
                "criteria": {"suggested_accuracy": target_accuracy, "minimum_coverage": min_coverage,
                             "maximum_nonbanking_acceptance": max_negative_acceptance}}
    if best:
        evidence.update({"selected_banking": best[2], "selected_nonbanking": best[3]})
    return (best[1] if best else None), evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    artifacts = experiment_data(root)
    models = load_models(root)["intent"]
    frames, labels, _ = load_task("intent", int(artifacts["settings"]["seed"]))
    verified = verify_splits(root, "intent", frames, labels, artifacts["tasks"]["intent"], models)
    negatives = load_scope_negatives(frames)
    print("Fitting the scope filter (CNN and BiLSTM weights remain unchanged)…", flush=True)
    gate = fit_scope_filter(frames["train"].text.tolist(), negatives["train"].text.tolist())
    print("Selecting a rule using banking and non-banking validation data only…", flush=True)
    bank_rows = collect_predictions(frames["validation"], models, gate, banking=True)
    negative_rows = collect_predictions(negatives["validation"], models, gate)
    rules, evidence = choose_rules(bank_rows, negative_rows)
    print(json.dumps(evidence, indent=2))
    if rules is None:
        print("No candidate met the predefined criteria. No policy file was changed.")
        return
    path = root / POLICY_FILE
    payload = {"signature": policy_signature(root), "rules": rules, "gate": gate,
               "validation": evidence, "fingerprints_verified": verified,
               "nonbanking_source": {"dataset": SOURCE, "config": CONFIG, "classes": NON_BANKING,
                                    "fingerprints": split_fingerprints(negatives)},
               "banking_fingerprints": split_fingerprints(frames)}
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    pending.replace(path)
    print("Selected policy:", json.dumps(rules))
    print("Saved to", path)


if __name__ == "__main__":
    main()
