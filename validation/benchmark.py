"""Measure review coverage on the held-out splits and a small hand-written challenge suite."""
import argparse
import json
from pathlib import Path

import numpy as np

from contextiq.data import load_task, split_fingerprints
from contextiq.experiment import experiment_data
from contextiq.predict import (
    ARCHITECTURES, DEFAULT_ROOT, TASKS, analyze_message, load_models,
    predict_task, review_task, top_candidates, validate_message,
)
from contextiq.policy import load_policy
from validation.scope_data import collect_predictions, load_scope_negatives, review_rows
from contextiq.reliability import compare_confusion_matrices, decision_summary, source_signature

SCENARIOS = Path(__file__).resolve().parent / "scenarios.json"
BATCH_SIZE = 128


def evaluate_split(task, frame, models, expected_matrix=None, policy=None):
    labels = models["cnn"][1]
    matrices = {arch: np.zeros((len(labels), len(labels)), dtype=int) for arch in ARCHITECTURES}
    decisions, expected, baseline = [], [], []
    invalid = 0
    for start in range(0, len(frame), BATCH_SIZE):
        batch = frame.iloc[start:start + BATCH_SIZE]
        messages = batch.text.tolist()
        truth = batch.label.to_numpy()
        scores, known = predict_task(models, messages)
        for arch in ARCHITECTURES:
            np.add.at(matrices[arch], (truth, scores[arch].argmax(axis=1)), 1)
        # Production inference normalizes whitespace and rejects unsupported lengths.
        normalized = []
        for message in messages:
            try:
                normalized.append(validate_message(message))
            except ValueError:
                normalized.append(None)
        changed = [i for i, text in enumerate(normalized) if text is not None and text != messages[i]]
        if changed:
            updated, updated_known = predict_task(models, [normalized[i] for i in changed])
            known[changed] = updated_known
            for arch in ARCHITECTURES:
                scores[arch][changed] = updated[arch]
        for i, message in enumerate(normalized):
            expected.append(labels[truth[i]])
            if message is None:
                invalid += 1
                decisions.append(None)
                baseline.append(None)
                continue
            candidates = top_candidates({arch: scores[arch][i] for arch in ARCHITECTURES}, labels)
            decisions.append(review_task(task, message, candidates, float(known[i]), policy)["label"])
            if policy:
                baseline.append(review_task(task, message, candidates, float(known[i]))["label"])
    summary = {**decision_summary(decisions, expected), "invalid_inputs": invalid}
    if policy:
        summary["baseline"] = decision_summary(baseline, expected)
    if expected_matrix is not None:
        summary["observed_matrices"] = {}
        for arch in ARCHITECTURES:
            comparison = compare_confusion_matrices(matrices[arch], expected_matrix[arch])
            if not comparison["matches_saved"]:
                print(f"NOTICE: {task}/{arch} differs from the archived matrix.", flush=True)
            print(f"{task}/{arch}: " + json.dumps(comparison), flush=True)
            summary["observed_matrices"][arch] = matrices[arch].tolist()
    return summary


def verify_splits(root, task, frames, labels, artifacts, models):
    if labels != models["cnn"][1]:
        raise ValueError(f"{task}: dataset labels differ from the saved label map.")
    for split, frame in frames.items():
        actual = frame.label.value_counts().reindex(range(len(labels)), fill_value=0).tolist()
        if actual != [r[split] for r in artifacts["counts"]]:
            raise ValueError(f"{task}/{split}: dataset class counts differ from the saved run.")
    fingerprint_file = root / task / "split_fingerprints.json"
    if fingerprint_file.is_file():
        if json.loads(fingerprint_file.read_text(encoding="utf-8")) != split_fingerprints(frames):
            raise ValueError(f"{task}: dataset fingerprints differ from the saved run.")
        return True
    return False


def run_scenarios(root):
    cases = json.loads(SCENARIOS.read_text(encoding="utf-8"))
    models = load_models(root)
    results = []
    for case in cases:
        prediction = analyze_message(case["message"], root)
        for task in TASKS:
            if task not in case:
                continue
            expected = case[task]
            if expected is not None and expected not in models[task]["cnn"][1]:
                raise ValueError(f"Unknown scenario label: {expected}")
            result = prediction[task]
            results.append({
                "message": case["message"], "task": task, "expected": expected,
                "suggested": result["label"], "passed": expected == result["label"],
                "models": {arch: result["models"][arch][0] for arch in ARCHITECTURES},
            })
    return results


def write_result(path, result, signature):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps({"signature": signature, "results": result}, indent=2), encoding="utf-8")
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--scenarios-only", action="store_true", help="Skip dataset downloads and full split evaluation.")
    parser.add_argument("--scope", action="store_true", help="Also evaluate held-out CLINC non-banking requests.")
    args = parser.parse_args()
    root = args.root.resolve()
    signature = source_signature(root)
    artifacts = experiment_data(root)
    models = load_models(root)
    policy = load_policy(root)
    scenarios = run_scenarios(root)
    write_result(root / "scenario_results.json", scenarios, signature)
    print(f"Challenge suite: {sum(row['passed'] for row in scenarios)}/{len(scenarios)} expectations met.")
    for row in scenarios:
        if not row["passed"]:
            print(f"  Missed ({row['task']}): {row['message']} | expected={row['expected'] or 'review'} | suggested={row['suggested'] or 'review'}")
    if args.scenarios_only:
        return
    results = {}
    for task in TASKS:
        frames, labels, _ = load_task(task, int(artifacts["settings"]["seed"]))
        saved = artifacts["tasks"][task]
        verified = verify_splits(root, task, frames, labels, saved, models[task])
        matrices = {arch: saved["models"][arch]["matrix"] for arch in ARCHITECTURES}
        results[task] = {"fingerprints_verified": verified}
        active = policy if task == "intent" else None
        if active and active["banking_fingerprints"] != split_fingerprints(frames):
            raise ValueError("Banking data changed since policy selection. Re-run validation.calibrate.")
        for split in ("validation", "test"):
            print(f"Evaluating {task}/{split} ({len(frames[split])} messages)…", flush=True)
            results[task][split] = evaluate_split(task, frames[split], models[task], matrices if split == "test" else None, active)
            print(json.dumps({key: value for key, value in results[task][split].items()
                              if key != "observed_matrices"}, indent=2))
        if task == "intent" and (active or args.scope):
            negatives = load_scope_negatives(frames)
            if active and active["nonbanking_source"]["fingerprints"] != split_fingerprints(negatives):
                raise ValueError("Non-banking data changed since policy selection. Re-run validation.calibrate.")
            print(f"Evaluating {len(negatives['test'])} held-out non-banking messages…", flush=True)
            negative_rows = collect_predictions(negatives["test"], models[task], active["gate"] if active else None)
            results[task]["nonbanking"] = {"baseline": review_rows(negative_rows),
                                           "active": review_rows(negative_rows, active)}
            print(json.dumps(results[task]["nonbanking"], indent=2))
    write_result(root / "review_results.json", results, signature)


if __name__ == "__main__":
    main()
