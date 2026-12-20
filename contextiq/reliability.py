from collections import Counter
from math import isfinite


def paired_outcomes(errors, total):
    """Match misclassifications from the same test set by text and true label."""
    cnn, bilstm = (Counter((r["text"], r["label"]) for r in errors[name]) for name in ("cnn", "bilstm"))
    overlap = sum((cnn & bilstm).values())
    same_class = sum((Counter((r["text"], r["label"], r["predicted"]) for r in errors["cnn"]) &
                      Counter((r["text"], r["label"], r["predicted"]) for r in errors["bilstm"])).values())
    counts = {
        "both_correct": total - len(errors["cnn"]) - len(errors["bilstm"]) + overlap,
        "cnn_only": len(errors["bilstm"]) - overlap,
        "bilstm_only": len(errors["cnn"]) - overlap,
        "both_wrong": overlap,
    }
    if any(value < 0 for value in counts.values()):
        raise ValueError("Misclassification records cannot belong to the same test split.")
    return {
        "outcomes": counts,
        "same_wrong_class": same_class,
        "high_score_errors": {
            name: {"total": len(rows), "at_least_70": sum(float(r["confidence"]) >= 0.70 for r in rows),
                   "at_least_90": sum(float(r["confidence"]) >= 0.90 for r in rows)}
            for name, rows in errors.items()
        },
    }


def decision_summary(decisions, expected):
    """Evaluate the review layer separately from closed-set classifier accuracy."""
    if len(decisions) != len(expected) or not expected:
        raise ValueError("Decisions and target labels must have matching nonempty lengths.")
    accepted = sum(label is not None for label in decisions)
    correct = sum(label is not None and label == truth for label, truth in zip(decisions, expected))
    return {
        "total": len(expected), "suggested": accepted, "correct": correct,
        "wrong": accepted - correct, "reviewed": len(expected) - accepted,
        "coverage": accepted / len(expected),
        "suggested_accuracy": correct / accepted if accepted else None,
    }


def validate_decision_summary(summary):
    total, suggested, correct, wrong, reviewed = (summary[key] for key in ("total", "suggested", "correct", "wrong", "reviewed"))
    if not all(type(n) is int and n >= 0 for n in (total, suggested, correct, wrong, reviewed)):
        raise ValueError("Invalid review counts.")
    if not total or suggested + reviewed != total or correct + wrong != suggested:
        raise ValueError("Review counts do not add up.")
    coverage = summary["coverage"]
    accuracy = summary["suggested_accuracy"]
    if not isfinite(coverage) or abs(coverage - suggested / total) > 1e-8:
        raise ValueError("Invalid review coverage.")
    if suggested:
        if accuracy is None or not isfinite(accuracy) or abs(accuracy - correct / suggested) > 1e-8:
            raise ValueError("Invalid suggested accuracy.")
    elif accuracy is not None:
        raise ValueError("Accuracy must be undefined when no classes are suggested.")


def compare_confusion_matrices(observed, saved):
    """Compare aggregate test counts without assuming identical example-level predictions."""
    import numpy as np

    actual, archived = np.asarray(observed), np.asarray(saved)
    if (actual.ndim != 2 or actual.shape != archived.shape or actual.shape[0] != actual.shape[1]
            or not np.issubdtype(actual.dtype, np.integer) or (actual < 0).any()
            or not np.array_equal(actual.sum(axis=1), archived.sum(axis=1)) or not actual.sum()):
        raise ValueError("Reconstructed test matrix has invalid dimensions or class support.")

    def scores(matrix):
        diagonal = matrix.diagonal()
        denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
        f1 = np.divide(2 * diagonal, denominator, out=np.zeros(len(diagonal)), where=denominator != 0)
        return {"accuracy": float(diagonal.sum() / matrix.sum()), "macro_f1": float(f1.mean())}

    return {
        "matches_saved": bool(np.array_equal(actual, archived)),
        "minimum_count_shift": int(np.abs(actual - archived).sum() // 2),
        "recomputed": scores(actual),
        "saved": scores(archived),
    }


def source_signature(root):
    """Bind supplemental results to the model artifacts and exact review implementation."""
    import hashlib
    from pathlib import Path

    from contextiq.predict import ARCHITECTURES, TASKS

    root = Path(root)
    files = [root / "settings.json", root / "metrics.csv"]
    for task in TASKS:
        files.extend(root / task / name for name in ("labels.json", "class_counts.csv", "split_audit.json"))
        files.extend(root / task / arch / "confusion_matrix.csv" for arch in ARCHITECTURES)
        files.extend(root / task / arch / "model.keras" for arch in ARCHITECTURES)
        fingerprint = root / task / "split_fingerprints.json"
        if fingerprint.is_file():
            files.append(fingerprint)
    policy = root / "intent_policy.json"
    if policy.is_file():
        files.append(policy)
    hashes = {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    project = Path(__file__).resolve().parent.parent
    for name in ("contextiq/predict.py", "contextiq/data.py", "validation/benchmark.py", "contextiq/reliability.py", "contextiq/policy.py", "validation/scenarios.json", "validation/scope_data.py", "validation/calibrate.py"):
        hashes[name] = hashlib.sha256((project / name).read_bytes()).hexdigest()
    return hashes
