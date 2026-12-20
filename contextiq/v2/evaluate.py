"""Validation-only decision selection and honest, task-specific evaluation."""
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, multilabel_confusion_matrix

GRID = np.linspace(0.05, 0.95, 19)


def intent_decisions(scores, oos_index, threshold):
    leading = scores.argmax(axis=1)
    return np.where((leading == oos_index) | (scores.max(axis=1) < threshold), -1, leading)


def intent_review(y, scores, oos_index, threshold):
    predicted = intent_decisions(scores, oos_index, threshold)
    known = y != oos_index
    accepted = predicted != -1
    correct = accepted & (predicted == y)
    return {
        "supported_total": int(known.sum()),
        "supported_coverage": float(accepted[known].mean()),
        "supported_correct_rate": float(correct[known].mean()),
        "suggested_accuracy": float(correct.sum() / accepted.sum()) if accepted.any() else None,
        "wrong_suggestions": int((accepted & ~correct).sum()),
        "unknown_total": int((~known).sum()),
        "unknown_rejection": float((~accepted[~known]).mean()),
    }


def choose_intent_threshold(y, scores, oos_index):
    # Balanced utility: correct supported suggestions and unknown rejection.
    # A withheld valid message is not counted as correct.
    best = None
    for threshold in np.r_[0.0, GRID, 0.99, 1.0]:
        stats = intent_review(y, scores, oos_index, threshold)
        utility = (stats["supported_correct_rate"] + stats["unknown_rejection"]) / 2
        rank = (utility, stats["suggested_accuracy"] or 0, stats["supported_coverage"])
        if best is None or rank > best[0]:
            best = (rank, float(threshold), stats)
    return best[1], best[2]


def choose_emotion_thresholds(y, scores):
    # Per-label F1 on validation, preserving multiple labels and empty predictions.
    return [float(max(GRID, key=lambda t: (f1_score(y[:, i], scores[:, i] >= t, zero_division=0), t)))
            for i in range(y.shape[1])]


def emotion_metrics(y, pred, names):
    return {"subset_accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),
            "empty_predictions": int((pred.sum(axis=1) == 0).sum()),
            "report": classification_report(y, pred, target_names=names, output_dict=True, zero_division=0),
            "confusion_matrices": multilabel_confusion_matrix(y, pred).tolist()}


def assess(task, y_val, val_scores, y_test, test_scores, names):
    if task == "intent":
        threshold, val_review = choose_intent_threshold(y_val, val_scores, names.index("oos"))
        pred = test_scores.argmax(axis=1)
        return {"threshold": threshold, "validation_review": val_review,
                "accuracy": float(accuracy_score(y_test, pred)),
                "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
                "report": classification_report(y_test, pred, labels=range(len(names)),
                                                target_names=names, output_dict=True, zero_division=0),
                "confusion_matrix": confusion_matrix(y_test, pred, labels=range(len(names))).tolist(),
                "test_review": intent_review(y_test, test_scores, names.index("oos"), threshold)}
    thresholds = choose_emotion_thresholds(y_val, val_scores)
    return {"thresholds": thresholds, "fixed_0_5": emotion_metrics(y_test, test_scores >= .5, names),
            **emotion_metrics(y_test, test_scores >= thresholds, names)}
