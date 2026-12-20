import csv
import json
import math
from collections import Counter
from pathlib import Path

from contextiq.predict import ARCHITECTURES, TASKS
from contextiq.reliability import compare_confusion_matrices, paired_outcomes, source_signature, validate_decision_summary

def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


SCORE_FIELDS = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
COST_FIELDS = ("test_loss", "parameters", "training_seconds", "epochs", "cpu_inference_ms", "model_mb")


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def number(value, low=0, high=math.inf):
    value = float(value)
    require(math.isfinite(value) and low <= value <= high, "Invalid numeric experiment value")
    return value


def experiment_data(root):
    settings = read_json(root / "settings.json")
    metrics = read_csv(root / "metrics.csv")
    pairs = {(task, arch) for task in TASKS for arch in ARCHITECTURES}
    require(len(metrics) == len(pairs) and {(r["task"], r["architecture"]) for r in metrics} == pairs,
            "Expected exactly one result per task and architecture")
    by_model = {(r["task"], r["architecture"]): r for r in metrics}
    for row in metrics:
        require(int(row["seed"]) == settings["seed"], "Run seed mismatch")
        for field in SCORE_FIELDS:
            row[field] = number(row[field], high=1)
        for field in COST_FIELDS:
            row[field] = number(row[field])
        for field in ("parameters", "epochs"):
            require(row[field] >= 1 and row[field].is_integer(), "Invalid count")
            row[field] = int(row[field])

    data = {"metrics": metrics, "settings": settings, "tasks": {}}
    for task, class_count in TASKS.items():
        directory = root / task
        labels = read_json(directory / "labels.json")
        counts = read_csv(directory / "class_counts.csv")
        audit = read_json(directory / "split_audit.json")
        require(isinstance(labels, list) and len(labels) == class_count and
                all(isinstance(label, str) and label for label in labels) and len(set(labels)) == class_count,
                "Invalid labels")
        require([r[""] for r in counts] == labels, "Class counts do not match labels")
        for split in ("train", "validation", "test"):
            for row in counts:
                row[split] = int(row[split])
                require(row[split] >= 0, "Negative class count")
            require(sum(r[split] for r in counts) == audit[split]["kept"] > 0, "Split count mismatch")
        entry = {"counts": counts, "audit": audit, "models": {}}
        errors = {}
        for architecture in ARCHITECTURES:
            path = directory / architecture
            result = by_model[task, architecture]
            matrix = read_csv(path / "confusion_matrix.csv")
            require([r[""] for r in matrix] == labels, "Confusion matrix rows do not match labels")
            require(all(set(r) == set(labels) | {""} for r in matrix), "Invalid confusion matrix columns")
            cells = [[int(row[label]) for label in labels] for row in matrix]
            require(all(v >= 0 for row in cells for v in row), "Negative confusion matrix cell")
            require([sum(row) for row in cells] == [r["test"] for r in counts], "Confusion matrix support mismatch")
            accuracy = sum(row[i] for i, row in enumerate(cells)) / audit["test"]["kept"]
            require(math.isclose(accuracy, result["accuracy"], abs_tol=1e-8), "Confusion matrix accuracy mismatch")
            report = read_json(path / "classification_report.json")
            for i, label in enumerate(labels):
                row = report[label]
                true_positive = cells[i][i]
                predicted = sum(r[i] for r in cells)
                support = counts[i]["test"]
                precision = true_positive / predicted if predicted else 0
                recall = true_positive / support if support else 0
                f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
                require(row["support"] == support and all(
                    math.isclose(number(row[key], high=1), expected, abs_tol=1e-8)
                    for key, expected in (("precision", precision), ("recall", recall), ("f1-score", f1))
                ), "Class report mismatch")
            for field, key in (("macro_precision", "precision"), ("macro_recall", "recall"), ("macro_f1", "f1-score")):
                expected = sum(report[label][key] for label in labels) / class_count
                require(math.isclose(result[field], expected, abs_tol=1e-8), "Macro score mismatch")
            history = read_csv(path / "history.csv")
            require(len(history) == result["epochs"] <= settings["epochs"], "Training history length mismatch")
            for row in history:
                for field in ("accuracy", "val_accuracy", "loss", "val_loss"):
                    row[field] = number(row[field], high=1 if "accuracy" in field else math.inf)
            confusions = sorted(
                ({"actual": labels[i], "predicted": labels[j], "count": v}
                 for i, row in enumerate(cells) for j, v in enumerate(row) if i != j and v),
                key=lambda item: item["count"], reverse=True,
            )
            error_path = path / "misclassified.csv"
            if error_path.is_file():
                rows = read_csv(error_path)
                observed = Counter((r["label"], r["predicted"]) for r in rows)
                expected = Counter({(labels[i], labels[j]): v for i, row in enumerate(cells)
                                    for j, v in enumerate(row) if i != j and v})
                require(observed == expected, "Misclassified rows do not match confusion matrix")
                require(all(r["text"] and number(r["confidence"], high=1) >= 1 / class_count - 1e-7
                            for r in rows), "Invalid misclassification record")
                errors[architecture] = rows
            entry["models"][architecture] = {
                "history": history, "report": {label: report[label] for label in labels},
                "confusions": confusions[:8], "matrix": cells,
            }
        if set(errors) == set(ARCHITECTURES):
            entry["reliability"] = paired_outcomes(errors, audit["test"]["kept"])
        data["tasks"][task] = entry
    data["review_evaluation"] = supplemental_results(root, data)
    return data



def supplemental_results(root, experiment):
    files = ("review_results", "scenario_results")
    result = {name: None for name in files}
    if not any((root / f"{name}.json").is_file() for name in files):
        return result
    try:
        signature = source_signature(root)
    except (OSError, ValueError):
        return result
    for name in files:
        try:
            saved = read_json(root / f"{name}.json")
            require(saved["signature"] == signature, "Supplemental evaluation is outdated")
            payload = saved["results"]
            if name == "review_results":
                for task in TASKS:
                    require(type(payload[task]["fingerprints_verified"]) is bool, "Invalid fingerprint status")
                    for split in ("validation", "test"):
                        summary = payload[task][split]
                        validate_decision_summary(summary)
                        if "baseline" in summary:
                            validate_decision_summary(summary["baseline"])
                            require(summary["total"] == summary["baseline"]["total"], "Baseline review totals differ")
                        require(summary["total"] == experiment["tasks"][task]["audit"][split]["kept"],
                                "Review evaluation split mismatch")
                        require(type(summary["invalid_inputs"]) is int and
                                0 <= summary["invalid_inputs"] <= summary["reviewed"], "Invalid rejected input count")
                    if "nonbanking" in payload[task]:
                        external = payload[task]["nonbanking"]
                        for mode in ("baseline", "active"):
                            validate_decision_summary(external[mode])
                            require(external[mode]["correct"] == 0, "Non-banking examples cannot have a correct banking suggestion")
                        require(external["baseline"]["total"] == external["active"]["total"], "Non-banking totals differ")
                    observed = payload[task]["test"].pop("observed_matrices")
                    require(set(observed) == set(ARCHITECTURES), "Missing reconstructed test matrices")
                    payload[task]["reproduction"] = {
                        arch: compare_confusion_matrices(observed[arch], experiment["tasks"][task]["models"][arch]["matrix"])
                        for arch in ARCHITECTURES
                    }
            else:
                cases_path = Path(__file__).resolve().parent.parent / "validation" / "scenarios.json"
                expected = [(case["message"], task, case[task]) for case in read_json(cases_path)
                            for task in TASKS if task in case]
                require([(r["message"], r["task"], r["expected"]) for r in payload] == expected,
                        "Scenario expectations do not match")
                for row in payload:
                    labels = [r[""] for r in experiment["tasks"][row["task"]]["counts"]]
                    require(row["suggested"] is None or row["suggested"] in labels, "Unknown suggested class")
                    for architecture in ARCHITECTURES:
                        prediction = row["models"][architecture]
                        require(prediction["label"] in labels, "Unknown challenge prediction")
                        number(prediction["score"], high=1)
                    require(type(row["passed"]) is bool and row["passed"] == (row["expected"] == row["suggested"]),
                            "Invalid scenario result")
            result[name] = payload
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            # Optional evidence must not hide the original, valid training results.
            continue
    return result
