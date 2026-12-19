import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support, log_loss,
)


def evaluate_model(y_true, probabilities, labels, directory):
    directory = Path(directory)
    predictions = probabilities.argmax(axis=1)
    classes = list(range(len(labels)))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, predictions, labels=classes, average="macro", zero_division=0,
    )
    report = classification_report(
        y_true, predictions, labels=classes, target_names=labels,
        output_dict=True, zero_division=0,
    )
    (directory / "classification_report.json").write_text(json.dumps(report, indent=2))
    matrix = confusion_matrix(y_true, predictions, labels=classes)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(directory / "confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(12, 10) if len(labels) > 10 else (7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set(xlabel="Predicted class", ylabel="Actual class")
    if len(labels) <= 10:
        ax.set_xticks(classes, labels, rotation=40, ha="right")
        ax.set_yticks(classes, labels)
        for i, j in np.ndindex(matrix.shape):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    else:
        ax.set_xlabel("Predicted class index (see CSV for labels)")
        ax.set_ylabel("Actual class index (see CSV for labels)")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(directory / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    return {
        "accuracy": accuracy_score(y_true, predictions),
        "macro_precision": precision, "macro_recall": recall,
        "macro_f1": f1, "test_loss": log_loss(y_true, probabilities, labels=classes),
    }


def plot_comparison(directory):
    directory = Path(directory)
    metrics = pd.read_csv(directory / "metrics.csv")
    for task, rows in metrics.groupby("task"):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for architecture in rows["architecture"]:
            history = pd.read_csv(directory / task / architecture / "history.csv")
            for ax, metric in zip(axes, ("accuracy", "loss")):
                ax.plot(history.index + 1, history[metric], linestyle="--", label=f"{architecture} train")
                ax.plot(history.index + 1, history[f"val_{metric}"], label=f"{architecture} validation")
                ax.set(xlabel="Epoch", ylabel=metric.title())
                ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(directory / f"{task}_learning_curves.png", dpi=160)
        plt.close(fig)
        scores = rows.set_index("architecture")[["accuracy", "macro_precision", "macro_recall", "macro_f1"]]
        ax = scores.T.plot.bar(rot=0, ylim=(0, 1), figsize=(9, 4), ylabel="Test score")
        ax.figure.tight_layout()
        ax.figure.savefig(directory / f"{task}_comparison.png", dpi=160)
        plt.close(ax.figure)
