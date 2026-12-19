import argparse
import json
from pathlib import Path

import keras
import tensorflow as tf


def predict_message(message, root):
    if not message.strip():
        raise ValueError("Enter a non-empty message.")
    results = {}
    for task in ("intent", "emotion"):
        task_dir = Path(root) / task
        labels = json.loads((task_dir / "labels.json").read_text())
        results[task] = {}
        for architecture in ("cnn", "bilstm"):
            model = keras.models.load_model(task_dir / architecture / "model.keras", compile=False)
            probabilities = model(tf.constant([message]), training=False).numpy()[0]
            top = probabilities.argsort()[-3:][::-1]
            results[task][architecture] = [
                {"label": labels[i], "score": float(probabilities[i])} for i in top
            ]
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("message")
    parser.add_argument("--root", type=Path, default=Path("runs/seed42"))
    args = parser.parse_args()
    print(json.dumps(predict_message(args.message, args.root), indent=2))
