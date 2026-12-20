import argparse
import json
import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from contextiq.data import load_task, split_fingerprints
from contextiq.embeddings import GLOVE_DIM, glove_matrix
from contextiq.evaluate import evaluate_model, plot_comparison
from contextiq.models import build_model, export_model, fit_vectorizer


def train_task(task, root, seed, epochs, batch_size, glove=None):
    frames, labels, audit = load_task(task, seed)
    task_dir = root / task
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "labels.json").write_text(json.dumps(labels, indent=2))
    (task_dir / "split_audit.json").write_text(json.dumps(audit, indent=2))
    (task_dir / "split_fingerprints.json").write_text(json.dumps(split_fingerprints(frames), indent=2))
    counts = pd.DataFrame({name: frame.label.value_counts() for name, frame in frames.items()})
    counts.reindex(range(len(labels))).fillna(0).astype(int).set_axis(labels).to_csv(task_dir / "class_counts.csv")
    vectorizer = fit_vectorizer(tf.constant(frames["train"].text.tolist()))
    embedding_matrix = None
    if glove:
        embedding_matrix, found = glove_matrix(vectorizer.get_vocabulary(), glove, seed)
        eligible = vectorizer.vocabulary_size() - 2
        print(f"{task}: pretrained vectors found for {found}/{eligible} training vocabulary words", flush=True)
        (task_dir / "embedding_coverage.json").write_text(json.dumps({"matched": found, "eligible": eligible}, indent=2))
    arrays = {
        name: (vectorizer(tf.constant(frame.text.tolist())).numpy(), frame.label.to_numpy())
        for name, frame in frames.items()
    }
    rows = []
    for architecture in ("cnn", "bilstm"):
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        directory = task_dir / architecture
        directory.mkdir(exist_ok=True)
        model = build_model(architecture, vectorizer.vocabulary_size(), len(labels), embedding_matrix)
        with (directory / "summary.txt").open("w") as f:
            model.summary(print_fn=lambda line: f.write(line + "\n"))
        start = time.perf_counter()
        history = model.fit(
            *arrays["train"], validation_data=arrays["validation"],
            epochs=epochs, batch_size=batch_size,
            callbacks=[keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=4, restore_best_weights=True,
            )],
        )
        training_seconds = time.perf_counter() - start
        pd.DataFrame(history.history).to_csv(directory / "history.csv", index=False)
        model_path = directory / "model.keras"
        export_model(model, vectorizer, model_path)
        saved_model = keras.models.load_model(model_path, compile=False)
        sample = tf.constant(frames["test"].text.iloc[:1].tolist())
        expected = model(arrays["test"][0][:1], training=False).numpy()
        np.testing.assert_allclose(saved_model(sample, training=False).numpy(), expected, rtol=1e-5, atol=1e-6)
        # Evaluate the exact exported inference model, including preprocessing.
        y_test = arrays["test"][1]
        probabilities = saved_model.predict(
            tf.constant(frames["test"].text.tolist()), batch_size=batch_size, verbose=0,
        )
        metrics = evaluate_model(y_test, probabilities, labels, directory)
        with tf.device("/CPU:0"):
            cpu_model = keras.models.load_model(model_path, compile=False)
            cpu_model(sample, training=False).numpy()
            start = time.perf_counter()
            for _ in range(20):
                cpu_model(sample, training=False).numpy()
            latency_ms = (time.perf_counter() - start) * 1000 / 20
        errors = frames["test"].assign(predicted=probabilities.argmax(axis=1), confidence=probabilities.max(axis=1))
        errors = errors.loc[errors.label != errors.predicted].copy()
        errors["label"] = errors["label"].map(dict(enumerate(labels)))
        errors["predicted"] = errors["predicted"].map(dict(enumerate(labels)))
        errors.to_csv(directory / "misclassified.csv", index=False)
        rows.append({
            "task": task, "architecture": architecture, "seed": seed,
            **metrics, "parameters": model.count_params(), "training_seconds": training_seconds,
            "epochs": len(history.epoch), "cpu_inference_ms": latency_ms,
            "model_mb": model_path.stat().st_size / 1e6,
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["intent", "emotion", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--glove", type=Path, help="Path to GloVe 100d text or gzip word vectors.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    if args.glove and (not args.glove.is_file() or not args.output):
        parser.error("--glove requires an existing vector file and a separate --output directory.")
    args.output = args.output or Path(__file__).resolve().parent.parent / "runs" / f"seed{args.seed}"
    tasks = ("intent", "emotion") if args.task == "both" else (args.task,)
    if any((args.output / task).exists() for task in tasks):
        parser.error("This run already contains the requested task. Use a new --output directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "tensorflow": tf.__version__, "keras": keras.__version__,
        "gpu": [device.name for device in tf.config.list_physical_devices("GPU")],
    }
    if args.glove:
        import hashlib
        with args.glove.open("rb") as file:
            fingerprint = hashlib.file_digest(file, "sha256").hexdigest()
        settings.update({"embedding_dim": GLOVE_DIM, "embedding": "glove-wiki-gigaword-100",
                         "embedding_sha256": fingerprint})
    settings_path = args.output / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        parser.error("Choose a fresh output directory for different settings.")
    settings_path.write_text(json.dumps(settings, indent=2))
    if (args.output / "metrics.csv").exists() and args.task != "both":
        old = pd.read_csv(args.output / "metrics.csv")
        rows = old.loc[old.task != args.task].to_dict("records")
    else:
        rows = []
    for task in tasks:
        rows.extend(train_task(task, args.output, args.seed, args.epochs, args.batch_size, args.glove))
        pending = args.output / "metrics.tmp"
        pd.DataFrame(rows).to_csv(pending, index=False)
        pending.replace(args.output / "metrics.csv")
    plot_comparison(args.output)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
