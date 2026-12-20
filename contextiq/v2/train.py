"""Train CNN and BiLSTM on the new tasks; never overwrite a previous run."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from contextiq.embeddings import glove_matrix
from contextiq.v2.data import CACHE, SPLITS, download, load_task
from contextiq.v2.evaluate import assess

ARCHITECTURES = ("cnn", "bilstm")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def encode_labels(rows, names, multilabel):
    indices = {name: i for i, name in enumerate(names)}
    if not multilabel:
        return np.array([indices[labels[0]] for _, labels in rows], dtype=np.int32)
    targets = np.zeros((len(rows), len(names)), dtype=np.float32)
    for i, (_, labels) in enumerate(rows):
        targets[i, [indices[label] for label in labels]] = 1
    return targets


def train(args):
    import keras
    import tensorflow as tf
    from contextiq.models import export_model
    from contextiq.v2.models import DIM, LENGTH, VOCAB, build_model, vectorizer_for

    source_hashes = download(args.cache)
    tasks = ("intent", "emotion") if args.task == "both" else (args.task,)
    data = {task: load_task(task, args.cache) for task in tasks}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "settings.json", {
        "version": 2, "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "sequence_length": LENGTH, "vocab_limit": VOCAB, "embedding_dim": DIM,
        "embedding": "glove-wiki-gigaword-100" if args.glove else "random",
        "embedding_sha256": hashlib.sha256(args.glove.read_bytes()).hexdigest() if args.glove else None,
        "sources": source_hashes, "tensorflow": tf.__version__, "keras": keras.__version__,
        "gpu": [device.name for device in tf.config.list_physical_devices("GPU")],
    })
    summary = []
    for task, (rows, names, audit) in data.items():
        directory = args.output / task
        directory.mkdir()
        write_json(directory / "labels.json", names)
        write_json(directory / "audit.json", audit)
        multilabel = task == "emotion"
        texts = {split: tf.constant([text for text, _ in rows[split]]) for split in SPLITS}
        targets = {split: encode_labels(rows[split], names, multilabel) for split in SPLITS}
        vectorizer = vectorizer_for(texts["train"])
        vocab = vectorizer.get_vocabulary()
        if args.glove:
            matrix, matched = glove_matrix(vocab, args.glove, args.seed)
        else:
            matrix = np.random.default_rng(args.seed).normal(0, .05, (len(vocab), DIM)).astype("float32")
            matrix[0] = 0
            matched = 0
        write_json(directory / "embedding_coverage.json", {"matched": matched, "eligible": len(vocab)-2})
        tokens = {split: vectorizer(texts[split]).numpy() for split in SPLITS}
        for architecture in ARCHITECTURES:
            keras.backend.clear_session()
            keras.utils.set_random_seed(args.seed)
            model = build_model(architecture, len(vocab), len(names), multilabel, matrix)
            path = directory / architecture
            path.mkdir()
            print(f"Training {task}/{architecture}…", flush=True)
            start = time.perf_counter()
            history = model.fit(
                tokens["train"], targets["train"],
                validation_data=(tokens["validation"], targets["validation"]),
                batch_size=args.batch_size, epochs=args.epochs,
                callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=4,
                                                         restore_best_weights=True),
                           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2,
                                                              factor=.5, min_lr=1e-5)],
                verbose=2,
            )
            seconds = time.perf_counter() - start
            write_json(path / "history.json", {k: [float(v) for v in values] for k, values in history.history.items()})
            model_path = path / "model.keras"
            export_model(model, vectorizer, model_path)
            saved = keras.models.load_model(model_path, compile=False)
            raw = texts["validation"][:8]
            np.testing.assert_allclose(saved(raw, training=False).numpy(),
                                       model(tokens["validation"][:8], training=False).numpy(), atol=1e-6, rtol=1e-5)
            probabilities = {split: saved.predict(texts[split], batch_size=args.batch_size, verbose=0)
                             for split in ("validation", "test")}
            if any(not np.isfinite(value).all() for value in probabilities.values()):
                raise ValueError("Model output contains non-finite scores.")
            result = assess(task, targets["validation"], probabilities["validation"], targets["test"],
                            probabilities["test"], names)
            write_json(path / "evaluation.json", result)
            row = {"task": task, "architecture": architecture, "macro_f1": result["macro_f1"],
                   "accuracy" if not multilabel else "subset_accuracy":
                       result["accuracy" if not multilabel else "subset_accuracy"],
                   "parameters": int(model.count_params()), "training_seconds": seconds,
                   "epochs": len(history.history["loss"]), "model_mb": model_path.stat().st_size / 1e6}
            if multilabel:
                row["micro_f1"] = result["micro_f1"]
            else:
                row.update(result["test_review"])
            summary.append(row)
            write_json(args.output / "summary.json", summary)
            print(json.dumps(row, indent=2), flush=True)
    write_json(args.output / "complete.json", {"tasks": list(tasks), "models": len(summary)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("both", "intent", "emotion"), default="both")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--glove", type=Path)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory; existing runs are preserved.")
    if args.glove and not args.glove.is_file():
        parser.error("GloVe vectors file does not exist.")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")
    train(args)


if __name__ == "__main__":
    main()
