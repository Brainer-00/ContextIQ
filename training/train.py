"""Fit MLP/CNN classifiers on frozen features and lock validation policies."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from contextiq.data import CACHE, digest, SOURCES
from training.data import banking, sentiment, outsiders, fingerprint
from contextiq.policy import scope_features, scope_scores
from training.policy import select_policy
from .prepare import prepare


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def load_data(cache, manifest):
    seed, limit = manifest["seed"], manifest["sentiment_limit"]
    bank, _ = banking(cache, seed)
    sent, _ = sentiment(cache, seed, limit)
    out = outsiders(cache, bank, seed)
    result = {}
    for task, rows in (("intent", bank), ("outside", out), ("sentiment", sent)):
        spec = manifest["tasks"][task]
        labels = spec["labels"]
        result[task] = {}
        for split, items in rows.items():
            entry = spec["splits"][split]
            if fingerprint(items) != entry["fingerprint"]:
                raise ValueError("Feature cache split differs from data")
            path = cache / entry["features"]
            if entry.get("sha256") and digest(path) != entry["sha256"]:
                raise ValueError(f"Feature checksum mismatch: {path.name}")
            X = np.load(path, mmap_mode="r")
            y = np.array([labels.index(label) for _, label in items], dtype=np.int32)
            if X.shape != (len(y), 64, 384) or X.dtype != np.float16:
                raise ValueError("Invalid feature cache")
            result[task][split] = (X, y, items)
    return result


def predict_batches(model, features, batch=256):
    return np.concatenate(
        [
            model(np.asarray(features[i : i + batch]), training=False).numpy()
            for i in range(0, len(features), batch)
        ]
    )


def train(output, cache=CACHE, epochs=12, batch=256, sentiment_limit=12000):
    import tensorflow as tf
    import keras
    from contextiq.models import build, ARCHITECTURES

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    if output.exists():
        raise ValueError("Use a new output directory")
    manifest = prepare(cache, sentiment_limit=sentiment_limit)
    data = load_data(cache, manifest)
    output.mkdir(parents=True)
    config = {
        "version": 5,
        "encoder": "sentence-transformers/all-MiniLM-L6-v2",
        "seed": manifest["seed"],
        "manifest": manifest,
        "source_sha256": {
            name: sha
            for name, (_, sha) in SOURCES.items()
            if not name.startswith("sentiment_roberta")
        },
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "tasks": {},
    }
    xknown = data["intent"]["train"][0]
    xother = data["outside"]["train"][0]
    scope = LogisticRegression(
        C=5.0, class_weight="balanced", max_iter=500, random_state=42
    )
    scope.fit(
        np.concatenate([scope_features(xknown), scope_features(xother)]),
        np.r_[np.ones(len(xknown)), np.zeros(len(xother))],
    )
    config["scope_gate"] = {
        "weights": scope.coef_[0].tolist(),
        "bias": float(scope.intercept_[0]),
    }

    class Batches(keras.utils.PyDataset):
        def __init__(self, x, y, training, weights=None):
            super().__init__()
            self.x, self.y, self.training, self.weights = x, y, training, weights
            self.rng = np.random.default_rng(42)
            self.ids = np.arange(len(y))
            self.on_epoch_end()

        def __len__(self):
            return (len(self.y) + batch - 1) // batch

        def __getitem__(self, index):
            ids = self.ids[index * batch : (index + 1) * batch]
            if self.weights is None:
                return self.x[ids], self.y[ids]
            return self.x[ids], self.y[ids], self.weights[self.y[ids]]

        def on_epoch_end(self):
            if self.training:
                self.rng.shuffle(self.ids)

    for task in ("intent", "sentiment"):
        labels = manifest["tasks"][task]["labels"]
        x, y, _ = data[task]["train"]
        vx, vy, _ = data[task]["val"]
        counts = np.bincount(y, minlength=len(labels))
        if (counts == 0).any():
            raise ValueError("Missing class in training")
        weights = np.sqrt(len(y) / (len(labels) * counts)).astype(np.float32)
        entry = {"labels": labels, "models": {}}
        val_probs, unknown_probs = {}, {}
        for arch in ARCHITECTURES:
            keras.backend.clear_session()
            keras.utils.set_random_seed(42)
            model = build(arch, len(labels))
            print(f"Training {task}/{arch}", flush=True)
            start = time.perf_counter()
            history = model.fit(
                Batches(x, y, True, weights),
                validation_data=Batches(vx, vy, False),
                epochs=epochs,
                verbose=2,
                callbacks=[
                    keras.callbacks.EarlyStopping(
                        monitor="val_loss", patience=3, restore_best_weights=True
                    ),
                    keras.callbacks.ReduceLROnPlateau(
                        monitor="val_loss", patience=1, factor=0.5, min_lr=1e-5
                    ),
                ],
            )
            elapsed = time.perf_counter() - start
            path = output / f"{task}_{arch}.keras"
            model.save(path)
            reloaded = keras.models.load_model(path, compile=False)
            np.testing.assert_allclose(
                predict_batches(model, vx[:16]),
                predict_batches(reloaded, vx[:16]),
                atol=1e-5,
            )
            val_probs[arch] = predict_batches(reloaded, vx)
            if task == "intent":
                unknown_probs[arch] = predict_batches(
                    reloaded, data["outside"]["val"][0]
                )
            entry["models"][arch] = {
                "sha256": digest(path),
                "parameters": model.count_params(),
                "seconds": elapsed,
                "history": {
                    k: [float(v) for v in vals] for k, vals in history.history.items()
                },
            }
        gate = config["scope_gate"]
        vscope = scope_scores(vx, gate) if task == "intent" else None
        oscope = (
            scope_scores(data["outside"]["val"][0], gate) if task == "intent" else None
        )
        policy, stats, target = select_policy(
            task, vy, val_probs, vscope, unknown_probs or None, oscope
        )
        entry.update(policy=policy, validation=stats, validation_targets_met=target)
        print(
            task,
            json.dumps({"policy": policy, "validation": stats, "targets_met": target}),
            flush=True,
        )
        config["tasks"][task] = entry
    write_json(output / "run.json", config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--sentiment-limit", type=int, default=12000)
    args = parser.parse_args()
    train(args.output, args.cache, args.epochs, args.batch, args.sentiment_limit)
