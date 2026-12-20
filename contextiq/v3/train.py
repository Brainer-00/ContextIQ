"""CPU-friendly SLP/MLP comparison; choose training recipe on validation alone."""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from contextiq.v2.data import CACHE, SOURCES, clean_splits, load_task
from contextiq.v3.features import features, training_rows, NEGATIVES, normalize
from contextiq.v3.policy import choose_policy

ARCHITECTURES = {"slp": (), "mlp": (128,)}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset(cache):
    from urllib.request import urlretrieve
    cache.mkdir(parents=True, exist_ok=True)
    source = cache/"clinc.json"
    if not source.exists():
        temp = source.with_suffix(".part")
        urlretrieve(SOURCES["clinc.json"], temp)
        temp.replace(source)
    rows, names, audit = load_task("intent", cache)
    normalized = {split: [(normalize(text), labels) for text, labels in entries]
                  for split, entries in rows.items()}
    cleaned, feature_audit = clean_splits(normalized)
    return cleaned, names, {"original": audit, "feature_normalized": feature_audit}


def encode(rows, names):
    labels = {name: i for i, name in enumerate(names)}
    return np.array([labels[label[0]] for _, label in rows])


def train(output, cache, seed=42, epochs=25):
    rows, names, audit = dataset(cache)
    output.mkdir(parents=True, exist_ok=False)
    validation = rows["validation"]
    vy = encode(validation, names)
    candidates = []
    for recipe in ("original", "augmented"):
        folder = output/recipe
        folder.mkdir()
        samples, counts = training_rows(rows, seed, recipe == "augmented")
        vectorizer = features()
        x = vectorizer.fit_transform([text for text, _ in samples])
        y = encode(samples, names)
        v = vectorizer.transform([text for text, _ in validation])
        joblib.dump(vectorizer, folder/"features.joblib", compress=3)
        results = {}
        for name, hidden in ARCHITECTURES.items():
            print(f"Training {recipe}/{name} on {len(samples):,} examples…", flush=True)
            model = MLPClassifier(hidden_layer_sizes=hidden, max_iter=epochs, batch_size=256,
                                  learning_rate_init=.003, alpha=.0001, random_state=seed,
                                  tol=1e-5, n_iter_no_change=5)
            start = time.perf_counter()
            with threadpool_limits(limits=2):
                model.fit(x, y)
                scores = model.predict_proba(v)
            elapsed = time.perf_counter()-start
            if list(model.classes_) != list(range(len(names))) or not np.isfinite(scores).all():
                raise ValueError("Unexpected model output.")
            policy, metrics = choose_policy(vy, scores, names.index("oos"))
            joblib.dump(model, folder/f"{name}.joblib", compress=3)
            loaded = joblib.load(folder/f"{name}.joblib")
            np.testing.assert_allclose(loaded.predict_proba(v[:8]), scores[:8], rtol=1e-5, atol=1e-6)
            results[name] = {"policy": policy, "validation": metrics, "seconds": elapsed,
                             "parameters": sum(w.size for w in model.coefs_+model.intercepts_),
                             "iterations": model.n_iter_, "loss": list(model.loss_curve_),
                             "converged_before_limit": model.n_iter_ < epochs}
            print(json.dumps({"recipe": recipe, "architecture": name, **metrics}, indent=2), flush=True)
        candidates.append({"recipe": recipe, "augmentation": counts, "models": results})
    def rank(candidate):
        metrics = [r["validation"] for r in candidate["models"].values()]
        return (sum(m["prior_adjusted_accuracy"] >= .95 and m["supported_coverage"] >= .75 for m in metrics),
                np.mean([(m["supported_correct_rate"]+m["unknown_rejection"])/2 for m in metrics]))
    selected = max(candidates, key=rank)
    # Both architectures use the same selected recipe and feature map.
    for path in (output/selected["recipe"]).iterdir():
        shutil.copy2(path, output/path.name)
    files = {p.name: digest(p) for p in output.glob("*.joblib")}
    settings = {"version": 3, "seed": seed, "max_iterations": epochs, "sklearn": sklearn.__version__,
                "dataset_sha256": digest(cache/"clinc.json"), "hard_negatives_sha256": digest(NEGATIVES),
                "split_audit": audit, "labels": names, "selected_recipe": selected["recipe"],
                "candidates": candidates, "models": selected["models"], "files": files}
    write_json(output/"run.json", settings)
    print("Selected recipe:", selected["recipe"], flush=True)
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    if args.epochs < 1 or args.output.exists():
        parser.error("Use a positive iteration limit and a new output path.")
    train(args.output, args.cache, args.seed, args.epochs)


if __name__ == "__main__":
    main()
