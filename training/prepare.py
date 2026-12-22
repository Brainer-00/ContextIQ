"""Encode official datasets once and reuse identical frozen features."""

import argparse
import json
from pathlib import Path

import numpy as np

from contextiq.data import CACHE, digest
from training.data import banking, sentiment, outsiders, fingerprint
from contextiq.encoder import Encoder


def prepare(cache=CACHE, seed=42, sentiment_limit=12000, threads=4):
    bank, ilabels = banking(cache, seed)
    sent, slabels = sentiment(cache, seed, sentiment_limit)
    outside = outsiders(cache, bank, seed)
    encoder = Encoder(cache, threads)
    result = {}
    manifest_path = cache / "features.json"
    previous = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {"tasks": {}}
    )
    for task, splits, labels in (
        ("intent", bank, ilabels),
        ("outside", outside, ["outside"]),
        ("sentiment", sent, slabels),
    ):
        info = {"labels": labels, "splits": {}}
        for split in ("train", "val", "test"):
            rows = splits[split]
            sha = fingerprint(rows)
            path = cache / f"{task}_{split}_{sha[:16]}.npy"
            if path.exists():
                features = np.load(path, mmap_mode="r")
                if (
                    features.shape != (len(rows), 64, 384)
                    or features.dtype != np.float16
                ):
                    raise ValueError("Invalid feature cache")
            else:
                features = encoder.embeddings(rows, path)
            del features
            checksum = digest(path)
            old = previous["tasks"].get(task, {}).get("splits", {}).get(split, {})
            if (
                old.get("features") == path.name
                and old.get("sha256", checksum) != checksum
            ):
                raise ValueError(f"Feature cache checksum mismatch: {path.name}")
            info["splits"][split] = {
                "count": len(rows),
                "fingerprint": sha,
                "features": path.name,
                "sha256": checksum,
            }
        result[task] = info
    manifest = {"seed": seed, "sentiment_limit": sentiment_limit, "tasks": result}
    temp = manifest_path.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temp.replace(manifest_path)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--sentiment-limit", type=int, default=12000)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    prepare(args.cache, sentiment_limit=args.sentiment_limit, threads=args.threads)
