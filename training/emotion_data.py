"""Checksum-verified emotion training sources."""

from pathlib import Path
from urllib.request import urlretrieve
from contextiq.data import digest

TRAIN = {
    "go-train.tsv": (
        "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/train.tsv",
        "1c254a142be5c00e80d819b9ae1bbd36d94b2eeb8f4b1271846508d57e57d9c5",
    ),
    "dair-train.parquet": (
        "https://huggingface.co/datasets/dair-ai/emotion/resolve/cab853a1dbdf4c42c2b3ef2173804746df8825fe/split/train-00000-of-00001.parquet",
        "10817f0f2ea42358bc62f69a09dfb8bd71701727df6d5a387bea742f3ea06417",
    ),
}


def fetch_train(name, cache):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name
    if not path.exists():
        temp = path.with_suffix(".part")
        urlretrieve(TRAIN[name][0], temp)
        if digest(temp) != TRAIN[name][1]:
            temp.unlink()
            raise ValueError("Training dataset checksum mismatch")
        temp.replace(path)
    if digest(path) != TRAIN[name][1]:
        raise ValueError("Training dataset checksum mismatch")
    return path
