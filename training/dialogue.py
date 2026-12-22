"""Pinned DailyDialog utterances; keep dataset partitions and text duplicates separate."""

from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

from contextiq.data import digest
from training.data import normalized
from contextiq.emotion_base import FAMILIES

CACHE = Path(".cache/v7")
BASE = "https://huggingface.co/datasets/DeepPavlov/daily_dialog/resolve/12f30df52a776875c2e334d9d051fa67afd15756/data/"
HASHES = {
    "train": "d8592f4b62ff2eaaa0d0a338472945011e2d713c20c07f1b38283c27ed84fba9",
    "validation": "f5b08336227cde6c73c92c4f6c80fd4756c1b786fbcb7dad2931be0d97298940",
    "test": "0a2ec090c0df443ec48bc13d39f42e42ee7fee4bc74a177a9e278e17cbcf66b5",
}
LABELS = ("neutral", "anger", "disgust", "fear", "joy", "sadness", "surprise")


def fetch(split, cache=CACHE):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"daily-{split}.parquet"
    if not path.exists():
        temp = path.with_suffix(".part")
        urlretrieve(BASE + f"{split}-00000-of-00001.parquet", temp)
        if digest(temp) != HASHES[split]:
            temp.unlink()
            raise ValueError("DailyDialog data checksum mismatch")
        temp.replace(path)
    if digest(path) != HASHES[split]:
        raise ValueError("DailyDialog data checksum mismatch")
    return path


def daily_splits(cache=CACHE):
    import pyarrow.parquet as pq

    result = {}
    seen = set()
    caps = {"train": (900, 450), "validation": (550, 180), "test": (800, 250)}
    for split in ("test", "validation", "train"):
        table = pq.read_table(fetch(split, cache), columns=["dialog", "emotion_label"])
        groups = {}
        for dialogue, label in zip(
            table["dialog"].to_pylist(), table["emotion_label"].to_pylist(), strict=True
        ):
            text = dialogue[-1].strip()
            key = normalized(text)
            if key and key not in seen:
                groups.setdefault(key, []).append((text, LABELS[label]))
        rows = [
            values[0] for values in groups.values() if len({v[1] for v in values}) == 1
        ]
        seen.update(groups)
        rng = np.random.default_rng(417)
        picked = []
        for label in FAMILIES:
            subset = [r for r in rows if r[1] == label]
            n = min(len(subset), caps[split][int(label != "neutral")])
            picked.extend(subset[i] for i in rng.choice(len(subset), n, replace=False))
        rng.shuffle(picked)
        result[split] = picked
    return result
