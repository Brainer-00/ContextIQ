"""EmoWOZ support-dialogue annotations used only for neutral vs expressed emotion."""

from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import json

import numpy as np

from contextiq.data import digest
from training.data import normalized
from .dialogue import CACHE

URL = "https://huggingface.co/datasets/ConvLab/emowoz/resolve/f112371dc2b5a5b07dc113361c997201021724d5/data.zip"
SHA = "e7e2e0d393132f72faf60afb6d57a361db245a59fb38e73c2e955f368a22a66d"


def support_splits(cache=CACHE):
    path = Path(cache) / "emowoz.zip"
    if not path.exists():
        temp = path.with_suffix(".part")
        urlretrieve(URL, temp)
        if digest(temp) != SHA:
            temp.unlink()
            raise ValueError("EmoWOZ source checksum mismatch")
        temp.replace(path)
    if digest(path) != SHA:
        raise ValueError("EmoWOZ source checksum mismatch")
    with ZipFile(path) as z:
        dialogues = json.load(z.open("data/dialogues.json"))
    raw = {"train": [], "validation": [], "test": []}
    for d in dialogues:
        split = {
            "train": "train",
            "validation": "validation",
            "val": "validation",
            "test": "test",
        }[d["data_split"]]
        for turn in d["turns"]:
            if turn["speaker"] != "user":
                continue
            label = next(
                (a["emotion"] for a in turn.get("emotion", []) if "emotion" in a), None
            )
            if label is not None:
                raw[split].append((turn["utterance"].strip(), int(label == 0)))
    seen = set()
    result = {}
    for split in ("test", "validation", "train"):
        groups = {}
        for t, y in raw[split]:
            key = normalized(t)
            if key and key not in seen:
                groups.setdefault(key, []).append((t, y))
        rows = [v[0] for v in groups.values() if len({y for _, y in v}) == 1]
        seen.update(groups)
        rng = np.random.default_rng(762)
        cap = {"train": (10000, 10000), "validation": (700, 700), "test": (1000, 1000)}[
            split
        ]
        chosen = []
        for label in (0, 1):
            group = [r for r in rows if r[1] == label]
            chosen.extend(
                group[i]
                for i in rng.choice(
                    len(group), min(len(group), cap[label]), replace=False
                )
            )
        rng.shuffle(chosen)
        result[split] = chosen
    return result
