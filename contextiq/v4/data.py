"""DBpedia-14 descriptions, with stratified train sampling and official test."""
import csv
import hashlib
import io
import json
import re
import string
import tarfile
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

CACHE = Path(".cache/contextiq_v4")
SOURCE = "https://raw.githubusercontent.com/srhrshr/torchDatasets/master/dbpedia_csv.tar.gz"
SOURCE_SHA = "4ac560d00e1361c95fa98dacb75da2830a6b6779febe754720855330299789c1"
GLOVE_URL = "https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz"
GLOVE_MD5 = "40ec481866001177b8cd4cb0df92924f"
LENGTH = 96
VOCAB = 25000
DIM = 100
LABELS = ("Company", "Educational Institution", "Artist", "Athlete", "Office Holder",
          "Means of Transportation", "Building", "Natural Place", "Village", "Animal",
          "Plant", "Album", "Film", "Written Work")


def digest(path, algorithm="sha256"):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, algorithm).hexdigest()


def fetch(path, url, expected, algorithm="sha256"):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(".part")
        urlretrieve(url, temporary)
        if digest(temporary, algorithm) != expected:
            temporary.unlink()
            raise ValueError(f"Checksum mismatch for {path.name}")
        temporary.replace(path)
    if digest(path, algorithm) != expected:
        raise ValueError(f"Checksum mismatch for {path.name}")


def key(text):
    # Follow the model's lower-and-strip-punctuation preprocessing and truncation.
    normalized = " ".join(text.lower().translate(str.maketrans("", "", string.punctuation)).split()[:LENGTH])
    return hashlib.sha256(normalized.encode()).digest() if normalized else None


def records(archive, split):
    with tarfile.open(archive, "r:gz") as tar:
        with io.TextIOWrapper(tar.extractfile(f"dbpedia_csv/{split}.csv"), encoding="utf-8", newline="") as source:
            for label, _, content in csv.reader(source):
                index = int(label)-1
                if not 0 <= index < len(LABELS):
                    raise ValueError("Unexpected DBpedia label.")
                yield content, index


def fingerprint(rows):
    h = hashlib.sha256()
    for text, label in rows:
        h.update(json.dumps([text, label], ensure_ascii=False).encode()+b"\n")
    return h.hexdigest()


def load(cache=CACHE, seed=42, per_class=4000, val_per_class=500):
    archive = cache/"dbpedia_csv.tar.gz"
    fetch(archive, SOURCE, SOURCE_SHA)
    if per_class < 1 or val_per_class < 1 or per_class+val_per_class > 40000:
        raise ValueError("Invalid stratified sample size.")
    test = list(records(archive, "test"))
    if Counter(y for _, y in test) != {i: 5000 for i in range(14)}:
        raise ValueError("Unexpected official test distribution.")
    seen = {key(text) for text, _ in test}
    rng = np.random.default_rng(seed)
    chosen = [rng.choice(40000, per_class+val_per_class, replace=False) for _ in LABELS]
    train_ids = [set(x[:per_class]) for x in chosen]
    val_ids = [set(x[per_class:]) for x in chosen]
    buckets = {"train": [], "validation": []}
    counts = Counter()
    for text, label in records(archive, "train"):
        i = counts[label]
        counts[label] += 1
        if i in train_ids[label]:
            buckets["train"].append((text, label))
        elif i in val_ids[label]:
            buckets["validation"].append((text, label))
    if counts != {i: 40000 for i in range(14)}:
        raise ValueError("Unexpected official training distribution.")
    removed = {}
    for split in ("validation", "train"):
        rows = []
        groups = {}
        for text, label in buckets[split]:
            k = key(text)
            if k is not None and k not in seen:
                groups.setdefault(k, []).append((text, label))
        for k, group in groups.items():
            if len({label for _, label in group}) == 1:
                rows.append(group[0])
            seen.add(k)
        removed[split] = len(buckets[split])-len(rows)
        if set(y for _, y in rows) != set(range(14)):
            raise ValueError("A sampled class is missing.")
        buckets[split] = rows
    buckets["test"] = test
    audit = {name: {"count": len(rows), "class_counts": dict(Counter(label for _, label in rows)),
                    "fingerprint": fingerprint(rows), "removed": removed.get(name, 0)}
             for name, rows in buckets.items()}
    return buckets, audit
