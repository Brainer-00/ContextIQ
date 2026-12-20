"""Shared, train-only text representation for both feed-forward networks."""
import re
import unicodedata
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from contextiq.v2.data import normalized_key

NEGATIVES = Path(__file__).with_name("hard_negatives.txt")


def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"n['’]t\b", " not", text)
    return " ".join(text.split())


def feature_key(text):
    return normalized_key(normalize(text))


def features():
    return FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), max_features=8000,
                                 token_pattern=r"(?u)\b\w+\b", sublinear_tf=True,
                                 preprocessor=normalize, dtype=np.float32)),
        ("characters", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                      max_features=12000, sublinear_tf=True,
                                      preprocessor=normalize, dtype=np.float32)),
    ])


def typo(text, rng):
    words = text.split()
    candidates = [i for i, w in enumerate(words) if w.isalpha() and len(w) >= 6]
    if not candidates:
        return text
    i = int(rng.choice(candidates))
    word = words[i]
    j = int(rng.integers(1, len(word) - 2))
    words[i] = word[:j] + word[j+1] + word[j] + word[j+2:]
    return " ".join(words)


def training_rows(rows, seed, augmented):
    """Use only original training labels; new negative sentences are authored, not model predictions."""
    train = list(rows["train"])
    if not augmented:
        return train, {"original": len(train), "authored_oos": 0, "typos": 0, "repeat_oos": 0}
    reserved = {feature_key(t) for split in ("validation", "test") for t, _ in rows[split]}
    seen = {feature_key(t) for t, _ in train} | reserved
    rng = np.random.default_rng(seed)
    added = []
    for text in NEGATIVES.read_text(encoding="utf-8").splitlines():
        key = feature_key(text)
        if key and key not in seen:
            added.append((text, ("oos",)))
            seen.add(key)
    noisy = []
    for i in rng.choice(len(train), size=len(train)//4, replace=False):
        text, labels = train[int(i)]
        changed = typo(text, rng)
        key = feature_key(changed)
        if key and key not in seen:
            noisy.append((changed, labels))
            seen.add(key)
    unknown = [row for row in train + added + noisy if row[1] == ("oos",)]
    repeated = [unknown[int(i)] for i in rng.choice(len(unknown), size=max(0, 1000-len(unknown)), replace=True)]
    return train + added + noisy + repeated, {"original": len(train), "authored_oos": len(added),
                                              "typos": len(noisy), "repeat_oos": len(repeated)}
