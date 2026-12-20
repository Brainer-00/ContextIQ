"""Load only the pretrained vectors used by a fitted training vocabulary."""
import gzip
from pathlib import Path

import numpy as np

GLOVE_DIM = 100


def glove_matrix(vocabulary, path, seed=42):
    path = Path(path)
    lookup = {word: i for i, word in enumerate(vocabulary) if i >= 2}
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0, 0.05, (len(vocabulary), GLOVE_DIM)).astype("float32")
    matrix[0] = 0
    found = set()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        for line in file:
            word, _, values = line.rstrip().partition(" ")
            index = lookup.get(word)
            if index is None or word in found:
                continue
            vector = np.fromstring(values, sep=" ", dtype="float32")
            if vector.shape != (GLOVE_DIM,) or not np.isfinite(vector).all():
                raise ValueError(f"Invalid 100-dimensional vector for {word!r}.")
            matrix[index] = vector
            found.add(word)
            if len(found) == len(lookup):
                break
    if not found:
        raise ValueError("No pretrained vectors matched; check the GloVe file.")
    return matrix, len(found)
