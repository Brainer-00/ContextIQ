import hashlib
import json
import string

import pandas as pd
from sklearn.model_selection import train_test_split

DATASETS = {
    "intent": ("PolyAI/banking77", None),
    "emotion": ("dair-ai/emotion", "split"),
}


def text_key(text):
    return " ".join(text.lower().translate(str.maketrans("", "", string.punctuation)).split())


def prepare_splits(frames, seed=42):
    frames = {name: frame.copy() for name, frame in frames.items()}
    audit = {}
    seen = set()
    for name in ("test", "validation", "train"):
        if name not in frames:
            continue
        frame = frames[name]
        keys = frame["text"].map(text_key)
        keep = keys.ne("") & ~keys.isin(seen)
        audit[name] = {"original": len(frame), "removed": int((~keep).sum())}
        frame = frame.loc[keep].copy()
        if name != "test":
            frame["_key"] = keys[keep]
            conflicts = frame.groupby("_key")["label"].transform("nunique") > 1
            frame = frame.loc[~conflicts].drop_duplicates("_key").drop(columns="_key")
            audit[name]["removed"] = audit[name]["original"] - len(frame)
        seen.update(frame["text"].map(text_key))
        frames[name] = frame.reset_index(drop=True)
    if "validation" not in frames:
        audit["train"]["cleaned_before_validation"] = len(frames["train"])
        train, validation = train_test_split(
            frames["train"], test_size=0.15, random_state=seed,
            stratify=frames["train"]["label"],
        )
        frames["train"] = train.reset_index(drop=True)
        frames["validation"] = validation.reset_index(drop=True)
    for name, frame in frames.items():
        audit.setdefault(name, {})["kept"] = len(frame)
    return frames, audit


def split_fingerprints(frames):
    fingerprints = {}
    for name, frame in frames.items():
        digest = hashlib.sha256()
        for text, label in frame[["text", "label"]].itertuples(index=False, name=None):
            digest.update((json.dumps([text, int(label)], ensure_ascii=False) + "\n").encode("utf-8"))
        fingerprints[name] = digest.hexdigest()
    return fingerprints


def load_task(task, seed=42):
    from datasets import load_dataset

    source, config = DATASETS[task]
    dataset = load_dataset(source, config)
    labels = dataset["train"].features["label"].names
    frames = {
        name: dataset[name].to_pandas()[["text", "label"]]
        for name in ("train", "validation", "test") if name in dataset
    }
    frames, audit = prepare_splits(frames, seed)
    return frames, labels, audit
