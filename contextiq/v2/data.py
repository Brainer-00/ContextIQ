"""Official CLINC150 OOS+ and GoEmotions splits, without cross-split text leakage."""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlretrieve

SPLITS = ("train", "validation", "test")
SOURCES = {
    "clinc.json": "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_oos_plus.json",
    **{f"{name}.tsv": f"https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/{source}.tsv"
       for name, source in zip(SPLITS, ("train", "dev", "test"))},
    "emotions.txt": "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/emotions.txt",
}
CACHE = Path(".cache/contextiq_v2")
# Published Ekman-level grouping, GoEmotions paper, section 5.
GROUPS = {
    "anger": ("anger", "annoyance", "disapproval"),
    "disgust": ("disgust",),
    "fear": ("fear", "nervousness"),
    "joy": ("admiration", "amusement", "approval", "caring", "desire", "excitement",
            "gratitude", "joy", "love", "optimism", "pride", "relief"),
    "sadness": ("sadness", "disappointment", "embarrassment", "grief", "remorse"),
    "surprise": ("confusion", "curiosity", "realization", "surprise"),
    "neutral": ("neutral",),
}
EMOTIONS = tuple(GROUPS)
LOOKUP = {name: group for group, names in GROUPS.items() for name in names}
EXPECTED = {"intent": (15250, 3100, 5500), "emotion": (43410, 5426, 5427)}


def normalized_key(text):
    return re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKC", text).lower()).strip()


def clean_splits(splits):
    """Keep the official test split, remove empty rows and earlier-split duplicates.

    Conflicting labels within training or validation are excluded, not guessed.
    Exact duplicate test examples are retained for comparability.
    """
    seen = set()
    cleaned, audit = {}, {}
    for split in reversed(SPLITS):
        buckets = defaultdict(list)
        stats = dict(original=len(splits[split]), empty=0, overlap=0, duplicate=0, conflict=0)
        for text, labels in splits[split]:
            key = normalized_key(text)
            if not key:
                stats["empty"] += 1
            elif split != "test" and key in seen:
                stats["overlap"] += 1
            else:
                buckets[key].append((text, tuple(sorted(labels))))
        rows = []
        for key, entries in buckets.items():
            if split == "test":
                rows.extend(entries)
            elif len({labels for _, labels in entries}) > 1:
                stats["conflict"] += len(entries)
                continue
            else:
                rows.append(entries[0])
                stats["duplicate"] += len(entries) - 1
            seen.add(key)
        counts = Counter(label for _, labels in rows for label in labels)
        stats.update(kept=len(rows), classes=dict(sorted(counts.items())),
                     multilabel=sum(len(labels) > 1 for _, labels in rows),
                     max_words=max((len(text.split()) for text, _ in rows), default=0))
        stats["fingerprint"] = hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()
        cleaned[split], audit[split] = rows, stats
    return cleaned, audit


def download(cache):
    cache.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        path = cache / name
        if not path.exists():
            temp = path.with_suffix(path.suffix + ".part")
            print(f"Downloading {name}…", flush=True)
            urlretrieve(url, temp)
            temp.replace(path)
    return {name: hashlib.sha256((cache / name).read_bytes()).hexdigest() for name in SOURCES}


def load_task(task, cache=CACHE):
    if task == "intent":
        raw = json.loads((cache / "clinc.json").read_text(encoding="utf-8"))
        splits = {split: [(text, (label,)) for text, label in raw[key] + raw["oos_" + key]]
                  for split, key in zip(SPLITS, ("train", "val", "test"))}
        names = sorted({label for _, labels in splits["train"] for label in labels})
        if len(names) != 151 or "oos" not in names:
            raise ValueError("Expected 150 supported intents and the oos class.")
    elif task == "emotion":
        fine = (cache / "emotions.txt").read_text(encoding="utf-8").splitlines()
        if len(fine) != 28 or set(fine) != set(LOOKUP):
            raise ValueError("Unexpected GoEmotions label vocabulary.")
        names = list(EMOTIONS)
        splits = {}
        for split in SPLITS:
            rows = []
            for line in (cache / f"{split}.tsv").read_text(encoding="utf-8").splitlines():
                text, indices, _ = line.split("\t")
                ids = [int(i) for i in indices.split(",")]
                if any(i < 0 or i >= len(fine) for i in ids):
                    raise ValueError("Unexpected emotion label index.")
                labels = tuple(sorted({LOOKUP[fine[i]] for i in ids}))
                rows.append((text, labels))
            splits[split] = rows
    else:
        raise ValueError(f"Unknown task: {task}")
    if tuple(len(splits[s]) for s in SPLITS) != EXPECTED[task]:
        raise ValueError(f"Unexpected official split counts for {task}.")
    rows, audit = clean_splits(splits)
    if any(set(audit[s]["classes"]) != set(names) for s in SPLITS):
        raise ValueError(f"A {task} split is missing or contains unexpected classes.")
    return rows, names, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    print(json.dumps({"sources": download(args.cache),
                      **{task: load_task(task, args.cache)[2] for task in ("intent", "emotion")}}, indent=2))


if __name__ == "__main__":
    main()
