"""Pinned benchmark inputs and reproducible, disjoint splits."""

import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from sklearn.model_selection import train_test_split

CACHE = Path(".cache/v5")
BANK = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
TWEET = (
    "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/sentiment/"
)
CLINC = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/"
ENCODER = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/321b1453a093b6ed637ddb765600dbdd288610c8/"
ROBERTA = "https://huggingface.co/Xenova/twitter-roberta-base-sentiment-latest/resolve/f3ec4d0925f90c3ca7ee7814f52d6ee7cf180445/"
SOURCES = {
    "sentiment_roberta.onnx": (
        ROBERTA + "onnx/model_quantized.onnx",
        "046f7e4cc46b399558fa9b2de966f6b0d42c69e4b01f582bfb4099b01a0bb5d7",
    ),
    "sentiment_roberta_tokenizer.json": (
        ROBERTA + "tokenizer.json",
        "1e6506713f00e34406a757acb80f9f3233c1c3950857d32bbc41bcd419d5d8b6",
    ),
    "bank_train.csv": (
        BANK + "train.csv",
        "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    ),
    "bank_test.csv": (
        BANK + "test.csv",
        "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    ),
    "clinc.json": (
        CLINC + "data_full.json",
        "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0",
    ),
    "domains.json": (
        CLINC + "domains.json",
        "b947b579d3b8e74b06f93b01083d8efaff2888b43a3e362533bd88a6e1211b3a",
    ),
    "encoder.onnx": (
        ENCODER + "onnx/model_quint8_avx2.onnx",
        "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    ),
    "tokenizer.json": (
        ENCODER + "tokenizer.json",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    ),
}
for split, hashes in {
    "train": (
        "368f01052ea6fd8ffc408a2a2e6ac9669e31542581a0396ef16591ea26eb98a6",
        "122bfb1732fb6995b0e5c5f726c0ba457c469c3b6e60513007ce5037f23e65d4",
    ),
    "val": (
        "e5b021e6fc45064c260b09814b803d8f56cada519c4d952d72f43d48a350a964",
        "b4566926c72e2e4e2916c864def94e76c4cdde52446af2c7ba4fc2006e057e51",
    ),
    "test": (
        "09a93a55c63fd93f97485ef7302889d7edb4091cd49733aa37da094f0bfa0675",
        "6afb4afe9374d1f983bcf9a7c79b108d0f37fdf020a83f30488309bed215db9d",
    ),
}.items():
    for kind, sha in zip(("text", "labels"), hashes):
        SOURCES[f"sent_{split}_{kind}.txt"] = (TWEET + f"{split}_{kind}.txt", sha)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name, cache=CACHE):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name
    url, expected = SOURCES[name]
    if not path.exists():
        temp = path.with_suffix(path.suffix + ".part")
        urlretrieve(url, temp)
        if digest(temp) != expected:
            temp.unlink()
            raise ValueError(f"Checksum mismatch: {name}")
        temp.replace(path)
    if digest(path) != expected:
        raise ValueError(f"Checksum mismatch: {name}")
    return path


def normalized(text):
    return " ".join(
        re.sub(r"[^\w]+", " ", unicodedata.normalize("NFKC", text).casefold()).split()
    )


def fingerprint(rows):
    data = "\n".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows
    )
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def clean_splits(train, val, test):
    """Keep official test rows; remove normalized overlap and ambiguous fit rows."""
    seen = {normalized(t) for t, _ in test}
    clean = {}
    for split, rows in (("val", val), ("train", train)):
        groups = {}
        for text, label in rows:
            key = normalized(text)
            if key and key not in seen:
                groups.setdefault(key, []).append((text, label))
        clean[split] = [
            group[0] for group in groups.values() if len({y for _, y in group}) == 1
        ]
        seen.update(groups)
    clean["test"] = test
    return clean


def banking(cache, seed):
    def read(name):
        with fetch(name, cache).open(encoding="utf-8", newline="") as f:
            return [(r["text"], r["category"]) for r in csv.DictReader(f)]

    original, test = read("bank_train.csv"), read("bank_test.csv")
    labels = sorted({y for _, y in original})
    if len(original) != 10003 or len(test) != 3080 or len(labels) != 77:
        raise ValueError("Unexpected BANKING77 data")
    train, val = train_test_split(
        original, test_size=0.15, random_state=seed, stratify=[y for _, y in original]
    )
    splits = clean_splits(train, val, test)
    # Training-only noise: realistic spelling slips and non-intent affect.
    rng = np.random.default_rng(seed)
    suffixes = (
        "Please help me.",
        "I'm really worried.",
        "I'm frustrated.",
        "Could you explain?",
        "Thanks in advance.",
        "I need some help.",
    )
    seen = {normalized(t) for rows in splits.values() for t, _ in rows}
    extra = []
    for text, label in splits["train"]:
        variant = text
        if rng.random() < 0.35:
            words = list(re.finditer(r"[A-Za-z]{5,}", variant))
            if words:
                word = words[rng.integers(len(words))]
                i = word.start() + rng.integers(1, len(word.group()) - 1)
                variant = variant[:i] + variant[i + 1] + variant[i] + variant[i + 2 :]
        if rng.random() < 0.75:
            variant += " " + suffixes[rng.integers(len(suffixes))]
        key = normalized(variant)
        if key not in seen:
            extra.append((variant, label))
            seen.add(key)
    splits["train"] += extra
    return splits, labels


def sentiment(cache, seed, limit):
    labels = ["negative", "neutral", "positive"]
    splits = {}
    for split in ("train", "val", "test"):
        texts = (
            fetch(f"sent_{split}_text.txt", cache)
            .read_text(encoding="utf-8")
            .splitlines()
        )
        ids = (
            fetch(f"sent_{split}_labels.txt", cache)
            .read_text(encoding="utf-8")
            .splitlines()
        )
        splits[split] = [(t, labels[int(y)]) for t, y in zip(texts, ids, strict=True)]
    if [len(splits[s]) for s in ("train", "val", "test")] != [45615, 2000, 12284]:
        raise ValueError("Unexpected TweetEval sentiment data")
    splits = clean_splits(**splits)
    if limit and limit < len(splits["train"]):
        rows = splits["train"]
        splits["train"], _ = train_test_split(
            rows, train_size=limit, random_state=seed, stratify=[y for _, y in rows]
        )
    return splits, labels


def outsiders(cache, known, seed):
    domains = json.loads(fetch("domains.json", cache).read_text(encoding="utf-8"))
    source = json.loads(fetch("clinc.json", cache).read_text(encoding="utf-8"))
    allowed = {
        y
        for d in (
            "kitchen_and_dining",
            "home",
            "auto_and_commute",
            "utility",
            "small_talk",
            "meta",
        )
        for y in domains[d]
    }
    # Financial and account-adjacent intents not covered by BANKING77.
    allowed.update(
        (
            "interest_rate",
            "min_payment",
            "bill_due",
            "bill_balance",
            "order_checks",
            "improve_credit_score",
            "credit_score",
            "credit_limit",
            "credit_limit_change",
            "apr",
            "redeem_rewards",
            "rewards_balance",
            "taxes",
            "income",
            "w2",
            "rollover_401k",
            "insurance",
            "insurance_change",
            "payday",
            "international_visa",
            "travel_notification",
            "lost_luggage",
            "book_flight",
            "book_hotel",
            "car_rental",
            "translate",
        )
    )
    known_keys = {normalized(t) for rows in known.values() for t, _ in rows}
    candidates = {
        s: [
            (t, "outside")
            for t, y in source[s]
            if y in allowed and normalized(t) not in known_keys
        ]
        for s in ("train", "val", "test")
    }
    splits = clean_splits(**candidates)
    rng = np.random.default_rng(seed)
    for split, limit in (("train", 6000), ("val", 1800), ("test", 2700)):
        rows = splits[split]
        if len(rows) > limit:
            splits[split] = [
                rows[i] for i in rng.choice(len(rows), limit, replace=False)
            ]
    return splits
