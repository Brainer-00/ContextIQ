"""Dataset preparation and reproducible, disjoint splits."""

import csv
import hashlib
import json
import re
import unicodedata
import numpy as np
from sklearn.model_selection import train_test_split
from contextiq.data import fetch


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
