"""Select a spelling-recovery gate on held-out validation; test once on new mutations."""

import argparse
from pathlib import Path
from collections import Counter
import numpy as np

from contextiq.data import CACHE
from training.data import banking, outsiders
from training.scope_data import massive
from contextiq.analyzer import Analyzer
from contextiq.spelling import Spelling, WORDS
from training.train import write_json


def corrupt(text, rng):
    words = [
        m
        for m in WORDS.finditer(text)
        if len(m.group()) >= 4 and not m.group().isupper()
    ]
    if not words:
        return text
    count = min(len(words), int(rng.integers(1, 4)))
    chosen = rng.choice(len(words), count, replace=False)
    for i in sorted(chosen, reverse=True):
        m = words[i]
        w = m.group()
        j = int(rng.integers(1, len(w) - 1))
        if rng.random() < 0.5:
            w = w[:j] + w[j + 1 :]
        else:
            w = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
        text = text[: m.start()] + w + text[m.end() :]
    return text


from contextiq.spelling import accept_recovery as accepted


def run(root):
    a = Analyzer(root)
    spelling = Spelling()
    bank, labels = banking(CACHE, 42)
    outside = outsiders(CACHE, bank, 42)
    results = {}
    for split, seed in [("val", 619), ("test", 1953)]:
        rng = np.random.default_rng(seed)
        data = []
        for label in labels:
            rows = [
                t for t, y in bank[split] if y == label and 4 <= len(t.split()) <= 25
            ]
            for idx in rng.choice(len(rows), min(2, len(rows)), replace=False):
                t = rows[idx]
                data += [(corrupt(t, rng), label, "typo"), (t, label, "clean")]
        pool = outside[split] + massive()[split]
        for i in rng.choice(len(pool), 120, replace=False):
            t = pool[i][0]
            data.append((corrupt(t, rng), None, "unknown"))
        records = []
        for i, (text, label, group) in enumerate(data):
            # Keep only messages which could actually be changed; unchanged examples
            # keep baseline outcomes in the denominator.
            fixed = spelling.correct(text)
            e, n, reason = a.intent.inspect(text, a.policy["scope_gate"])
            orig = a.decide_intent(text, e, n, reason, "balanced")
            new = None
            if (
                fixed != text
                and orig["suggestion_level"] == "review"
                and not orig["multiple_requests"]
            ):
                e, n, reason = a.intent.inspect(fixed, a.policy["scope_gate"])
                new = a.decide_intent(fixed, e, n, reason, "balanced")
            records.append((text, label, group, orig, new))
            if i % 100 == 0:
                print(split, i, len(data), flush=True)

        def evaluate(t, s):
            summary = {}
            for _, label, group, orig, new in records:
                counts = summary.setdefault(group, Counter())
                counts["total"] += 1
                pred = orig["suggested"]
                if pred is not None:
                    counts[
                        "baseline_correct" if pred == label else "baseline_wrong"
                    ] += 1
                if new and accepted(orig, new, t, s):
                    pred = new["suggested"]
                    counts["rescued_correct" if pred == label else "rescued_wrong"] += 1
                if pred is not None:
                    counts["correct" if pred == label else "wrong"] += 1
                else:
                    counts["review"] += 1
            return {k: dict(v) for k, v in summary.items()}

        if split == "val":
            options = []
            for t in (0.9, 0.95, 0.97, 0.98, 0.99, 0.995):
                for s in (0.8, 0.9, 0.95, 0.98, 0.99):
                    r = evaluate(t, s)
                    if not any(v.get("rescued_wrong", 0) for v in r.values()):
                        options.append((r["typo"].get("rescued_correct", 0), t, s))
            best = max(options, default=(0, 1.01, 1.01))
            policy = {"threshold": best[1], "scope": best[2]}
            print("policy", policy, flush=True)
        results[split] = evaluate(policy["threshold"], policy["scope"])
        print(split, results[split], flush=True)
    write_json(
        root / "spelling_evaluation.json", {"policy": policy, "results": results}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/v7_seed42"))
    run(p.parse_args().root)
