"""Calibrate conflict detection on validation-only paired requests and affect suffixes."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from contextiq.data import CACHE as V5_CACHE
from training.data import banking
from training.train import write_json
from contextiq.assets import CACHE
from contextiq.intent import RetrievedIntent, rank
from contextiq.clauses import segments, conflict, rescue


def data(split, seed):
    bank, labels = banking(V5_CACHE, 42)
    rng = np.random.default_rng(seed)
    originals = []
    for label in labels:
        rows = [t for t, y in bank[split] if y == label and len(t.split()) <= 20]
        originals.append((rows[int(rng.integers(len(rows)))], label))
    suffixes = (
        "I am very distressed about this.",
        "I'm feeling particularly nervous today.",
        "This is upsetting me.",
        "I am tremendously frustrated.",
        "I would appreciate any help.",
        "I feel unhappy about what happened.",
    )
    cases = []
    for i, (t, l) in enumerate(originals):
        cases.append(
            (t.rstrip(".!?") + ". " + suffixes[i % len(suffixes)], l, "affect")
        )
        other = originals[(i + 38) % len(originals)]
        cases.append((t.rstrip(".!?") + ". Also, " + other[0], None, "multi"))
    return cases


def record(model, policy, text):
    e, near, _ = model.inspect(text, policy["scope_gate"])
    candidate, score = rank(e, near, policy["ranker"])
    p = policy["policies"]["balanced"]
    selected = (
        candidate
        if score is not None and score >= p["threshold"] and p["target_met"]
        else -1
    )
    return {
        "candidate": candidate,
        "score": score,
        "selected": selected,
        "scope": e.get("scope", 0) if e else 0,
    }


def run(root):
    intent = json.loads((root / "intent.json").read_text(encoding="utf-8"))
    model = RetrievedIntent(
        root / "base", CACHE, root / "intent_examples.npz", intent["index_sha256"]
    )

    def collect(split, seed):
        rows = []
        for t, l, group in data(split, seed):
            whole = record(model, intent, t)
            parts = [record(model, intent, p) for p in segments(t)]
            rows.append(
                {
                    "text": t,
                    "truth": model.labels.index(l) if l is not None else -1,
                    "group": group,
                    "whole": whole,
                    "parts": parts,
                }
            )
        return rows

    val = collect("val", 228)
    options = []
    for s, t in product(
        (0.10, 0.25, 0.4, 0.55, 0.7, 0.85), (0.10, 0.25, 0.4, 0.55, 0.7, 0.85)
    ):
        p = {"scope": s, "score": t}
        multi = [r for r in val if r["truth"] < 0]
        single = [r for r in val if r["truth"] >= 0]
        rejected = sum(conflict(r["parts"], p) for r in multi)
        false = sum(conflict(r["parts"], p) for r in single)
        if false <= 2:
            options.append((rejected, -false, s, t))
    best = max(options)
    policy = {"scope": best[2], "score": best[3]}

    def evaluate(rows, use_rescue):
        report = {}
        for group in ("affect", "multi"):
            subset = [r for r in rows if r["group"] == group]
            current = []
            for r in subset:
                selected = r["whole"]["selected"]
                if conflict(r["parts"], policy):
                    selected = -1
                elif selected < 0 and use_rescue:
                    selected = rescue(r["parts"], r["whole"]["candidate"], policy)
                current.append(selected)
            report[group] = {
                "total": len(subset),
                "correct": sum(p == r["truth"] for p, r in zip(current, subset)),
                "wrong_accepted": sum(
                    p >= 0 and p != r["truth"] for p, r in zip(current, subset)
                ),
                "review": sum(p < 0 for p in current),
                "baseline_correct": sum(
                    r["whole"]["selected"] == r["truth"] for r in subset
                ),
                "baseline_wrong": sum(
                    r["whole"]["selected"] >= 0 and r["whole"]["selected"] != r["truth"]
                    for r in subset
                ),
            }
        return report

    guarded = evaluate(val, False)
    rescued = evaluate(val, True)
    use_rescue = rescued["affect"]["correct"] > guarded["affect"]["correct"] and all(
        rescued[k]["wrong_accepted"] <= guarded[k]["wrong_accepted"] for k in rescued
    )
    policy.update(use_rescue=use_rescue, validation=rescued if use_rescue else guarded)
    print("Policy", policy, flush=True)
    test = collect("test", 943)
    policy["test"] = evaluate(test, use_rescue)
    print("Test", policy["test"], flush=True)
    write_json(root / "clauses.json", policy)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    run(a.root)
