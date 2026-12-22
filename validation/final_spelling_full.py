from contextiq.data import CACHE
from training.data import banking, outsiders
from training.scope_data import massive, hard_negatives
from contextiq.analyzer import Analyzer
from contextiq.spelling import Spelling
from contextiq.input import shared_problem
from validation.final_spelling import accepted
from training.train import write_json
from pathlib import Path
import json
from collections import Counter


def main():
    root = Path("runs/v7_seed42")
    a = Analyzer(root)
    s = Spelling()
    policy = json.loads((root / "spelling_evaluation.json").read_text())["policy"]
    bank, labels = banking(CACHE, 42)
    outs = outsiders(CACHE, bank, 42)
    report = {}
    for name, rows in [
        ("banking", bank["test"]),
        ("clinc", outs["test"]),
        ("massive", massive()["test"]),
        ("hard", hard_negatives("test")),
    ]:
        counts = Counter(total=len(rows))
        misses = []
        for t, y in rows:
            fixed = s.correct(t)
            if fixed == t or shared_problem(t):
                continue
            counts["changed"] += 1
            e, n, reason = a.intent.inspect(t, a.policy["scope_gate"])
            orig = a.decide_intent(t, e, n, reason, "balanced")
            if orig["suggestion_level"] != "review" or orig["multiple_requests"]:
                continue
            e, n, reason = a.intent.inspect(fixed, a.policy["scope_gate"])
            new = a.decide_intent(fixed, e, n, reason, "balanced")
            if accepted(orig, new, policy["threshold"], policy["scope"]):
                counts["correct" if y == new["suggested"] else "wrong"] += 1
                if y != new["suggested"]:
                    misses.append([t, fixed, y, new["suggested"]])
        report[name] = {"counts": dict(counts), "errors": misses}
        print(name, report[name], flush=True)
    write_json(root / "spelling_full.json", report)


if __name__ == "__main__":
    main()
