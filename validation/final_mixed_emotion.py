import re
import numpy as np
from pathlib import Path
from contextiq.analyzer import Analyzer
from contextiq.emotion_base import FAMILIES
from validation.v7_task_emotion import real_rows
from training.support import support_splits
from training.train import write_json


def main():
    a = Analyzer(Path("runs/v7_seed42"))
    model = a.emotion

    def names(r):
        return {x["label"] for x in r["suggested"]}

    support = support_splits()
    results = {}
    for split, seed in [("validation", 3401), ("test", 8399)]:
        rng = np.random.default_rng(seed)
        src = real_rows(split)
        pool = [
            (t.strip(" .!?"), FAMILIES[int(np.argmax(y))])
            for t, y in src
            if y.sum() == 1
            and not y[FAMILIES.index("neutral")]
            and 4 <= len(t.split()) <= 14
            and not re.search(r"[.!?;]|\bbut\b", t, re.I)
        ]
        neutral = [
            t.strip(" .!?")
            for t, l in support[split]
            if l == 1
            and 4 <= len(t.split()) <= 14
            and not re.search(r"[.!?;]|\bbut\b", t, re.I)
        ]
        rows = []
        for i in range(160):
            t, y = pool[int(rng.integers(len(pool)))]
            if i < 80:
                while True:
                    s, v = pool[int(rng.integers(len(pool)))]
                    if y != v:
                        break
                truth = {y, v}
            else:
                s = neutral[int(rng.integers(len(neutral)))]
                truth = {y}
            whole = t + " but " + s + "."
            r = model._analyze(whole, task_scope=False)
            before = names(r)
            left = model._analyze(t)
            right = model._analyze(s)
            rows.append(
                (
                    truth,
                    before,
                    left,
                    right,
                    {x["label"]: x["score"] for x in r["scores"]},
                )
            )

        def evaluate(threshold, whole_min):
            correct = wrong = full = 0
            extras_correct = extras_wrong = 0
            for truth, before, left, right, whole in rows:
                p = before.copy()
                l = names(left) - {"neutral"}
                r = names(right) - {"neutral"}
                if len(l) == len(r) == 1 and l != r and p & (l | r) and p <= (l | r):
                    extra = (l | r) - p
                    for e in extra:
                        score = max(
                            (
                                d["score"]
                                for d in left["scores"] + right["scores"]
                                if d["label"] == e
                            ),
                            default=0,
                        )
                        if score >= threshold and whole[e] >= whole_min:
                            p.add(e)
                            if e in truth:
                                extras_correct += 1
                            else:
                                extras_wrong += 1
                correct += len(p & truth)
                wrong += len(p - truth)
                full += p == truth
            return dict(
                correct=correct,
                wrong=wrong,
                full=full,
                extras_correct=extras_correct,
                extras_wrong=extras_wrong,
            )

        if split == "validation":
            options = []
            for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
                for w in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4):
                    r = evaluate(t, w)
                    if r["extras_correct"] >= 5 and r["extras_wrong"] == 0:
                        options.append((r["extras_correct"], t, w))
            best = max(options, default=(0, 1.01, 1.01))
            policy = dict(threshold=best[1], whole_min=best[2])
            print(policy, flush=True)
        results[split] = dict(
            baseline=evaluate(1.01, 1.01), candidate=evaluate(**policy)
        )
        print(split, results[split], flush=True)
    write_json(
        Path("runs/v7_seed42/mixed_emotion.json"), dict(policy=policy, results=results)
    )


if __name__ == "__main__":
    main()
