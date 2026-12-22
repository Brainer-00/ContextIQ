"""Compare both live operating policies on the same new scenario suite as the V5 baseline."""

import argparse
import json
from pathlib import Path

from contextiq.v5.policy import consensus, scope_scores
from contextiq.v5.predict import input_problem
from contextiq.v5.train import write_json
from contextiq.v6.assets import CACHE
from contextiq.v6.intent import suggest, ranking
from contextiq.v6.predict import Analyzer


def summarize(rows):
    result = {}
    for mode in ("balanced", "strict", "v5"):
        known = [r for r in rows if r["expected_intent"] is not None]
        other = [r for r in rows if r["expected_intent"] is None]
        result[mode] = {
            "correct_known": sum(r[mode] == r["expected_intent"] for r in known),
            "wrong_known": sum(
                r[mode] is not None and r[mode] != r["expected_intent"] for r in known
            ),
            "reviewed_known": sum(r[mode] is None for r in known),
            "known_total": len(known),
            "unknown_rejected": sum(r[mode] is None for r in other),
            "unknown_total": len(other),
        }
    known = [r for r in rows if r["expected_emotions"] is not None]
    other = [r for r in rows if r["expected_emotions"] is None]
    result["emotion"] = {
        "known_total": len(known),
        "all_suggestions_correct": sum(
            bool(r["emotions"]) and set(r["emotions"]) <= set(r["expected_emotions"])
            for r in known
        ),
        "wrong_suggestion": sum(
            bool(set(r["emotions"]) - set(r["expected_emotions"])) for r in known
        ),
        "reviewed_known": sum(not r["emotions"] for r in known),
        "correct_reviews": sum(not r["emotions"] for r in other),
        "review_expected": len(other),
    }
    return result


def evaluate(root, base, cache):
    analyzer = Analyzer(root, cache, base)
    m = analyzer.intent
    rows = []
    cases = json.loads(
        Path(__file__).with_name("v6_cases.json").read_text(encoding="utf-8")
    )
    for text, expected, emotions, category in cases:
        e, reason = m.inspect(text, analyzer.intent_policy["scope_gate"])
        result = {
            "text": text,
            "expected_intent": expected,
            "expected_emotions": emotions,
            "category": category,
        }
        for mode, key in (("balanced", "balanced_policy"), ("strict", "policy")):
            selected, score = suggest(e, analyzer.intent_policy[key])
            result[mode] = m.labels[selected] if selected >= 0 else None
            result[mode + "_evidence"] = score
        result["candidate"] = (
            m.labels[ranking(e, analyzer.intent_policy["policy"]["blend"])[0]]
            if e and not e.get("outside")
            else None
        )
        if input_problem(text, m.encoder):
            result["v5"] = None
        else:
            x = m.encoder.encode([text])
            probs = {
                arch: model(x, training=False).numpy()
                for arch, model in m.models.items()
            }
            selected = int(
                consensus(
                    probs, m.spec["policy"], scope_scores(x, m.manifest["scope_gate"])
                )[0]
            )
            result["v5"] = m.labels[selected] if selected >= 0 else None
        emotion = analyzer.emotion.analyze(text)
        result["emotions"] = [r["label"] for r in emotion["suggested"]]
        result["emotion_scores"] = emotion["scores"]
        rows.append(result)
    report = {"summary": summarize(rows), "cases": rows}
    print(json.dumps(report["summary"], indent=2), flush=True)
    write_json(root / "challenges.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=CACHE)
    a = p.parse_args()
    evaluate(a.root, a.base, a.cache)
