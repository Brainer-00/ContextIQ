"""Exercise both complete inference pipelines using independently authored messages."""

import argparse
import json
from pathlib import Path

from training.train import write_json
from contextiq.analyzer import Analyzer
from contextiq.groups import Topics


def summarize(rows):
    report = {}
    for key in ("final",):
        known = [r for r in rows if r["intent"] is not None]
        other = [r for r in rows if r["intent"] is None]
        e = [r for r in rows if r["emotion"] is not None]
        invalid = [r for r in rows if r["emotion"] is None]
        report[key] = {
            "intent_known": len(known),
            "intent_correct": sum(r[key]["intent"] == r["intent"] for r in known),
            "intent_wrong": sum(
                r[key]["intent"] is not None and r[key]["intent"] != r["intent"]
                for r in known
            ),
            "intent_review": sum(r[key]["intent"] is None for r in known),
            "unknown_total": len(other),
            "unknown_rejected": sum(r[key]["intent"] is None for r in other),
            "emotion_known": len(e),
            "emotion_correct": sum(
                bool(r[key]["emotion"]) and set(r[key]["emotion"]) <= set(r["emotion"])
                for r in e
            ),
            "emotion_exact": sum(
                set(r[key]["emotion"]) == set(r["emotion"]) for r in e
            ),
            "emotion_wrong": sum(
                bool(set(r[key]["emotion"]) - set(r["emotion"])) for r in e
            ),
            "emotion_review": sum(not r[key]["emotion"] for r in e),
            "invalid_total": len(invalid),
            "invalid_rejected": sum(
                r[key]["intent"] is None and not r[key]["emotion"] for r in invalid
            ),
        }
    known = [r for r in rows if r["intent"] is not None]
    other = [r for r in rows if r["intent"] is None]
    report["final"]["topic_correct"] = sum(
        r["final"]["topic"] == r["expected_topic"] for r in known
    )
    report["final"]["topic_wrong"] = sum(
        r["final"]["topic"] is not None and r["final"]["topic"] != r["expected_topic"]
        for r in known
    )
    report["final"]["topic_review"] = sum(r["final"]["topic"] is None for r in known)
    report["final"]["unknown_topic_rejected"] = sum(
        r["final"]["topic"] is None for r in other
    )
    return report


def run(root):
    current = Analyzer(root)
    cases = json.loads(
        Path(__file__).with_name("v7_cases.json").read_text(encoding="utf-8")
    )
    rows = []
    topics = Topics(current.intent.labels)
    for text, intent, emotion in cases:
        row = {
            "text": text,
            "intent": intent,
            "emotion": emotion,
            "expected_topic": topics.names[
                topics.group[current.intent.labels.index(intent)]
            ]
            if intent
            else None,
        }
        for key, model in (("final", current),):
            pred = model.analyze(text)
            i = pred["intent"]
            e = pred["emotion"]
            row[key] = {
                "intent": i["suggested"],
                "candidate": i["candidate"],
                "topic": i.get("topic"),
                "emotion": [l["label"] for l in e["suggested"]],
                "intent_reason": i["reason"],
                "emotion_reason": e["reason"],
            }
        rows.append(row)
    summary = summarize(rows)
    print(json.dumps(summary, indent=2), flush=True)
    write_json(root / "system.json", {"summary": summary, "cases": rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    run(a.root)
