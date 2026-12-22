"""Local classifier with exact intent, independently calibrated topic, and emotion."""

import argparse
import json
from pathlib import Path

from contextiq.data import digest
from contextiq.assets import CACHE, ASSETS
from contextiq.intent_base import DESCRIPTIONS, suggest, ranking
from .emotion import SupportEmotion
from .intent import RetrievedIntent, rank
from .input import shared_problem
from .clauses import segments, conflict, rescue
from .groups import Topics
from .spelling import Spelling, accept_recovery


def read(root, name):
    return json.loads((root / name).read_text(encoding="utf-8"))


class Analyzer:
    def __init__(self, root, cache=CACHE):
        root = Path(root)
        self.prior = read(root, "prior_intent.json")
        self.policy = read(root, "intent.json")
        self.clause_policy = read(root, "clauses.json")
        self.spelling = Spelling()
        self.intent = RetrievedIntent(
            root / "base",
            cache,
            root / "intent_examples.npz",
            self.policy["index_sha256"],
        )
        model_sha = {
            a: self.intent.spec["models"][a]["sha256"] for a in self.intent.models
        }
        for p in (self.prior, self.policy):
            if (
                p["base_model_sha256"] != model_sha
                or p["labels"] != self.intent.labels
                or p["descriptions_sha256"] != digest(DESCRIPTIONS)
            ):
                raise ValueError(
                    "Intent policy does not match saved weights and label descriptions"
                )
        if (
            self.policy["nli_sha256"]
            != {k: ASSETS[k][1] for k in ("nli.onnx", "nli_tokenizer.json")}
            or self.policy["scope_gate"] != self.prior["scope_gate"]
        ):
            raise ValueError("Intent verifier or scope policy mismatch")
        self.topics = Topics(self.intent.labels, read(root, "topics.json"))
        self.emotion = SupportEmotion(
            read(root, "emotion_final.json"),
            root / "emotion_weights.npz",
            root / "neutral_weights.npz",
            cache,
            strict_policy=read(root, "emotion.json"),
            task_policy=read(root, "task_emotion.json"),
            task_path=root / "task_emotion_weights.npz",
        )

    def intent_prediction(self, e, near, mode):
        if not e or e.get("outside"):
            return -1, -1, None
        if mode == "strict":
            selected, score = suggest(e, self.prior["policy"])
            candidate = ranking(e, self.prior["policy"]["blend"])[0]
            return selected, candidate, score
        candidate, score = rank(e, near, self.policy["ranker"])
        p = self.policy["policies"]["balanced"]
        selected = candidate if p["target_met"] and score >= p["threshold"] else -1
        return selected, candidate, score

    def inspect_clause(self, clause):
        e, near, _ = self.intent.inspect(clause, self.policy["scope_gate"])
        selected, candidate, score = self.intent_prediction(e, near, "balanced")
        return {
            "selected": selected,
            "candidate": candidate,
            "score": score,
            "scope": e.get("scope", 0) if e else 0,
        }

    def decide_intent(self, text, e, near, reason, mode):
        selected, candidate, score = self.intent_prediction(e, near, mode)
        topic = -1
        topic_score = None
        parts = segments(text)
        multi = False
        rescued = False
        if e and not e.get("outside") and len(parts) > 1:
            records = [self.inspect_clause(p) for p in parts]
            multi = conflict(records, self.clause_policy)
            if multi:
                selected = -1
                reason = "Multiple possible banking requests; split the message."
            elif (
                selected < 0 and mode == "balanced" and self.clause_policy["use_rescue"]
            ):
                selected = rescue(records, candidate, self.clause_policy)
                rescued = selected >= 0
        if selected >= 0:
            topic = int(self.topics.group[selected])
            if not multi:
                reason = (
                    "A matching independent request meets the evidence threshold."
                    if rescued
                    else "Validated exact-intent evidence passed."
                )
        elif e and not e.get("outside") and not multi:
            probs = e["probabilities"]
            f = self.topics.features(
                probs["mlp"], probs["cnn"], near, e["scope"], e["domain"]
            )
            topic, topic_score = self.topics.decide(f, mode)
            if topic >= 0:
                reason = (
                    "Broader banking topic supported; specific intent needs review."
                )
        raw = {}
        if e:
            for arch, i in e.get("raw_top", {}).items():
                raw[arch] = {
                    "label": self.intent.labels[i],
                    "score": e.get("raw_score", {}).get(arch),
                }
        scope = e.get("scope") if e else None
        return {
            "suggested": self.intent.labels[selected] if selected >= 0 else None,
            "candidate": self.intent.labels[candidate] if candidate >= 0 else None,
            "topic": self.topics.names[topic] if topic >= 0 else None,
            "suggestion_level": "exact"
            if selected >= 0
            else "topic"
            if topic >= 0
            else "review",
            "reason": reason or "Needs review: insufficient combined evidence.",
            "mode": mode,
            "evidence_score": score,
            "topic_score": topic_score,
            "scope_score": scope,
            "models": raw,
            "multiple_requests": multi,
        }

    def analyze(self, text, mode="balanced"):
        if mode not in ("balanced", "strict"):
            raise ValueError("Unknown operating mode")
        rejected = shared_problem(text)
        if rejected:
            return {
                "intent": {
                    "suggested": None,
                    "candidate": None,
                    "topic": None,
                    "suggestion_level": "review",
                    "reason": rejected,
                    "models": {},
                    "scope_score": None,
                    "evidence_score": None,
                    "topic_score": None,
                    "mode": mode,
                    "multiple_requests": False,
                },
                "emotion": {
                    "suggested": [],
                    "scores": [],
                    "fine_scores": [],
                    "reason": rejected,
                },
            }
        e, near, reason = self.intent.inspect(text, self.policy["scope_gate"])
        intent = self.decide_intent(text, e, near, reason, mode)
        if (
            mode == "balanced"
            and intent["suggestion_level"] == "review"
            and not intent["multiple_requests"]
        ):
            corrected = self.spelling.correct(text)
            if corrected != text:
                ce, cn, cr = self.intent.inspect(corrected, self.policy["scope_gate"])
                recovery = self.decide_intent(corrected, ce, cn, cr, mode)
                if accept_recovery(intent, recovery):
                    intent = recovery | {
                        "normalized_text": corrected,
                        "reason": "Exact intent supported after conservative spelling recovery.",
                    }
        task_scope = intent["scope_score"] is not None and intent["scope_score"] >= 0.8
        emotion = self.emotion.analyze(text, task_scope=task_scope, mode=mode)
        return {"intent": intent, "emotion": emotion}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("message")
    p.add_argument("--root", type=Path, default=Path("runs/v7_seed42"))
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--mode", choices=("balanced", "strict"), default="balanced")
    args = p.parse_args()
    print(
        json.dumps(
            Analyzer(args.root, args.cache).analyze(args.message, args.mode),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
