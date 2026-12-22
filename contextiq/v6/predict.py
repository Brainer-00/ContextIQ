"""Local V6 CLI: intent evidence and expressed emotion, no generated answers."""

import argparse
import json
from pathlib import Path

from contextiq.v5.data import digest
from .assets import CACHE
from .intent import Intent, DESCRIPTIONS, suggest, ranking
from .emotion import EmotionFamilies


class Analyzer:
    def __init__(self, root, cache=CACHE, base=None):
        root = Path(root)
        self.intent = Intent(base or root / "base", cache)
        self.intent_policy = json.loads(
            (root / "intent.json").read_text(encoding="utf-8")
        )
        expected = {
            a: self.intent.spec["models"][a]["sha256"] for a in self.intent.models
        }
        if (
            self.intent_policy["base_model_sha256"] != expected
            or self.intent_policy["labels"] != self.intent.labels
        ):
            raise ValueError("Intent policy does not match the trained models")
        if self.intent_policy["descriptions_sha256"] != digest(DESCRIPTIONS):
            raise ValueError("Intent meanings differ from the verified run")
        families = json.loads(
            (root / "families_cross_domain.json").read_text(encoding="utf-8")
        )
        self.emotion = EmotionFamilies(families, cache)

    def analyze(self, text, mode="balanced"):
        if mode not in ("balanced", "strict"):
            raise ValueError("Unknown operating mode")
        policy = (
            self.intent_policy["balanced_policy"]
            if mode == "balanced"
            else self.intent_policy["policy"]
        )
        evidence, reason = self.intent.inspect(text, self.intent_policy["scope_gate"])
        label, risk = suggest(evidence, policy)
        raw = {}
        if evidence and "raw_top" in evidence:
            for arch, i in evidence["raw_top"].items():
                score = evidence.get("raw_score", {}).get(arch)
                if score is None and i in evidence.get("ids", []):
                    score = evidence[arch][evidence["ids"].index(i)]
                raw[arch] = {"label": self.intent.labels[i], "score": score}
        candidate = None
        if evidence and not evidence.get("outside"):
            i, _ = ranking(evidence, policy["blend"])
            candidate = self.intent.labels[i]
        result = {
            "suggested": self.intent.labels[label] if label >= 0 else None,
            "reason": reason
            or (
                "Validated evidence policy passed."
                if label >= 0
                else "Needs review: insufficient combined evidence."
            ),
            "mode": mode,
            "evidence_score": risk,
            "candidate": candidate,
            "models": raw,
            "scope_score": evidence.get("scope") if evidence else None,
        }
        return {"intent": result, "emotion": self.emotion.analyze(text)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("message")
    p.add_argument("--root", type=Path, default=Path("runs/v6_seed42"))
    p.add_argument("--base", type=Path)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--mode", choices=("balanced", "strict"), default="balanced")
    a = p.parse_args()
    print(
        json.dumps(
            Analyzer(a.root, a.cache, a.base).analyze(a.message, a.mode), indent=2
        )
    )
