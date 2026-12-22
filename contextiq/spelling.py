"""Conservative edit-distance recovery using training vocabulary counts."""

import json
import re
from pathlib import Path
from string import ascii_lowercase

from .data import digest

WORDS = re.compile(r"\b[a-zA-Z]{3,24}\b")
VOCABULARY = Path(__file__).with_name("spelling.json")
VOCABULARY_SHA256 = "e281a3ec8a04f5f317a4880316344d81a4f46be72ff36a3d6194a4901818e243"


class Spelling:
    def __init__(self, path=VOCABULARY):
        if digest(path) != VOCABULARY_SHA256:
            raise ValueError("Spelling vocabulary checksum mismatch")
        self.counts = json.loads(path.read_text(encoding="utf-8"))

    def candidate(self, word):
        w = word.lower()
        if w in self.counts or word.isupper():
            return word
        left_right = [(w[:i], w[i:]) for i in range(len(w) + 1)]
        edits = {a + b[1:] for a, b in left_right if b}
        edits.update(a + b[1] + b[0] + b[2:] for a, b in left_right if len(b) > 1)
        edits.update(a + c + b for a, b in left_right for c in ascii_lowercase)
        edits.update(a + c + b[1:] for a, b in left_right if b for c in ascii_lowercase)
        ranked = sorted(
            ((self.counts.get(e, 0), e) for e in edits if e in self.counts),
            reverse=True,
        )
        if not ranked or ranked[0][0] < 10:
            return word
        if len(ranked) > 1 and ranked[0][0] < 5 * ranked[1][0]:
            return word
        corrected = ranked[0][1]
        return corrected.capitalize() if word[0].isupper() else corrected

    def correct(self, text):
        replacements = []

        def replace(match):
            word = match.group()
            corrected = self.candidate(word)
            if word != corrected:
                replacements.append((word, corrected))
            return corrected

        corrected = WORDS.sub(replace, text)
        return corrected if 0 < len(replacements) <= 3 else text


def accept_recovery(original, repaired, threshold=0.90, scope=0.80):
    if (
        original["suggestion_level"] != "review"
        or original["multiple_requests"]
        or repaired["multiple_requests"]
    ):
        return False
    label = repaired["suggested"]
    if (
        label is None
        or repaired["evidence_score"] < threshold
        or repaired["scope_score"] < scope
    ):
        return False
    return all(
        repaired["models"].get(a, {}).get("label") == label for a in ("mlp", "cnn")
    )
