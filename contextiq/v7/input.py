"""Shared validation and conservative clause detection for independent requests."""

import re
import unicodedata
from functools import lru_cache


@lru_cache(maxsize=1)
def identifier():
    from langid.langid import LanguageIdentifier, model

    # Use normalized probabilities; the original raw log likelihoods are not comparable.
    return LanguageIdentifier.from_modelstring(model, norm_probs=True)


def shared_problem(text, encoder):
    if not isinstance(text, str) or not text.strip():
        return "Enter a text message."
    if len(text) > 4000:
        return "Message is too long."
    if any(
        unicodedata.category(c) in ("Cc", "Cf", "Cs") and c not in "\t\r\n"
        for c in text
    ):
        return "Message contains unsupported control characters."
    # Only reject a confident non-English detection on a sufficiently long text.
    # Very short or mixed-language messages are not reliably language-identifiable.
    words = re.findall(r"[^\W\d_]+", text, re.UNICODE)
    if len(words) >= 6:
        language, score = identifier().classify(text)
        if language != "en" and score >= 0.995:
            return "Message is not confidently English."
    return None
