"""Conservative text splitting and a validation-selected conflict policy."""

import re

BOUNDARY = re.compile(
    r"(?<=[.!?])\s+|;\s*|,\s+(?=I\s+(?:am|feel|was|can't|need|want|would))|"
    r"\s+(?:and\s+also\b|and\s+(?=I\s+(?:need|want|would\s+like|forgot|have\s+to)|can\s+you|could\s+you))\s*",
    re.IGNORECASE,
)


def segments(text):
    result = []
    for piece in BOUNDARY.split(text):
        piece = re.sub(r"^\s*also\s*[,;:]?\s*", "", piece, flags=re.IGNORECASE).strip(
            " ,;"
        )
        if len(piece.split()) >= 2:
            result.append(piece)
    return result[:8]


def plausible(part, policy):
    return (
        part["candidate"] >= 0
        and part["scope"] >= policy["scope"]
        and part["score"] is not None
        and part["score"] >= policy["score"]
    )


def conflict(parts, policy):
    return len({p["candidate"] for p in parts if plausible(p, policy)}) > 1


def rescue(parts, whole, policy):
    if conflict(parts, policy) or whole < 0:
        return -1
    accepted = {p["selected"] for p in parts if p["selected"] >= 0}
    plausible_topics = {p["candidate"] for p in parts if plausible(p, policy)}
    if accepted == {whole} and plausible_topics <= {whole}:
        return whole
    return -1
