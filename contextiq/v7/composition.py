"""Only rescue a full-message abstention using one strongly supported clause emotion."""

from .clauses import segments


def clause_candidate(model, text, whole):
    if whole["suggested"]:
        return None
    parts = segments(text)
    if len(parts) < 2 or len(parts) > 6:
        return None
    items = {}
    for part in parts:
        # Long clauses are not isolated, explicit emotional expressions.
        if len(part.split()) > 12:
            continue
        result = model.analyze(part, task_scope=False)
        for row in result["suggested"]:
            if row["label"] == "neutral":
                continue
            score = next(
                s["score"] for s in result["scores"] if s["label"] == row["label"]
            )
            if row["label"] not in items or score > items[row["label"]]["score"]:
                items[row["label"]] = {**row, "score": score, "clause": part}
    return next(iter(items.values())) if len(items) == 1 else None


def compose_emotion(model, text, whole, policy):
    if not policy["enabled"]:
        return whole
    entry = clause_candidate(model, text, whole)
    if entry and entry["score"] >= policy["threshold"]:
        return {
            **whole,
            "suggested": [{"label": entry["label"], "display": entry["display"]}],
            "reason": "An independently analyzed clause meets the emotion evidence threshold.",
            "clause_evidence": [entry],
        }
    return whole
