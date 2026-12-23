"""Smoke-test the dashboard examples and previously reported edge cases."""

import argparse
import json
from pathlib import Path

from contextiq.analyzer import Analyzer

EXAMPLES = Path(__file__).resolve().parents[1] / "ui/static/examples.json"

# Expected outputs for deliberately selected demonstrations, not a test dataset.
EXPECTED = {
    "Declined payment": (
        ("exact", "declined_card_payment", "fear"),
        ("exact", "declined_card_payment", "fear"),
    ),
    "Missing transfer": (
        ("exact", "transfer_not_received_by_recipient", "fear"),
        ("topic", "Bank transfers", None),
    ),
    "ATM problem": (
        ("topic", "Cash withdrawals", "anger"),
        ("topic", "Cash withdrawals", "anger"),
    ),
    "Missing refund": (
        ("exact", "Refund_not_showing_up", "anger"),
        ("exact", "Refund_not_showing_up", "anger"),
    ),
    "Change PIN": (
        ("exact", "change_pin", None),
        ("exact", "change_pin", None),
    ),
    "Outside banking": (
        ("review", None, "sadness"),
        ("review", None, "sadness"),
    ),
}


def observed(result):
    intent, emotion = result["intent"], result["emotion"]
    level = intent["suggestion_level"]
    target = intent["suggested"] if level == "exact" else intent["topic"]
    labels = tuple(item["label"] for item in emotion["suggested"])
    return level, target, labels


def verify(model, text, mode, expected):
    level, target, emotion = expected
    expected = level, target, (emotion,) if emotion else ()
    actual = observed(model.analyze(text, mode))
    if actual != expected:
        raise AssertionError(f"{mode}: {text!r}: expected {expected}, got {actual}")
    print(f"{mode}: {text!r} -> {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/v7_seed42"))
    args = parser.parse_args()
    model = Analyzer(args.root)
    examples = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    if len(examples) != len(EXPECTED) or {e["title"] for e in examples} != set(
        EXPECTED
    ):
        raise ValueError("Dashboard examples and smoke-test cases differ")
    for example in examples:
        for mode, expected in zip(("balanced", "strict"), EXPECTED[example["title"]]):
            verify(model, example["message"], mode, expected)

    # A resolved refund is not a supported missing-refund request.
    for mode in ("balanced", "strict"):
        verify(
            model,
            "Thank you, my refund finally arrived!",
            mode,
            ("review", None, "joy"),
        )
    verify(
        model,
        "my transfer failed, what should i do?",
        "balanced",
        ("exact", "failed_transfer", None),
    )
    verify(
        model,
        "My card payment was declined and I am worried.",
        "strict",
        ("exact", "declined_card_payment", None),
    )
    print("16 dashboard and regression checks passed.")


if __name__ == "__main__":
    main()
