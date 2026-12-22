"""Additional outside-scope data with disjoint synthetic entity splits."""

import json
import numpy as np
from contextiq.data import normalized
from contextiq.assets import CACHE, fetch

# These corpora describe non-banking services, not bank support labels.
# Each entity split is distinct. Templates are not a test-case lookup.
CONTEXTS = {
    "membership": (
        (
            "gym membership",
            "employee access",
            "university dining",
            "warehouse club",
            "sports club",
            "library membership",
        ),
        ("museum membership", "residential parking", "community centre"),
        ("aquarium membership", "ski resort pass", "theatre subscription"),
        (
            "My {x} card has expired. How do I renew it?",
            "I misplaced my {x} ID card. Who issues replacements?",
            "Can I activate the new {x} card online?",
            "The scanner rejected my {x} card.",
            "Where is my replacement {x} card?",
        ),
    ),
    "account": (
        (
            "school learning portal",
            "video streaming service",
            "email service",
            "online gaming platform",
            "work scheduling portal",
            "photo sharing site",
        ),
        ("hospital appointment portal", "online course platform", "sports club app"),
        ("municipal waste portal", "language learning platform", "music subscription"),
        (
            "I forgot my password for the {x}.",
            "How do I change my profile address on the {x}?",
            "Please close my {x} account.",
            "The {x} account is locked after the wrong code.",
            "Why is the {x} asking for verification?",
        ),
    ),
    "transfer": (
        (
            "photos between devices",
            "files between computers",
            "contacts between mobile phones",
            "ownership of a used vehicle",
            "school registration",
            "my mobile number to another carrier",
        ),
        (
            "recordings to another drive",
            "documents to my new tablet",
            "a conference registration",
        ),
        (
            "a podcast archive to a server",
            "my medical records to a clinic",
            "a cinema reservation",
        ),
        (
            "How can I transfer {x}?",
            "The transfer of {x} failed.",
            "The transfer of {x} is pending.",
            "I need to cancel the transfer of {x}.",
            "How long does transferring {x} take?",
        ),
    ),
    "refund": (
        (
            "concert promoter",
            "online clothing shop",
            "rail operator",
            "hotel booking website",
            "airline",
            "food delivery company",
        ),
        ("furniture retailer", "theatre company", "parcel courier"),
        ("festival organiser", "car hire company", "museum ticket office"),
        (
            "The {x} sent the wrong item; I want their help with a refund.",
            "The {x} has not issued my promised refund.",
            "How do I ask the {x} to refund a cancelled reservation?",
            "The {x} rejected my refund request.",
            "The {x} charged me twice for their booking. Contact their help desk.",
        ),
    ),
    "deliveries": (
        (
            "washing machine",
            "office chair",
            "textbook",
            "new bicycle",
            "coffee maker",
            "birthday parcel",
        ),
        ("replacement glasses", "pair of boots", "computer monitor"),
        ("garden furniture", "new guitar", "printer cartridge"),
        (
            "When will my {x} arrive?",
            "My {x} was not delivered. Track the parcel.",
            "Please update the shipping address for my {x}.",
            "Can I cancel the delivery of my {x}?",
            "I want to exchange my faulty {x}.",
        ),
    ),
    "access": (
        (
            "smart television parental lock",
            "luggage combination lock",
            "office door keypad",
            "garage alarm",
            "home security system",
            "tablet screen lock",
        ),
        ("hotel room safe", "school locker", "bicycle lock"),
        ("building intercom", "toolbox lock", "digital thermostat"),
        (
            "How can I change the PIN on my {x}?",
            "My {x} code is blocked after three tries.",
            "I forgot the passcode for my {x}.",
            "The {x} refuses my access code.",
            "Help me unlock my {x}.",
        ),
    ),
    "finance": (
        (
            "mortgage interest rates",
            "pension contributions",
            "insurance premiums",
            "tax deductions",
            "credit score",
            "stock market investing",
        ),
        ("business tax relief", "annual pension statements", "car insurance coverage"),
        ("rental property taxation", "dividend tax rules", "student loan repayment"),
        (
            "Explain the rules for {x}.",
            "I need independent advice about {x}.",
            "How are {x} calculated?",
            "Where can I read about {x}?",
            "Can you give me a general explanation of {x}?",
        ),
    ),
}


def hard_negatives(split):
    i = ("train", "val", "test").index(split)
    return [
        (template.format(x=value), "outside")
        for spec in CONTEXTS.values()
        for value in spec[i]
        for template in spec[-1]
    ]


def massive(cache=CACHE, seed=42):
    import pyarrow.parquet as pq

    rng = np.random.default_rng(seed)
    result = {}
    seen = set()
    for split, source, limit in (
        ("test", "test", 900),
        ("val", "validation", 600),
        ("train", "train", 2400),
    ):
        table = pq.read_table(fetch(f"massive-{source}.parquet", cache))
        metadata = json.loads(table.schema.metadata[b"huggingface"])
        names = metadata["info"]["features"]["intent"]["names"]
        allowed = {
            i
            for i, n in enumerate(names)
            if n.startswith(
                (
                    "transport_",
                    "cooking_",
                    "iot_",
                    "music_",
                    "audio_",
                    "play_",
                    "alarm_",
                    "weather_",
                    "email_",
                    "takeaway_",
                    "recommendation_",
                )
            )
        }
        rows = {}
        for text, tag in zip(table["utt"].to_pylist(), table["intent"].to_pylist()):
            key = normalized(text)
            if tag in allowed and key and key not in seen:
                rows.setdefault(key, text)
        seen.update(rows)
        choices = list(rows.values())
        indices = rng.choice(len(choices), min(limit, len(choices)), replace=False)
        result[split] = [(choices[i], "outside") for i in indices]
    return result
