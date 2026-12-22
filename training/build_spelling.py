from collections import Counter
import json
from contextiq.data import CACHE
from training.data import banking, outsiders
from training.scope_data import massive
from contextiq.spelling import WORDS, VOCABULARY
from training.emotion_data import fetch_train
from training.dialogue import CACHE as EMOTION_CACHE


def main():
    bank, _ = banking(CACHE, 42)
    other = outsiders(CACHE, bank, 42)
    texts = [t for t, _ in bank["train"] + other["train"] + massive()["train"]]
    # Other-domain training vocabulary protects legitimate non-banking words.
    texts += [
        row.split("\t")[0]
        for row in fetch_train("go-train.tsv", EMOTION_CACHE)
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    counts = Counter(w.lower() for text in texts for w in WORDS.findall(text))
    VOCABULARY.write_text(
        json.dumps(
            {w: n for w, n in sorted(counts.items()) if n >= 2}, separators=(",", ":")
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(len(counts), len(VOCABULARY.read_bytes()))


if __name__ == "__main__":
    main()
