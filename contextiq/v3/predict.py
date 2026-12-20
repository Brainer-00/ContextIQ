"""Offline inference from trusted, locally trained V3 artifacts."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import sklearn

from contextiq.v3.policy import decisions
from contextiq.v3.train import digest


@lru_cache(maxsize=2)
def load_run(root):
    root = Path(root)
    config = json.loads((root/"run.json").read_text(encoding="utf-8"))
    if config["version"] != 3 or config["sklearn"] != sklearn.__version__:
        raise ValueError("Use the scikit-learn version recorded in run.json.")
    required = {"features.joblib", "slp.joblib", "mlp.joblib"}
    if set(config["files"]) != required or any(digest(root/f) != sha for f, sha in config["files"].items()):
        raise ValueError("Incomplete or modified run artifacts.")
    # Joblib can execute code during loading. Only load runs you created or trust.
    feature = joblib.load(root/"features.joblib")
    models = {name: joblib.load(root/f"{name}.joblib") for name in ("slp", "mlp")}
    return config, feature, models


def analyze(message, root):
    if not isinstance(message, str) or not message.strip() or len(message) > 3000 or len(message.split()) > 64:
        raise ValueError("Enter 1–64 words and no more than 3,000 characters.")
    config, vectorizer, models = load_run(Path(root).resolve())
    vector = vectorizer.transform([message])
    names = config["labels"]
    oos = names.index("oos")
    result = {}
    for name, model in models.items():
        scores = model.predict_proba(vector)
        if not np.isfinite(scores).all():
            raise ValueError("Invalid model scores.")
        leading = int(scores.argmax())
        selected = int(decisions(scores, oos, config["models"][name]["policy"])[0])
        status = "suggested" if selected >= 0 else ("out_of_scope" if leading == oos else "review")
        if not vector.nnz:
            status, selected = "review", -1
        result[name] = {"status": status, "suggestion": names[selected] if selected >= 0 else None,
                        "raw_top3": [{"label": names[i], "score": float(scores[0,i])}
                                     for i in np.argsort(-scores[0])[:3]]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message")
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.message, args.root), indent=2))


if __name__ == "__main__":
    main()
