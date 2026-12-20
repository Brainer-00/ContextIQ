"""Optional, validation-selected banking scope filter and review configuration."""
import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path

TOKEN_PATTERN = r"(?u)\b\w+\b"
POLICY_FILE = "intent_policy.json"


def features(message):
    words = re.findall(TOKEN_PATTERN, message.lower())
    return tuple(sorted(set(words) | {" ".join(pair) for pair in zip(words, words[1:])}))


def domain_score(message, gate):
    logit = gate["intercept"] + sum(gate["weights"].get(term, 0.0) for term in features(message))
    return 1 / (1 + math.exp(-logit)) if logit >= 0 else math.exp(logit) / (1 + math.exp(logit))


def policy_signature(root):
    files = [root / "settings.json", root / "intent" / "labels.json"]
    files.extend(root / "intent" / arch / "model.keras" for arch in ("cnn", "bilstm"))
    project = Path(__file__).resolve().parent
    hashes = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    for name in ("policy.py", "predict.py", "data.py"):
        hashes[name] = hashlib.sha256((project / name).read_bytes()).hexdigest()
    return hashes


@lru_cache(maxsize=4)
def load_policy(root):
    root = Path(root)
    path = root / POLICY_FILE
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["signature"] != policy_signature(root):
        raise ValueError("Banking scope policy is outdated. Re-run validation.calibrate.")
    rules = data["rules"]
    if rules["mode"] not in ("consensus", "cnn_primary"):
        raise ValueError("Invalid scope policy mode.")
    for key in ("score", "margin", "domain"):
        if not isinstance(rules[key], (int, float)) or not 0 <= rules[key] <= 1:
            raise ValueError("Invalid scope policy threshold.")
    gate = data["gate"]
    if not math.isfinite(gate["intercept"]) or not isinstance(gate["weights"], dict) or not gate["weights"]:
        raise ValueError("Invalid scope filter.")
    if not all(isinstance(k, str) and math.isfinite(v) for k, v in gate["weights"].items()):
        raise ValueError("Invalid scope filter coefficients.")
    return data
