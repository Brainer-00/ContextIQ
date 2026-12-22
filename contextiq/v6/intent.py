"""Semantic evidence over the two independently trained intent architectures."""

import json
from pathlib import Path
import numpy as np

from contextiq.v5.data import CACHE as V5_CACHE, SOURCES, digest
from contextiq.v5.encoder import Encoder
from contextiq.v5.policy import checked, pooled, scope_scores
from contextiq.v5.predict import input_problem
from .assets import CACHE
from .onnx_model import OnnxClassifier, softmax

DESCRIPTIONS = Path(__file__).with_name("intents.json")
DOMAIN = "The message concerns a bank account, bank payment card, transfer of money through a bank, or banking service."
ARCHITECTURES = ("mlp", "cnn")


class Intent:
    def __init__(self, base, cache=CACHE, v5_cache=V5_CACHE):
        import keras

        base = Path(base)
        run = json.loads((base / "run.json").read_text(encoding="utf-8"))
        if run["version"] != 5 or any(
            run["source_sha256"].get(key) != SOURCES[key][1]
            for key in (
                "encoder.onnx",
                "tokenizer.json",
                "bank_train.csv",
                "bank_test.csv",
            )
        ):
            raise ValueError("V5 intent weights are required")
        self.manifest = run
        self.spec = run["tasks"]["intent"]
        self.labels = self.spec["labels"]
        meanings = json.loads(DESCRIPTIONS.read_text(encoding="utf-8"))
        if (
            len(self.labels) != 77
            or set(meanings) != set(self.labels)
            or self.labels != run["manifest"]["tasks"]["intent"]["labels"]
        ):
            raise ValueError("Intent descriptions differ from trained labels")
        self.descriptions = [meanings[label] for label in self.labels]
        self.encoder = Encoder(v5_cache)
        self.prototype = pooled(self.encoder.encode(self.descriptions))
        self.verifier = OnnxClassifier("nli", cache)
        self.models = {}
        for arch in ARCHITECTURES:
            path = base / f"intent_{arch}.keras"
            if digest(path) != self.spec["models"][arch]["sha256"]:
                raise ValueError(f"Model checksum mismatch: {arch}")
            model = keras.models.load_model(path, compile=False)
            if model.output_shape[-1] != len(self.labels):
                raise ValueError("Intent model label count mismatch")
            self.models[arch] = model

    def evidence(self, text, a, b, cosine, scope):
        a, b = checked(a[None, :])[0], checked(b[None, :])[0]
        mean = (a + b) / 2
        ids = list(
            dict.fromkeys(
                [
                    *mean.argsort()[-4:][::-1],
                    int(a.argmax()),
                    int(b.argmax()),
                    *cosine.argsort()[-2:][::-1],
                ]
            )
        )
        # Only compare a bounded set selected by the trained heads and semantic similarity.
        pairs = [(text, self.descriptions[i]) for i in ids] + [(text, DOMAIN)]
        probs = softmax(self.verifier.logits(pairs))
        if probs.shape != (len(ids) + 1, 3):
            raise ValueError("Unexpected NLI output shape")
        return {
            "ids": [int(i) for i in ids],
            "mlp": [float(a[i]) for i in ids],
            "cnn": [float(b[i]) for i in ids],
            "cosine": [float(cosine[i]) for i in ids],
            "nli": probs[:-1].tolist(),
            "domain": float(probs[-1, 1]),
            "scope": float(scope),
            "raw_top": {"mlp": int(a.argmax()), "cnn": int(b.argmax())},
            "raw_score": {"mlp": float(a.max()), "cnn": float(b.max())},
        }

    def inspect(self, text, gate, features=None):
        problem = input_problem(text, self.encoder)
        if problem:
            return None, problem
        if features is None:
            features = self.encoder.encode([text])
        a, b = (
            checked(m(features, training=False).numpy())[0]
            for m in self.models.values()
        )
        cosine = (pooled(features) @ self.prototype.T)[0]
        scope = scope_scores(features, gate)[0]
        if not np.isfinite(scope):
            raise ValueError("Invalid scope evidence")
        if scope < 0.10:
            return {
                "outside": True,
                "scope": float(scope),
                "raw_top": {"mlp": int(a.argmax()), "cnn": int(b.argmax())},
                "raw_score": {"mlp": float(a.max()), "cnn": float(b.max())},
            }, "Outside supported banking scope."
        try:
            return self.evidence(text, a, b, cosine, scope), None
        except ValueError as exc:
            if str(exc) == "Text pair exceeds the verification token limit":
                return None, "Message exceeds the semantic verification token limit."
            raise


def ranking(evidence, blend):
    a = np.asarray(evidence["mlp"])
    b = np.asarray(evidence["cnn"])
    nli = np.asarray(evidence["nli"])
    mean = (a + b) / 2
    fused = np.log(np.maximum(mean, 1e-8)) + blend * np.log(np.maximum(nli[:, 1], 1e-8))
    order = fused.argsort()[::-1]
    i, j = order[:2]
    features = [
        mean[i],
        a[i],
        b[i],
        abs(a[i] - b[i]),
        nli[i, 1],
        nli[i, 0],
        nli[i, 1] - nli[j, 1],
        evidence["domain"],
        evidence["scope"],
        evidence["cosine"][i],
        fused[i] - fused[j],
        float(evidence["ids"][i] == evidence["raw_top"]["mlp"]),
        float(evidence["ids"][i] == evidence["raw_top"]["cnn"]),
    ]
    return evidence["ids"][i], np.asarray(features, dtype=float)


def suggest(evidence, policy):
    if not evidence or evidence.get("outside"):
        return -1, None
    label, features = ranking(evidence, policy["blend"])
    logit = features @ np.asarray(policy["weights"]) + policy["bias"]
    if not np.isfinite(logit) or not 0 <= policy["threshold"] <= 1:
        raise ValueError("Invalid intent decision policy or evidence")
    risk_score = float(1 / (1 + np.exp(-np.clip(logit, -60, 60))))
    if risk_score < policy["threshold"] or not policy["target_met"]:
        return -1, risk_score
    return label, risk_score
