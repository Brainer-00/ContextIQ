"""Local inference with explicit abstention and verified model artifacts."""
import argparse
import json
import re
import unicodedata
from pathlib import Path

from .data import CACHE, SOURCES, digest
from .encoder import Encoder, LENGTH
from .policy import checked, consensus, scope_scores

ARCHITECTURES = ("mlp", "cnn")


def input_problem(text, encoder, max_tokens=LENGTH):
    if not isinstance(text, str) or not text.strip():
        return "Enter a text message."
    if len(text) > 4000:
        return "Message is too long."
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "No words to classify."
    if sum("LATIN" in unicodedata.name(c, "") for c in letters) < len(letters)*.8:
        return "Only English text is supported."
    if re.search(r"\b[a-zA-Z]+(?:_[a-zA-Z]+){2,}\b",text):
        return "Use a natural-language message rather than a machine label or identifier."
    if encoder.token_count(text) > max_tokens:
        return f"Message exceeds the {max_tokens}-token model limit."
    return None


class Predictor:
    def __init__(self, root, cache=CACHE):
        import keras

        root = Path(root)
        self.run = json.loads((root / "run.json").read_text(encoding="utf-8"))
        if self.run["version"] != 5 or self.run["source_sha256"] != {k:v[1] for k,v in SOURCES.items() if not k.startswith("sentiment_roberta")}:
            raise ValueError("Incompatible run manifest")
        self.encoder = Encoder(cache)
        self.models = {}
        for task, spec in self.run["tasks"].items():
            if spec["labels"] != self.run["manifest"]["tasks"][task]["labels"]:
                raise ValueError("Label order differs from training")
            self.models[task] = {}
            for arch in ARCHITECTURES:
                path = root / f"{task}_{arch}.keras"
                if digest(path) != spec["models"][arch]["sha256"]:
                    raise ValueError(f"Model checksum mismatch: {path.name}")
                model = keras.models.load_model(path, compile=False)
                if model.output_shape[-1] != len(spec["labels"]):
                    raise ValueError("Model class count differs from manifest")
                self.models[task][arch] = model

    def analyze(self, text):
        problem = input_problem(text, self.encoder)
        if problem:
            return {task: {"suggested": None, "reason": problem, "models": {}}
                    for task in self.models}
        features = self.encoder.encode([text])
        scope = scope_scores(features, self.run["scope_gate"])
        result = {}
        for task, models in self.models.items():
            spec = self.run["tasks"][task]
            labels = spec["labels"]
            probs = {arch: checked(model(features, training=False).numpy())
                     for arch, model in models.items()}
            selected = int(consensus(probs, spec["policy"], scope if task == "intent" else None)[0])
            reason = "Both classifiers pass the validation-selected policy."
            if not spec["validation_targets_met"]:
                selected = -1
                reason = "The run did not meet its validation reliability targets."
            elif selected < 0:
                if task == "intent" and scope[0] < spec["policy"]["scope"]:
                    reason = "Outside the supported banking scope."
                elif probs["mlp"].argmax() != probs["cnn"].argmax():
                    reason = "The classifiers disagree."
                else:
                    reason = "Insufficient classifier score or separation."
            result[task] = {
                "suggested": labels[selected] if selected >= 0 else None,
                "reason": reason,
                "models": {arch: [{"label": labels[i], "score": float(p[0,i])}
                                  for i in p[0].argsort()[-3:][::-1]]
                           for arch,p in probs.items()}
            }
            if task == "intent":
                result[task]["scope_score"] = float(scope[0])
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("message")
    parser.add_argument("--root", type=Path, default=Path("runs/v5_seed42"))
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--pretrained-policy",type=Path,help="Optional independently benchmarked sentiment policy")
    args = parser.parse_args()
    result=Predictor(args.root,args.cache).analyze(args.message)
    if args.pretrained_policy:
        from .pretrained_sentiment import Sentiment, MODEL_ID, LABELS, suggest
        spec=json.loads(args.pretrained_policy.read_text(encoding="utf-8"))
        if spec["model"]!=MODEL_ID or spec["labels"]!=list(LABELS):
            raise ValueError("Incompatible pretrained sentiment policy")
        expected={name:SOURCES[name][1] for name in ("sentiment_roberta.onnx","sentiment_roberta_tokenizer.json")}
        if spec["source_sha256"]!=expected:
            raise ValueError("Pretrained model revision differs from benchmark")
        result["pretrained_sentiment"]=suggest(Sentiment(args.cache),args.message,spec["policy"])
        if not spec["target_met"]:
            result["pretrained_sentiment"].update(suggested=None,reason="The pretrained policy did not meet its validation targets.")
    print(json.dumps(result,indent=2))
