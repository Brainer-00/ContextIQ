"""Local prediction of an entity description, never a generated answer."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from contextiq.v4.data import LABELS, digest, key
from contextiq.v4.policy import decisions


@lru_cache(maxsize=2)
def load_run(root):
    import keras
    root=Path(root)
    config=json.loads((root/"run.json").read_text(encoding="utf-8"))
    if config["version"]!=4 or tuple(config["labels"])!=LABELS or set(config["models"])!={"mlp","cnn"}:
        raise ValueError("Invalid V4 run.")
    models={}
    for name, settings in config["models"].items():
        path=root/f"{name}.keras"
        if digest(path)!=settings["sha256"]:
            raise ValueError("Modified or incomplete model artifacts.")
        models[name]=keras.models.load_model(path, compile=False)
    return config,models


def analyze(text, root):
    import tensorflow as tf
    if not isinstance(text,str) or not text.strip() or len(text)>4000 or len(text.split())>96 or key(text) is None:
        raise ValueError("Enter a short description of one entity (1–96 words, up to 4,000 characters).")
    config,models=load_run(Path(root).resolve())
    result={}
    for name,model in models.items():
        scores=model(tf.constant([text]),training=False).numpy()
        if scores.shape!=(1,14) or not np.isfinite(scores).all():
            raise ValueError("Invalid model output.")
        selected=int(decisions(scores,config["models"][name]["policy"])[0])
        result[name]={"suggestion": LABELS[selected] if selected>=0 else None,
                      "status":"suggested" if selected>=0 else "review",
                      "raw_top3":[{"label":LABELS[i],"score":float(scores[0,i])}
                                  for i in np.argsort(-scores[0])[:3]]}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("description")
    parser.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(analyze(args.description,args.root),indent=2))


if __name__=="__main__":
    main()
