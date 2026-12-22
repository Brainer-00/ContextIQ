"""Deterministic singleton sample audit of the supplementary sentiment model."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from contextiq.v5.data import CACHE, sentiment
from contextiq.v5.policy import decision, metrics
from contextiq.v5.predict import input_problem
from contextiq.v5.pretrained_sentiment import Sentiment, LABELS, LENGTH
from contextiq.v5.train import write_json


def audit(policy_path,cache=CACHE):
    report=json.loads(policy_path.read_text(encoding="utf-8"))
    model=Sentiment(cache)
    rows=sentiment(cache,42,12000)[0]["test"]
    ids=np.random.default_rng(2026).choice(len(rows),1000,replace=False)
    sample=[rows[i] for i in ids]
    y=np.array([LABELS.index(label) for _,label in sample])
    texts=[text for text,_ in sample]
    p=model.scores(texts,batch=1)
    policy=report["policy"]
    pred=decision(p,policy["score"],policy["margin"])
    pred=np.where([input_problem(t,model,LENGTH) is None for t in texts],pred,-1)
    result={"seed":2026,"sample_size":len(sample),"accuracy":accuracy_score(y,p.argmax(axis=1)),
            "macro_f1":f1_score(y,p.argmax(axis=1),average="macro"),"selective":metrics(y,pred)}
    report["singleton_sample"]=result
    write_json(policy_path,report)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--policy",type=Path,required=True)
    p.add_argument("--cache",type=Path,default=CACHE)
    a=p.parse_args()
    audit(a.policy,a.cache)
