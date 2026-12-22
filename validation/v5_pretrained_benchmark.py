"""Measure the supplementary pretrained sentiment model separately."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from contextiq.v5.data import CACHE, sentiment, digest
from contextiq.v5.pretrained_sentiment import Sentiment, LABELS, MODEL_ID, LENGTH, select_sentiment_policy, suggest
from contextiq.v5.policy import decision, metrics
from contextiq.v5.train import write_json


def benchmark(output,cache):
    model=Sentiment(cache)
    splits,_=sentiment(cache,42,12000)
    report={"model":MODEL_ID,"labels":list(LABELS),
            "source_sha256":{f:digest(cache/f) for f in ("sentiment_roberta.onnx","sentiment_roberta_tokenizer.json")}}
    for split in ("val","test"):
        rows=splits[split]
        probs=[]
        for start in range(0,len(rows),256):
            probs.append(model.scores([t for t,_ in rows[start:start+256]]))
            if start%2048==0:
                print(f"{split}: {start}/{len(rows)}",flush=True)
        probs=np.concatenate(probs)
        y=np.array([LABELS.index(label) for _,label in rows])
        if split=="val":
            policy,stats,met=select_sentiment_policy(y,probs)
            report.update(policy=policy,validation=stats,target_met=met)
            print("validation",json.dumps(report["validation"]),flush=True)
        else:
            selected=decision(probs,**{"threshold":policy["score"],"margin":policy["margin"]})
            selected=np.where([model.token_count(t)<=LENGTH for t,_ in rows],selected,-1)
            report["test"]={"accuracy":accuracy_score(y,probs.argmax(axis=1)),
                             "macro_f1":f1_score(y,probs.argmax(axis=1),average="macro"),
                             "confusion_matrix":confusion_matrix(y,probs.argmax(axis=1)).tolist(),
                             "selective":metrics(y,selected)}
            print("test",json.dumps(report["test"]),flush=True)
    evaluate_challenges(model,report)
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,report)


def evaluate_challenges(model,report):
    report["challenges"]=[]
    report["challenge_summary"]={}
    for name in ("v5_cases.json","v5_fresh_cases.json"):
        cases=json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))
        rows=[]
        for text,_,expected,category in cases:
            response=suggest(model,text,report["policy"])
            rows.append({"text":text,"category":category,"expected":expected,
                         "actual":response["suggested"],"scores":response["scores"],"suite":name})
        report["challenges"].extend(rows)
        known=[r for r in rows if r["expected"] is not None]
        review=[r for r in rows if r["expected"] is None]
        report["challenge_summary"][name]={"known_total":len(known),
            "known_correct":sum(r["actual"]==r["expected"] for r in known),
            "known_wrong":sum(r["actual"] is not None and r["actual"]!=r["expected"] for r in known),
            "known_reviewed":sum(r["actual"] is None for r in known),
            "review_expected":len(review),"review_correct":sum(r["actual"] is None for r in review)}
    print("challenge",json.dumps(report["challenge_summary"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cache",type=Path,default=CACHE)
    a=p.parse_args()
    benchmark(a.output,a.cache)
