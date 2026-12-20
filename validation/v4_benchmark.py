"""Evaluate fixed V4 policies on the official test set and separate challenges."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

from contextiq.v2.data import CACHE as CLINC_CACHE
from contextiq.v4.data import LABELS, CACHE, digest, load, key
from contextiq.v4.policy import decisions, measure
from contextiq.v4.predict import load_run
from contextiq.v4.train import external_requests, predict_batches, write_json

CASES=Path(__file__).with_name("v4_challenges.json")


def run(root,cache,clinc_cache):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    config,models=load_run(root.resolve())
    rows,audit=load(cache,config["seed"],config["per_class"],config["val_per_class"])
    # JSON converts integer dictionary keys to strings.
    if json.loads(json.dumps(audit))!=config["audit"]:
        raise ValueError("Dataset split differs from training.")
    unknown=external_requests(clinc_cache,"test")
    if digest(clinc_cache/"clinc.json")!=config["external_requests_sha256"]:
        raise ValueError("External benchmark source differs from validation source.")
    test=rows["test"]
    y=np.array([label for _,label in test])
    texts=[text for text,_ in test]
    cases=json.loads(CASES.read_text(encoding="utf-8"))
    seen={key(t) for split in rows.values() for t,_ in split}
    for label,text in cases:
        k=key(text)
        if label not in (*LABELS,"review") or k in seen or k is None:
            raise ValueError("Invalid or overlapping challenge case.")
        seen.add(k)
    results={"run_sha256":digest(root/"run.json"),"challenge_sha256":digest(CASES),"models":{}}
    for name,model in models.items():
        print("Evaluating",name,flush=True)
        scores=predict_batches(model,texts)
        negatives=predict_batches(model,unknown)
        challenge=predict_batches(model,[t for _,t in cases])
        policy=config["models"][name]["policy"]
        metrics=measure(y,scores,negatives,policy)
        chosen=decisions(challenge,policy)
        details=[]
        for (expected,text),selected,raw in zip(cases,chosen,challenge.argmax(axis=1)):
            actual=LABELS[selected] if selected>=0 else "review"
            details.append({"text":text,"expected":expected,"actual":actual,"raw_label":LABELS[raw],
                            "matched":actual==expected})
        challenge_metrics={"known_correct":sum(r["matched"] for r in details if r["expected"]!="review"),
                           "known_total":sum(r["expected"]!="review" for r in details),
                           "known_raw_correct":sum(r["raw_label"]==r["expected"] for r in details if r["expected"]!="review"),
                           "unknown_rejected":sum(r["matched"] for r in details if r["expected"]=="review"),
                           "unknown_total":sum(r["expected"]=="review" for r in details)}
        results["models"][name]={"test":metrics,"challenge":challenge_metrics,"rows":details,
                                 "confusion_matrix":confusion_matrix(y,scores.argmax(axis=1),labels=range(14)).tolist(),
                                 "report":classification_report(y,scores.argmax(axis=1),labels=range(14),
                                                                target_names=LABELS,output_dict=True,zero_division=0)}
        print(json.dumps({"model":name,"test":metrics,"challenge":challenge_metrics},indent=2),flush=True)
    write_json(root/"benchmark.json",results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--cache",type=Path,default=CACHE)
    parser.add_argument("--clinc-cache",type=Path,default=CLINC_CACHE)
    args=parser.parse_args()
    run(args.root,args.cache,args.clinc_cache)


if __name__=="__main__":
    main()
