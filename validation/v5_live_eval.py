"""Check the intent policy under the same singleton encoding used by the CLI."""
import argparse
from pathlib import Path

import numpy as np

from contextiq.v5.data import CACHE, banking, outsiders, fingerprint
from contextiq.v5.predict import Predictor, input_problem
from contextiq.v5.policy import consensus, scope_scores, metrics, select_policy
from contextiq.v5.train import predict_batches, write_json
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix


def evaluate(root,cache):
    predictor=Predictor(root,cache)
    known,labels=banking(cache,predictor.run["seed"])
    outside=outsiders(cache,known,predictor.run["seed"])
    gate=predictor.run["scope_gate"]
    report={}
    for split in ("val","test"):
        values=[]
        for task,rows in (("intent",known[split]),("outside",outside[split])):
            path=cache/f"live_{task}_{split}_{fingerprint(rows)[:16]}.npy"
            if not path.exists():
                predictor.encoder.embeddings(rows,path,batch=1)
            x=np.load(path,mmap_mode="r")
            if x.shape!=(len(rows),64,384) or x.dtype!=np.float16:
                raise ValueError("Invalid singleton features")
            probs={k:predict_batches(m,x) for k,m in predictor.models["intent"].items()}
            scope=scope_scores(x,gate)
            valid=np.array([input_problem(t,predictor.encoder) is None for t,_ in rows])
            values.append((probs,scope,valid))
        (kp,ks,kv),(op,os,ov)=values
        y=np.array([labels.index(label) for _,label in known[split]])
        if split=="val":
            policy,stats,met=select_policy("intent",y,kp,ks,op,os)
            report["policy"]=policy
            report["validation_targets_met"]=met
        pred=np.where(kv,consensus(kp,policy,ks),-1)
        ood=np.where(ov,consensus(op,policy,os),-1)
        report[split]={"selective":metrics(y,pred,ood),"models":{}}
        for arch,p in kp.items():
            raw=p.argmax(axis=1)
            entry={"accuracy":accuracy_score(y,raw),"macro_f1":f1_score(y,raw,average="macro")}
            if split=="test":
                entry.update(confusion_matrix=confusion_matrix(y,raw,labels=np.arange(len(labels))).tolist(),
                             per_class=classification_report(y,raw,labels=np.arange(len(labels)),
                                                             target_names=labels,output_dict=True,zero_division=0))
            report[split]["models"][arch]=entry
        print(split,report[split]["selective"],flush=True)
    print("Live policy",report["policy"],flush=True)
    write_json(root/"live_intent.json",report)
    if not report["validation_targets_met"]:
        return
    intent = predictor.run["tasks"]["intent"]
    if intent.get("validation_encoding")!="singleton":
        intent["batch_policy"]={"policy":intent["policy"],"validation":intent["validation"]}
    predictor.run["tasks"]["intent"].update(policy=report["policy"],
            validation=report["val"]["selective"],validation_targets_met=True,
            validation_encoding="singleton")
    write_json(root/"run.json",predictor.run)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--cache",type=Path,default=CACHE)
    a=p.parse_args()
    evaluate(a.root,a.cache)
