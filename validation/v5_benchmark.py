"""Evaluate frozen policies on official test data and independent live inputs."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from contextiq.v5.data import CACHE, normalized
from contextiq.v5.predict import Predictor, input_problem
from contextiq.v5.policy import consensus, metrics, scope_scores
from contextiq.v5.train import load_data, predict_batches, write_json


def breakdown(rows):
    result = {}
    for task in ("intent","sentiment"):
        cases = [r[task] for r in rows if r[task]["independent"]]
        known = [r for r in cases if r["expected"] is not None]
        other = [r for r in cases if r["expected"] is None]
        result[task] = {
            "known_total":len(known),
            "known_correct":sum(r["actual"]==r["expected"] for r in known),
            "known_wrong":sum(r["actual"] is not None and r["actual"]!=r["expected"] for r in known),
            "known_reviewed":sum(r["actual"] is None for r in known),
            "review_expected":len(other),
            "review_correct":sum(r["actual"] is None for r in other),
            "review_wrong":sum(r["actual"] is not None for r in other),
            "excluded_overlap":len(rows)-len(cases)
        }
    return result


def benchmark(root, cache=CACHE):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    predictor = Predictor(root,cache)
    run = predictor.run
    data = load_data(cache,run["manifest"])
    report = {"version":5,"seed":run["seed"],"encoding":"batched frozen features; live scenarios use singleton encoding","tasks":{}}
    ox = data["outside"]["test"][0]
    scope = scope_scores(ox,run["scope_gate"])
    for task, models in predictor.models.items():
        spec = run["tasks"][task]
        labels = spec["labels"]
        x,y,rows = data[task]["test"]
        probs = {arch:predict_batches(model,x) for arch,model in models.items()}
        other = {arch:predict_batches(model,ox) for arch,model in models.items()} if task=="intent" else None
        decision = consensus(probs,spec["policy"],scope_scores(x,run["scope_gate"]) if task=="intent" else None)
        outside_decision = consensus(other,spec["policy"],scope) if other else None
        eligible = np.array([input_problem(t,predictor.encoder) is None for t,_ in rows])
        live_eligible_decision = np.where(eligible,decision,-1)
        if other:
            oeligible = np.array([input_problem(t,predictor.encoder) is None for t,_ in data["outside"]["test"][2]])
            outside_decision = np.where(oeligible,outside_decision,-1)
        entry = {"models":{},"policy":spec["policy"],
                 "validation":spec["validation"],"validation_targets_met":spec["validation_targets_met"],
                 "selective_test":metrics(y,live_eligible_decision,outside_decision),
                 "input_limit_reviews":int((~eligible).sum())}
        for arch, p in probs.items():
            pred = p.argmax(axis=1)
            entry["models"][arch] = {"accuracy":accuracy_score(y,pred),
                   "macro_f1":f1_score(y,pred,average="macro"),
                   "confusion_matrix":confusion_matrix(y,pred,labels=np.arange(len(labels))).tolist(),
                   "per_class":classification_report(y,pred,labels=np.arange(len(labels)),
                                                      target_names=labels,output_dict=True,zero_division=0)}
        report["tasks"][task]=entry
        print(task,json.dumps({"models":{a:{k:v for k,v in m.items() if k in ("accuracy","macro_f1")} for a,m in entry["models"].items()},
                               "selective_test":entry["selective_test"],"input_limit_reviews":entry["input_limit_reviews"]}),flush=True)
    case_files = ("v5_cases.json","v5_fresh_cases.json")
    cases = [(name,*r) for name in case_files
             for r in json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))]
    fit_keys = {task:{normalized(t) for s in ("train","val") for t,_ in data[task][s][2]}
                for task in ("intent","sentiment")}
    fit_keys["intent"].update(normalized(t) for s in ("train","val") for t,_ in data["outside"][s][2])
    report["challenge_cases"]=[]
    for suite,text,intent,sentiment,category in cases:
        answer=predictor.analyze(text)
        row={"text":text,"category":category,"suite":suite}
        for task,expected in (("intent",intent),("sentiment",sentiment)):
            if expected is not None and expected not in run["tasks"][task]["labels"]:
                raise ValueError(f"Unknown challenge label: {expected}")
            row[task]={"expected":expected,"actual":answer[task]["suggested"],
                       "independent":normalized(text) not in fit_keys[task], "details":answer[task]}
        report["challenge_cases"].append(row)
    report["challenge_summary"]={name:breakdown([r for r in report["challenge_cases"] if r["suite"]==name]) for name in case_files}
    print("Live challenge",json.dumps(report["challenge_summary"],indent=2),flush=True)
    write_json(root/"benchmark.json",report)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--cache",type=Path,default=CACHE)
    args=parser.parse_args()
    benchmark(args.root,args.cache)
