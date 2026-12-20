"""Evaluate fixed V4 policies on the official test set and separate challenges."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

from contextiq.v2.data import CACHE as CLINC_CACHE
from contextiq.v4.data import LABELS, CACHE, digest, load, key
from contextiq.v4.policy import agreement, decisions, measure, review_non_descriptions, selective_metrics
from contextiq.v4.predict import load_run
from contextiq.v4.train import external_requests, predict_batches, write_json

SUITES = {"challenge": Path(__file__).with_name("v4_challenges.json"),
          "stress": Path(__file__).with_name("v4_stress.json")}


def case_results(cases, chosen, raw=None):
    details = []
    for i, ((expected, text), selected) in enumerate(zip(cases, chosen, strict=True)):
        actual = LABELS[selected] if selected >= 0 else "review"
        row = {"text": text, "expected": expected, "actual": actual, "matched": actual == expected}
        if raw is not None:
            row["raw_label"] = LABELS[raw[i]]
        details.append(row)
    known = [r for r in details if r["expected"] != "review"]
    unknown = [r for r in details if r["expected"] == "review"]
    metrics = {"known_correct": sum(r["matched"] for r in known), "known_total": len(known),
               "known_wrong_accepted": sum(r["actual"] not in (r["expected"], "review") for r in known),
               "unknown_rejected": sum(r["matched"] for r in unknown), "unknown_total": len(unknown)}
    if raw is not None:
        metrics["known_raw_correct"] = sum(r["raw_label"] == r["expected"] for r in known)
    return metrics, details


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
    suites = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in SUITES.items()}
    seen = {key(t) for split in rows.values() for t, _ in split}
    for cases in suites.values():
        for label, text in cases:
            k = key(text)
            if label not in (*LABELS, "review") or k in seen or k is None:
                raise ValueError("Invalid or overlapping challenge case.")
            seen.add(k)
    results = {"run_sha256": digest(root/"run.json"), "challenge_sha256": digest(SUITES["challenge"]),
               "stress_sha256": digest(SUITES["stress"]), "models": {}}
    selected = {}
    for name,model in models.items():
        print("Evaluating",name,flush=True)
        scores=predict_batches(model,texts)
        negatives=predict_batches(model,unknown)
        policy = config["models"][name]["policy"]
        metrics = measure(y, scores, negatives, policy)
        selected[name] = {"test": decisions(scores, policy), "unknown": decisions(negatives, policy)}
        report = {"test": metrics,
                  "confusion_matrix": confusion_matrix(y, scores.argmax(axis=1), labels=range(14)).tolist(),
                  "report": classification_report(y, scores.argmax(axis=1), labels=range(14),
                                                   target_names=LABELS, output_dict=True, zero_division=0)}
        for suite, cases in suites.items():
            case_scores = predict_batches(model, [t for _, t in cases])
            chosen = decisions(case_scores, policy)
            selected[name][suite] = chosen
            report[suite], report["rows" if suite == "challenge" else "stress_rows"] = case_results(
                cases, chosen, case_scores.argmax(axis=1))
        results["models"][name] = report
        print(json.dumps({"model": name, "test": metrics, **{s: report[s] for s in suites}}, indent=2), flush=True)
    agreed = {name: agreement(selected["mlp"][name], selected["cnn"][name]) for name in selected["mlp"]}
    consensus = {"test": selective_metrics(y, agreed["test"], agreed["unknown"])}
    for suite, cases in suites.items():
        consensus[suite], consensus["rows" if suite == "challenge" else "stress_rows"] = case_results(cases, agreed[suite])
    results["agreement"] = consensus
    examples = {"test": texts, "unknown": unknown,
                **{suite: [text for _, text in cases] for suite, cases in suites.items()}}
    guarded = {name: review_non_descriptions(values, examples[name]) for name, values in agreed.items()}
    final = {"test": selective_metrics(y, guarded["test"], guarded["unknown"])}
    for suite, cases in suites.items():
        final[suite], final["rows" if suite == "challenge" else "stress_rows"] = case_results(cases, guarded[suite])
    results["consensus"] = final
    for policy, report in (("agreement", consensus), ("consensus", final)):
        print(json.dumps({"policy": policy, "test": report["test"],
                          **{s: report[s] for s in suites}}, indent=2), flush=True)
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
