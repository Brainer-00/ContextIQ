"""Check a saved experiment and warm up all models before the presentation."""
import argparse
from pathlib import Path

from contextiq.experiment import experiment_data
from contextiq.policy import load_policy
from contextiq.predict import DEFAULT_ROOT, analyze_message


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        experiment = experiment_data(root)
        policy = load_policy(root)
        for message in ("My bank transfer is still pending.", "I am happy to hear the news.", "What is the weather tomorrow?"):
            result = analyze_message(message, root)
            print(f"{message} | " + " | ".join(f"{task}: {row['label'] or 'review'}" for task, row in result.items()))
        print("Banking policy:", policy["rules"]["mode"] if policy else "original consensus")
        evidence = experiment["review_evaluation"]
        if not evidence["review_results"] or not evidence["scenario_results"]:
            parser.exit(1, "Models load, but benchmark evidence is missing or stale. Run python -m validation.benchmark --scope.\n")
        for task, entry in evidence["review_results"].items():
            row = entry["test"]
            accuracy = row["suggested_accuracy"]
            accuracy_text = f"{accuracy:.2%}" if accuracy is not None else "undefined"
            print(f"{task}: {accuracy_text} suggested accuracy, {row['coverage']:.2%} coverage, {row['wrong']} wrong suggestions.")
            if "nonbanking" in entry:
                external = entry["nonbanking"]["active"]
                print(f"Non-banking: {external['suggested']} false acceptances / {external['total']} messages.")
        cases = evidence["scenario_results"]
        print(f"Challenge: {sum(case['passed'] for case in cases)}/{len(cases)} expectations met.")
        print("Artifact and inference checks passed. Review the measured errors before presenting.")
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.exit(1, f"Preflight failed: {exc}\n")


if __name__ == "__main__":
    main()
