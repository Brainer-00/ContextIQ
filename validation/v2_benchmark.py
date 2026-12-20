"""Independent authored challenge suite; never used to select thresholds."""
import argparse
import json
from pathlib import Path

from contextiq.v2.data import CACHE, load_task, normalized_key
from contextiq.v2.predict import analyze

CASES = Path(__file__).with_name("v2_challenges.json")


def verify_cases(cases, cache):
    for task, tests in cases.items():
        rows, names, _ = load_task(task, cache)
        existing = {normalized_key(text) for split in rows.values() for text, _ in split}
        seen = set()
        for expected, message in tests:
            key = normalized_key(message)
            labels = [expected] if isinstance(expected, str) else expected
            if not key or key in existing or key in seen or not set(labels) <= set(names):
                raise ValueError(f"Invalid or overlapping {task} challenge: {message}")
            seen.add(key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    verify_cases(cases, args.cache)
    completed = json.loads((args.root / "complete.json").read_text())
    report = {}
    for task in completed["tasks"]:
        summary = {arch: {"exact": 0, "total": 0, "rows": []} for arch in ("cnn", "bilstm")}
        for expected, text in cases[task]:
            result = analyze(text, args.root)[task]
            for arch, row in result.items():
                if task == "intent":
                    actual = row["suggestion"] or "oos"
                    passed = actual == expected
                else:
                    actual = row["suggestions"]
                    passed = set(actual) == set(expected)
                stats = summary[arch]
                stats["total"] += 1
                stats["exact"] += int(passed)
                stats["rows"].append({"text": text, "expected": expected, "actual": actual, "matched": passed})
        report[task] = summary
        for arch, stats in summary.items():
            print(f"{task}/{arch}: {stats['exact']}/{stats['total']} exact matches (authored expectations)")
    (args.root / "challenge_results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
