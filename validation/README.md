# Validation

Run these from the repository root with the reference artifact and installed requirements. Install `httpx` to include the optional dashboard API tests (`python -m pip install httpx`).

- `python -m unittest discover -s validation/tests -v` — input, model roundtrip, policies, artifact mappings, and dashboard API contract tests.
- `python -m validation.demo --root runs/v7_seed42` — actual dashboard examples in both modes plus reported edge cases; a smoke test, not a benchmark.
- `python -m validation.v7_system --root runs/v7_seed42` — 65 independently authored cases for both branches.
- `python -m validation.v7_stress --root runs/v7_seed42` — 281 controlled transforms including typos, appended emotions and multiple requests.
- `python -m validation.final_spelling --root runs/v7_seed42` and `python -m validation.final_spelling_full` — incremental spelling recovery evaluation.
- `python -m validation.final_emotion --root runs/v7_seed42` and `python -m validation.final_mixed_emotion` — task corroboration and general mixed-emotion evaluations.

The other `v6_*` and `v7_*` modules implement the original policy fitting and benchmark stages required to reproduce the saved artifact. They retain their historical names to identify the measured stages. They may write policy files: run on a separate experiment directory, never overwrite the presentation run. The evaluation sets were held out from model fitting, but test metrics have been examined during development. Do not present them as a new blinded evaluation.
