# ContextIQ

English customer-message classification: banking intent and expressed emotion.

The deep learning experiment compares a multilayer perceptron (MLP) and a 1D convolutional neural network (CNN) trained independently on Banking77, using the same frozen MiniLM token features, class labels, and splits. An evidence-based inference policy can suggest an exact intent, a broader topic, or review. A separate multi-label emotion classifier works on English messages inside and outside banking.

| Banking77 official test (3,080 messages) | Accuracy | Macro F1 |
| --- | ---: | ---: |
| MLP | 91.01% | 90.97% |
| 1D CNN | 92.14% | 92.11% |

These are the raw neural-head results using single-message encoding. See [methodology](docs/methodology.md) and [evaluation](docs/results.md) for selective accuracy, coverage, unknown-input tests and limitations.

## Setup and run

Use Python 3.12 or 3.13. From the repository root in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Extract the existing **ContextIQ_v7_seed42.zip** into this repository, so `runs/v7_seed42/prior_intent.json` and `runs/v7_seed42/base/intent_cnn.keras` exist. The final backend uses the same verified weights; do not retrain or overwrite the archive. The first inference downloads pinned pretrained assets (about 314 MB); subsequent runs use the local cache. CPU inference needs no GPU or API key.

```powershell
python -X utf8 -m contextiq.analyzer "My card payment was declined and I am worried."
python -X utf8 -m contextiq.analyzer --mode strict "My card has disappeared."
```

Balanced mode improves coverage; strict mode prioritizes withholding uncertain exact labels. Raw candidates and scores are evidence, not verified facts. Review does not mean a prediction is correct. No generated answers or banking actions are involved.

## Dashboard

```powershell
python -m pip install -r ui/requirements.txt
python -X utf8 -m ui.app
```

Open http://127.0.0.1:8000. The dashboard uses the same analyzer and saved weights as the CLI. Comparison charts show the archived seed-42 reference experiment.

## Repository

- `contextiq/` — active models, encoder, intent and emotion pipelines, input checks and inference policies.
- `training/` — dataset preparation and reference training.
- `validation/` — tests, benchmark suites and policy fitting.
- `docs/` — methods and measured results, including machine-readable records.
- `ui/` — local dashboard, API adapter and archived evaluation visualizations.
- `runs/`, `.cache/` — local artifacts and downloads (not committed).

The former `contextiq.v7.predict` command remains supported as a compatibility wrapper. Earlier implementations are available in Git history, not active source.

## Verify

```powershell
python -X utf8 -m unittest discover -s validation/tests -v
python -X utf8 -m validation.v7_system --root runs/v7_seed42
python -X utf8 -m validation.v7_stress --root runs/v7_seed42
```

The benchmarks write records in the local run directory. See the [validation notes](validation/README.md) before fitting or replacing any policy.
