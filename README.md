# ContextIQ

![ContextIQ — banking intent and emotion analysis](docs/assets/social-preview.png)

Banking intent and emotion classification from English customer messages. A deep learning course project comparing a multilayer perceptron (MLP) with a 1D CNN on the same Banking77 dataset.

![Message analyzer with a failed-transfer prediction and an emotion review](docs/screenshots/analyzer.webp)

## Model comparison

Both heads use frozen MiniLM contextual token features (64 × 384), the same training split and 77 intent classes.

| Model | Test accuracy | Macro F1 | Trainable parameters |
| --- | ---: | ---: | ---: |
| MLP | 91.01% | 90.97% | 111,693 |
| 1D CNN | **92.14%** | **92.11%** | 108,493 |

Results are from 3,080 official Banking77 test messages, seed 42. The CNN performs slightly better on this experiment; it is not necessarily the better architecture for every text dataset.

![Model comparison dashboard](docs/screenshots/model-comparison.webp)

The dashboard also includes training curves, confusion matrices, per-class results, reliability checks and the model architecture.

## How it works

- **Intent:** MLP and CNN predictions are checked against retrieval, semantic verification and banking-scope evidence. The system suggests an exact intent, a broader topic, or review.
- **Emotion:** Separate pretrained and trained evidence classifiers identify anger, disgust, fear/worry, joy, neutral, sadness or surprise. Multiple supported families can be returned.
- **Decision modes:** Balanced favors coverage; strict prioritizes precision. Review means evidence is insufficient, not that the message is neutral or correctly classified. The app does not generate answers or execute banking actions.

## Run locally

Requirements: Python 3.12 or 3.13, the supplied seed-42 model archive, and internet access on the first run for pinned pretrained assets. No API key or GPU is required for inference.

From the repository root in Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r ui/requirements.txt
```

Extract **ContextIQ_v7_seed42.zip** into the repository. The folder `runs/v7_seed42/` must contain `prior_intent.json`, `intent.json`, the emotion artifacts, and `base/intent_cnn.keras` / `base/intent_mlp.keras`. Keep the matching artifact bundle together; retraining is not required.

```powershell
python -X utf8 -m ui.app
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The first inference may download approximately 314 MB of pretrained assets; subsequent runs use the local cache.

CLI alternative:

```powershell
python -X utf8 -m contextiq.analyzer "My card payment was declined and I am scared."
```

## Repository

| Directory | Purpose |
| --- | --- |
| `contextiq/` | Core inference, trained-head architecture, input and evidence checks |
| `ui/` | Local dashboard, API, and evaluation visualizations |
| `training/` | Dataset preparation and model training |
| `validation/` | Unit tests, demonstration checks and benchmark scripts |
| `docs/` | Methodology, evaluation records and screenshots |

Local model artifacts (`runs/`) and pretrained downloads (`.cache/`) are ignored by Git.

## Evaluation

The selective intent policy achieved 98.02% precision among accepted exact labels at 80.42% coverage in balanced mode, and 99.32% at 42.92% in strict mode on the archived policy-stage test. These figures differ from raw model accuracy. Unfamiliar, ambiguous, multi-request and implicit-emotion messages can still produce reviews or errors.

See [methodology and dataset sources](docs/methodology.md), [full results and limitations](docs/results.md), [validation commands](validation/README.md) and [training instructions](training/README.md).

Screenshots are from the tested local dashboard; final example wording and review labels may differ slightly.
