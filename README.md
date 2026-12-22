# ContextIQ

A supervised deep learning comparison of a multilayer perceptron (MLP) and a one-dimensional convolutional neural network (1D CNN) on DBpedia-14. Both classifiers predict one of 14 entity categories from a short English description. A separate consensus rule may withhold a suggestion when the models disagree or fail their validation-selected thresholds.

**V7 banking intent and emotion (CLI):** [Methodology and setup](docs/v7.md) · [Measured V7 results](docs/v7-results.md). The dashboard remains on V4 until the candidate is approved.

**V6 intent and emotion candidate (CLI):** [Methodology and setup](docs/v6.md) · [Measured V6 results](docs/v6-results.md). The dashboard remains on V4 until the candidate is approved.

**Earlier intent and sentiment candidate:** [V5 methodology](docs/v5.md) · [Measured V5 results](docs/v5-results.md). The V4 dashboard below remains unchanged.

## Results

The two architectures share training data, tokenization, GloVe initialization and evaluation protocol. On all 70,000 official test descriptions, the reference CPU run achieved **97.30% MLP** and **98.15% CNN** raw accuracy. A separate run on Windows reproduced these results. See [measured results](docs/v4-results.md) for coverage, false suggestions, unfamiliar inputs and the conservative consensus rule.

The tool is not a general question-answering system. A class score is not a guarantee of correctness, and the official dataset has no unknown class.

## Run locally

Use Python 3.12 or 3.13 and the project's existing virtual environment. GPU is optional. From the repository root:

```powershell
python -m pip install -r requirements.txt
python -X utf8 -m unittest discover -s validation/tests -p test_v4.py -v
python -X utf8 -m contextiq.v4.train --output runs/v4_seed42
python -X utf8 -m validation.v4_benchmark --root runs/v4_seed42
python -X utf8 -m contextiq.v4.predict --root runs/v4_seed42 "A flowering shrub grows in mountain forests and produces white blossoms."
```

If `runs/v4_seed42` already contains a completed run, skip training. Each new training run requires an unused output directory. The first run downloads the checksum-verified dataset and embeddings (about 202 MB). UTF-8 mode is required for the international vocabulary on Windows.

## Run the dashboard

After training and benchmarking (or restoring a completed run):

```powershell
python -m pip install -r ui/requirements.txt
python -X utf8 -m ui.app --root runs/v4_seed42
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The dashboard reads metrics from your selected local run; it never substitutes another run's scores. It shows the independent predictions and conservative consensus separately, alongside training curves, class distributions, confusion matrices and challenge outcomes.

## Project layout

| Path | Purpose |
| --- | --- |
| `contextiq/v4/` | Current data preparation, neural architectures, training, inference and review logic |
| `contextiq/embeddings.py`, `contextiq/models.py` | Shared embedding loader and Keras inference export |
| `validation/` | Test suites and reproducible benchmarks |
| `docs/` | Methodology, measured results and experiment records |
| `runs/` | Local model files and metrics (ignored by Git) |
| `ui/` | Local V4 dashboard, separate from model code |

[Dataset, architectures and evaluation methodology](docs/v4.md) · [Reference results and limitations](docs/v4-results.md)

## Earlier experiments

The previous [banking and emotion experiment](docs/legacy-readme.md), [V2](docs/v2.md) and [V3](docs/v3.md) remain available for reproducibility. They solve different classification tasks and should not be compared as if they were the same benchmark. Their code is not part of the current V4 evaluation. The former banking dashboard is available in Git history.
