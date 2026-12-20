# ContextIQ

**V4 recommended experiment:** [DBpedia-14 entity description classification with MLP and 1D CNN](docs/v4.md). One dataset, 14 clear categories, shared preprocessing and train/test protocol. [Measured results](docs/v4-results.md): 98.15% CNN and 97.30% MLP official test accuracy. Prior versions and the UI remain intact.

**V3 candidate:** [one-dataset SLP versus MLP intent recognition](docs/v3.md). CPU training, shared word/character features and explicit uncertainty. The original dashboard is intentionally unchanged pending validation.

**V2 candidate:** [multi-domain intent and multi-label emotion](docs/v2.md). New training notebook: [v2_training.ipynb](notebooks/v2_training.ipynb). The current dashboard and saved banking experiment remain unchanged while the candidate is evaluated.

A deep learning comparison for banking customer intent recognition and text-based emotion classification. The same CNN and BiLSTM architectures are trained independently for each task. The application reports both predictions side by side, with an explicit review state when the selected decision rules find insufficient evidence.

## Repository layout

| Folder | Purpose |
| --- | --- |
| `contextiq/` | Data preparation, CNN and BiLSTM definitions, training, evaluation and inference |
| `ui/` | Local FastAPI application, assets, styles and charts |
| `validation/` | Tests, challenge cases, optional scope filter fitting and benchmarking |
| `notebooks/` | Colab training notebook |
| `docs/` | Presentation and interface notes |
| `runs/` | Local saved models and evaluation artifacts (not tracked in Git) |

For the Deep Learning code walkthrough, start with `contextiq/models.py`, `contextiq/data.py` and `contextiq/train.py`. See [presentation checklist](docs/DEMO.md).

## Datasets

- [BANKING77](https://huggingface.co/datasets/PolyAI/banking77): 13,083 messages, 77 banking intents. Original train/test split; 15% of the training pool is reserved for stratified validation.
- [Emotion](https://huggingface.co/datasets/dair-ai/emotion): 20,000 English social media messages, 6 emotion classes. Use the official split configuration (16,000/2,000/2,000).

Normalized text overlap is checked before splitting. Test examples are retained unless empty; overlaps are removed from validation and training, and conflicting or duplicate normalized texts are removed within those two splits. Actual split counts and removals are exported. The emotion model is not validated for banking conversations; a softmax score is not a calibrated probability of a customer's real emotions.

## Experiment design

| Setting | Value |
| --- | --- |
| Vocabulary cap | 12,000 tokens, fitted on training text only |
| Sequence length | 48 tokens |
| Embedding dimension | 64, learned from scratch |
| CNN | Conv1D (128 filters, kernel 3), ReLU, global max pooling |
| BiLSTM | 32 LSTM units in each direction, concatenated |
| Classifier | Dense 64, ReLU, dropout 0.3, softmax |
| Optimizer | Adam, learning rate 0.001 |
| Loss | Sparse categorical cross-entropy |
| Batch size | 64 |
| Epoch limit | 20 |
| Early stopping | Validation loss, patience 4; restore best weights |
| Primary evaluation | Test macro F1 |
| Secondary evaluation | Accuracy, macro precision/recall, loss, parameter count, training time and CPU latency |

The architectures use the same training and validation examples, vectorizer, embedding dimension and optimization settings within each task. Parameter counts are reported instead of assumed identical. Seed 42 provides the first experiment; other seeds can be run in separate output folders to assess variability. Local CNN features versus bidirectional recurrent context is the hypothesis, not a predetermined outcome.

## Training in Colab from VS Code

1. Open this folder in VS Code and open `notebooks/training.ipynb`.
2. Select a Colab kernel with a GPU (if available).
3. The first notebook cell clones the public repository into `/content/ContextIQ` on the remote runtime if it does not exist. On subsequent sessions, pull any updates before training.
4. Run the setup and smoke-test cells, then the training cells. The notebook uses the same Python files as the command line.
5. Save the generated runs to Google Drive or download the ZIP before disconnecting the runtime.

No paid API is required. The training phase requires network access to download the datasets.

## Local setup (PowerShell)

Use Python 3.13 (verified on Windows and Colab).

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s validation/tests -v
```

After training, copy the generated `runs/seed42` directory into the local project and test both models:

```powershell
.\.venv\Scripts\python.exe -m contextiq.predict "My card payment was declined and I am frustrated"
```

## Command-line experiment

```bash
python -m contextiq.train --task both
python -m contextiq.train --task both --seed 43
```

Use `--task intent` or `--task emotion` to run one task at a time. The training script refuses to overwrite existing task directories. Use a fresh `--output` for retraining or changes to settings.

## Outputs

Each experiment creates a settings file, split audit and class counts, split fingerprints, fitted model files, label maps, metrics table, per-class reports, confusion matrices, learning curves, comparative metric bars, and misclassified examples. Fingerprints are hashes of the exact ordered text/label records; older saved runs do not have them. Model exports include the fitted vectorizer so the prediction pipeline accepts raw text. New training runs evaluate the exported model directly on held-out raw text, checking that the artifact used for inference matches the evaluated model.

The saved experiment is intentionally kept outside Git (including trained weights and raw dataset examples). Extract the backed-up `seed42` directory under `runs/` so the UI can read the original metrics and artifacts. Do not upload the raw examples or model files to a public repository without checking dataset licensing and privacy.

## Preserved experiment (seed 42)

| Dataset | Model | Test accuracy | Macro F1 | Training time |
| --- | --- | ---: | ---: | ---: |
| BANKING77 | CNN | 86.72% | 86.72% | 25.43 s |
| BANKING77 | BiLSTM | 81.07% | 81.11% | 33.56 s |
| Emotion | CNN | 92.05% | 86.68% | 15.93 s |
| Emotion | BiLSTM | 90.10% | 84.50% | 37.30 s |

These figures come from the preserved second run, with 3,080 intent and 2,000 emotion test examples. The CNN achieved higher test accuracy and macro F1 on both datasets in this experiment. Training timings include early stopping on the Colab T4 and are hardware-dependent.

## Run the application

Install the UI dependencies separately; training and inference modules remain independent of the web interface.

```powershell
.\.venv\Scripts\python.exe -m pip install -r ui/requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s validation/tests -v
.\.venv\Scripts\python.exe -m ui.app
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser. The app runs on the local machine only and does not transmit messages to external services. When launched from the command line, the server warms up the four saved models before serving requests; subsequent requests reuse them. No training or external AI API is required.

The UI contains the message analyzer, model comparison, reliability analysis, training curves with restored checkpoint markers, dataset distributions and split checks, confusion matrices, per-class breakdowns, and architecture formulas. All experimental data is read from the saved run, not hardcoded. The service checks that class counts, reports, training histories, misclassification records and confusion-matrix accuracy agree with the saved metrics before showing them. Reliability panels match saved misclassification records by exact text and true class, and count high-score errors without implying that the scores are calibrated. Dataset examples are not returned by the experiment API.

## Prediction limitations

The classifiers are closed-set models, not generative language models. They can still predict incorrect classes, including with high softmax scores. The original decision layer is a conservative heuristic, not a calibrated classifier: banking intent requires a banking-related term, both models must agree, each leading score must be at least 0.70 and each leading-versus-runner-up margin at least 0.45. Each task also requires at least 60% of non-padding tokens to be recognized by its saved training vocabulary. The latter is an additional heuristic, not an English-language detector or calibrated confidence score. Otherwise the suggested class is withheld and the raw top-three scores are shown for review. The original domain check is lexical and can miss valid messages or accept unrelated ones mentioning banking. The optional validation-selected scope policy described below refines this check. Emotion predictions describe text patterns, have no neutral label, and are not a determination of a person's actual feelings. Inputs exceeding 48 whitespace-separated words or 2,000 characters are rejected rather than silently truncated. The analyzer normalizes whitespace before inference. Use this as an educational research tool, not automatic customer support routing or financial advice.

The original saved test metrics measure individual trained models, not the agreement-and-abstention rules. Supplemental review measurements are separate and appear only after running the benchmark. A single seed does not establish statistical superiority or generalization to new domains.

## Evaluate the existing models without retraining

Run these from the project directory using the same virtual environment as the application:

```powershell
python -m validation.benchmark --scenarios-only
python -m validation.benchmark --scope
```

The first command tests a small, hand-written suite (including ambiguity, unrelated topics containing banking terms, typos and explicit emotion) using only local model files. The second additionally downloads the original datasets if needed, recreates the cleaned splits, checks label maps and class counts, compares test predictions against both saved confusion matrices, and measures the review layer on validation and test data. New training runs also verify exact split fingerprints. A legacy run without fingerprints cannot prove exact split identity. Different test confusion counts are reported with the recomputed accuracy, macro F1 and minimum count shift; the archived training metrics remain unchanged. Class label/count mismatches or available fingerprint mismatches still stop evaluation. The dashboard separates archived results from current inference results.

The resulting `scenario_results.json` and `review_results.json` are saved in the run folder. Refresh the Reliability page to see them. They are tied to the model files, evaluation data and review code by hashes; stale results are not displayed. No weights are modified.

- **Coverage:** suggested messages / all evaluated messages, including invalid inputs sent to review.
- **Suggested accuracy:** correct suggestions / suggested messages. Undefined if none are suggested.
- **Wrong suggestions:** suggested labels that differ from the test label.
- **Challenge expectations:** examples with an expected label or an expected review state; these are illustrative scenarios, not an independent estimate of generalization.

Keep thresholds fixed while evaluating on the test set. If tuning them, use validation data only, then evaluate on the held-out test split without further adjustment. The challenge suite is not a tuning target.

## Strengthen the banking scope check

The optional scope filter learns banking versus non-banking text using word and bigram features and logistic regression. It is an auxiliary binary filter, not a third intent or emotion model. It uses BANKING77 training messages as positives and selected non-banking topics from the [CLINC150 dataset](https://huggingface.co/datasets/clinc/clinc_oos) ([paper](https://aclanthology.org/D19-1131/)), using its `small` configuration. The selected 35 topics and split procedure are in `validation/scope_data.py`. The generic CLINC out-of-scope class is not used because some of those queries could be banking-related. Exact normalized overlaps are removed. Original neural weights and metrics are unchanged.

```powershell
python -m validation.calibrate
python -m validation.benchmark --scope
python -m validation.preflight
```

Calibration fits the binary filter on training splits, then searches fixed candidate score, margin and scope thresholds on validation splits only. It allows either consensus or a stricter CNN-led decision, with the two raw model outputs always visible. A candidate must achieve at least 97% suggested banking validation accuracy (and no worse than baseline), lose no more than three percentage points of banking coverage, and accept no more than 5% of the chosen non-banking validation examples (and no worse than baseline). If none qualifies, no policy file is changed. A selected policy is written to `runs/seed42/intent_policy.json`, bound to model and code hashes. A stale policy is rejected with a re-calibration instruction.

Benchmarking is a separate step: the held-out banking and non-banking results report actual accuracy, coverage and false acceptance, comparing the original and selected policies on identical examples. Selection does not use test scores or the hand-written challenge suite. A passing validation gate is not a guarantee of held-out performance or arbitrary inputs; inspect the benchmark before demonstrating. Emotion inference is unchanged. The CLINC sample covers only the included topics, not all possible out-of-scope texts.

After generating the policy and benchmark, the interface uses local files and does not download either dataset for inference. Run the application again after changing any artifacts. See [the demo checklist](docs/DEMO.md).

## Optional pretrained embedding experiment

The original experiment learned word embeddings from scratch. A second controlled run uses 100-dimensional [GloVe vectors](https://nlp.stanford.edu/projects/glove/) (Wikipedia and Gigaword), initializing both CNN and BiLSTM with the same matrix and fine-tuning all model weights on our original training datasets. The token vocabulary is still fitted only on each training split. Missing pretrained words receive deterministic random vectors. The vector file is only required for training; the exported model contains the fitted embedding weights. The settings record the vector file SHA-256, and each task records its matched vocabulary count. This is transfer learning, not a pretrained banking classifier, and improvement must be measured.

In Colab, pull the updated repository, download the approximately 128 MB compressed [Gensim GloVe 100d release](https://github.com/RaRe-Technologies/gensim-data/releases/tag/glove-wiki-gigaword-100), and train a separate run:

```python
from pathlib import Path
import hashlib
import subprocess, sys
import urllib.request

project = Path("/content/ContextIQ")
if not project.exists():
    subprocess.run(["git", "clone", "https://github.com/Brainer-00/ContextIQ.git", str(project)], check=True)
else:
    subprocess.run(["git", "-C", str(project), "pull", "--ff-only"], check=True)
vectors = Path("/content/glove-wiki-gigaword-100.gz")
if not vectors.exists():
    urllib.request.urlretrieve(
        "https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz",
        vectors,
    )
with vectors.open("rb") as file:
    assert hashlib.file_digest(file, "md5").hexdigest() == "40ec481866001177b8cd4cb0df92924f"
subprocess.run([sys.executable, "-u", "-m", "contextiq.train", "--task", "both",
                "--glove", str(vectors), "--output", "runs/glove42"], cwd=project, check=True)
```

Preserve `runs/seed42`. Export and extract the complete `runs/glove42` folder as a separate run. On your local machine:

```powershell
python -m validation.calibrate --root runs/glove42
python -m validation.benchmark --root runs/glove42 --scope
python -m validation.preflight --root runs/glove42
python -m ui.app --root runs/glove42
```

Use the same split and seed to compare the results with the original experiment. The embedding dimension changes from 64 to 100, so this is a comparison of two training configurations, not an isolated test of initialization. Do not select on test scores; evaluate a separate, previously unseen challenge set before the presentation. The new vectors are not a solution to the absence of neutral/other or banking-specific emotion labels. For a banking demo with fewer misleading outputs, prefer intent classification as the main task and treat emotion as a separate general-text experiment unless suitable in-domain annotations are available.

## Is more training needed?

The preserved experiment has early-stopped checkpoints for all four models. Additional epochs with the same configuration are unlikely to resolve the observed validation-loss increases. CNN led both tasks in macro F1, but this is one seed.

For a stronger scientific comparison, repeat the **same protocol** before changing hyperparameters:

```bash
python -m contextiq.train --task both --seed 43
python -m contextiq.train --task both --seed 44
```

Keep seed 42 untouched. Verify that test fingerprints match between the new runs, then compare mean and sample standard deviation of test macro F1 and accuracy across seeds. Report seed 42 as a legacy run without a fingerprint. Repeated seeds measure variability, not out-of-domain accuracy. Do not pick a winning seed by test score.

If banking emotion classification is the eventual product goal, a separately labeled banking-emotion dataset with a neutral/other class would address the current domain and label-set mismatch. It changes the task; treat that as a separate experiment, not an undisclosed augmentation of these results.

## Demo verification

Run the test suite after pulling updates, then try messages that are not in the example list. Include a straightforward banking question, a message with mixed intent, an unrelated topic and unfamiliar words with a banking cue. Check both raw model outputs even if the suggestion is withheld. Test a blank or too-long input and switch between datasets, models, and themes. A review state is an intentional abstention rather than a failed request.

The saved model files do not need to be regenerated for UI or decision-layer updates. If you replace them, use all artifacts from the same run and restart the server so its model cache is refreshed.
