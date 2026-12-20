# V4 seed 42 — measured results

**Recommended task/model pair:** DBpedia-14 entity description classification, MLP versus 1D CNN. Suitable for demonstrating supervised multiclass classification on English descriptions within the 14 defined categories. Not a general-purpose question-answering or out-of-domain detection system.

Both models trained from shared GloVe initialization on 55,994 sampled training descriptions (six duplicates/overlaps removed), with 7,000 validation descriptions. The held-out official test set includes all 70,000 descriptions, 5,000 per category. Titles are excluded. TensorFlow 2.21.0/Keras 3.13.2, CPU, seed 42, eight epochs maximum, best validation-loss weights restored. The score thresholds were selected on validation only and frozen before evaluation.

| Metric | MLP | 1D CNN |
|---|---:|---:|
| Official test accuracy (raw) | 97.30% | **98.15%** |
| Macro F1 (raw) | 97.29% | **98.15%** |
| Known test coverage | 90.38% | **91.82%** |
| Accuracy among accepted known suggestions | 99.41% | **99.67%** |
| Correct accepted / all known inputs | 89.85% | **91.52%** |
| Known false accepted | 374 | **209** |
| Rejection of 500 external test requests | 82.80% | **93.20%** |
| False accepted external test requests | 86 | **34** |
| Authored challenge raw known correct | 40/42 | 40/42 |
| Authored challenge accepted known correct | **38/42** | 33/42 |
| Authored challenge unrelated rejected | 15/20 | **19/20** |
| Trainable + nontrainable parameters | 2,534,894 | 2,565,518 |
| CPU fit duration (this machine only) | **36.97 s** | 77.65 s |

CNN reduces official test classification errors from 1,893 to 1,298 (31.4% relative reduction). The MLP is faster to train and accepts more of the authored known descriptions under its own threshold. Both models incorrectly rank two known challenge descriptions; the fixed policies withhold those cases. CNN also incorrectly suggests Written Work for a procedural report sentence. A high score or model agreement does not establish factual correctness. The external proxy is CLINC150, not a representative sample of all arbitrary text. The challenge was authored before training, is small and is not an independent statistical estimate.

The project uses the CNN as the better classifier on this official test, not as a universal winner. Do not hide raw results or count withheld known descriptions as correct. No additional training is required to demonstrate this controlled comparison, but testing additional independently labeled entity descriptions and external text would be required before claiming broader reliability. This run is one seed; it does not establish statistical significance or universal superiority.

Full saved-run metadata, per-epoch learning curves, class reports, confusion matrices and all 62 challenge results: [run.json](experiments/v4_seed42/run.json), [benchmark.json](experiments/v4_seed42/benchmark.json). The model binaries and downloaded datasets are intentionally excluded from Git. The benchmark JSON was compacted for storage; the recorded run JSON is unchanged. A later export improvement avoids serializing the entire initialization matrix in model configuration; the fitted architecture and initialization values are unchanged. The model save/reload smoke tests pass after this change.

49 regression tests passed; the four V4 tests were also rerun after the export improvement. At the time of this experiment, the dashboard had not yet been migrated. It now reads V4 run artifacts.

## Windows reproduction

Reported by the project owner after training and reloading both models on native Windows with Python UTF-8 mode. The independently reproduced split counts and held-out results closely match the reference run. These figures are from the owner-supplied console logs, not the archived Linux model artifacts.

| Test metric | Windows MLP | Windows CNN |
|---|---:|---:|
| Raw accuracy | 97.2943% | 98.1457% |
| Macro F1 | 97.2921% | 98.1472% |
| Accepted known accuracy | 99.4074% | 99.6717% |
| Known coverage | 90.4029% | 91.8143% |
| External unknown rejection | 82.8% | 93.0% |
| Wrong accepted known | 375 | 211 |
| Wrong accepted external requests | 86 | 35 |

Both models reproduced 40/42 raw correct known challenge inputs. The Windows models have not yet been evaluated with the new consensus rule.

## Conservative suggestion policy

A second decision layer uses the two existing models, not a third trained classifier. It accepts only when both independently pass their locked validation thresholds and suggest the same class. Direct questions ending in a question mark are withheld as an explicit input-format rule. This narrow rule was added after inspecting the new stress cases; its results on those cases are descriptive, not a fresh blind test. Agreement-only results are also retained. Individual raw predictions remain available for academic comparison.

Re-evaluation using the original reference model files:

| Metric | MLP | CNN | Agreement only | Guarded consensus |
|---|---:|---:|---:|---:|
| Known coverage | 90.38% | 91.82% | 87.18% | 87.18% |
| Accepted known accuracy | 99.41% | 99.67% | 99.78% | 99.78% |
| Incorrect known suggestions | 374 | 209 | 134 | 134 |
| External requests rejected | 414/500 | 466/500 | 480/500 | 480/500 |
| Original known challenge correct | 38/42 | 33/42 | 32/42 | 32/42 |
| Original unknown challenge rejected | 15/20 | 19/20 | 19/20 | 19/20 |
| New known stress correct | 25/28 | 19/28 | 19/28 | 19/28 |
| New unsupported stress rejected | 11/20 | 12/20 | 15/20 | 17/20 |

The new 48-case stress suite was authored before running agreement evaluation and not used for model fitting or threshold selection. Both individual models ranked the correct class first on all 28 known descriptions. Consensus withheld nine of those descriptions; it accepted no wrong known label in either authored suite. Three unsupported stress inputs still passed: an instruction to write a novel, a team match result and a currency description. One unsupported procedural report passed the original challenge. Consensus is therefore safer in this experiment, not a general-purpose scope detector, and its lower coverage is intentional. No claim of zero false predictions is justified.

The updated benchmark evidence retains original test metrics, class reports and matrices, and adds the stress cases and two separate consensus evaluations. Existing V4 binaries work without retraining. The Windows training command now fails early with an actionable UTF-8 instruction if the locale cannot support Keras vocabulary export.

The project owner subsequently reproduced the guarded consensus on Windows: 87.2257% coverage, 99.7805% accepted known accuracy, 134 wrong accepted known labels and 480/500 unrelated requests rejected. Both authored suites match the reference consensus counts exactly. Windows regression run: 52 passed, one legacy dataset-cache test skipped.
