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

49 regression tests passed; the four V4 tests were also rerun after the export improvement. The UI remains unchanged and is not connected to V4; use its CLI until the dashboard is deliberately migrated.
