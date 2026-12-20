# V3 seed 42 — recorded benchmark

Status: **not presentation-ready for arbitrary unseen intent phrasing.** The run is a measurable improvement over the previous intent models, but does not meet the challenge and coverage targets.

Both SLP and MLP were trained locally on CPU using scikit-learn 1.8.0. The selected shared recipe (chosen on validation only) was augmented: 15,180 original training rows, 122 authored OOS examples, 2,993 synthetic typo variants and 577 repeated OOS rows = 18,872 effective training rows. The second normalization audit removed seven cross-split training overlaps and two training duplicates. The official test has 5,500 examples; validation has 3,095. All four candidate fits used the 25-iteration budget and reported a convergence warning; weights were still saved and successfully reloaded.

## Official held-out test

| Metric | V2 CNN (archived) | V2 BiLSTM (archived) | V3 SLP | V3 MLP |
|---|---:|---:|---:|---:|
| Known-intent raw accuracy | 90.89% | 90.09% | 92.24% | 92.18% |
| Overall raw accuracy | 83.22% | 82.67% | 86.95% | 85.20% |
| Raw macro F1 | 86.49% | 85.86% | 89.30% | 88.16% |
| Accepted prediction accuracy | 94.20% | 92.51% | 96.29% | 94.31% |
| Supported coverage | 86.47% | 86.73% | 86.00% | 89.73% |
| OOS rejection | 87.30% | 82.90% | 93.70% | 87.10% |
| Wrong accepted suggestions | 233 | 305 | 146 | 237 |

Historical V2 results use the same official test set but a different training representation and policy. The V3 comparison is controlled between SLP and MLP; comparison to V2 is between different experimental pipelines.

## Newly authored V3 challenge set

| Result | SLP | MLP |
|---|---:|---:|
| Correct accepted known intents | 21/40 | 22/40 |
| Wrong accepted known intents | 0/40 | 1/40 |
| Withheld known intents | 19/40 | 17/40 |
| Raw leading class correct (known) | 33/40 | 31/40 |
| OOS rejected | 20/20 | 20/20 |

These examples do not overlap the training data by normalized text, but were authored within the project, not independently annotated or representative of all deployment traffic. Review is not counted as a correct known prediction.

A paired stress test on 4,291 altered official examples found raw known-intent accuracy falling from 92.39% to 88.08% for SLP and from 92.16% to 88.23% for MLP after single-character transpositions. These are synthetic perturbations.

**Interpretation:** SLP provides the better measured raw accuracy and safer acceptance behavior on the official test; MLP accepts more valid requests but also makes more mistakes. The result does not establish superiority across seeds, and neither model consistently handles novel paraphrases. Simply loosening the confidence rule would hide the remaining weakness. No UI integration was performed. Next experiment should improve semantic features, not repeatedly tune against these challenge examples. New human-written, independently reviewed challenges are necessary for any final deployment claim.
