# V5 reference experiment, seed 42

Measured in Linux on CPU using TensorFlow 2.21.0, Keras 3.13.2, ONNX Runtime 1.32.0, Tokenizers 0.22.1 and NumPy 2.5.5. No claimed perfect predictions. The V4 demo is retained.

## Main comparison: intent

The full official BANKING77 test contains 3,080 known-intent messages. Single-message encoding matches the analyzer's inference procedure.

| Architecture | Live-encoding raw accuracy | Live-encoding macro F1 |
| --- | ---: | ---: |
| MLP | 91.01% | 90.97% |
| 1D CNN | 92.14% | 92.11% |

The CNN performs better by 1.14 percentage points on this run. Cached batch encoding produced 91.27% and 92.40% raw accuracy respectively. The singleton audit is the more relevant result for interactive inference.

| Strict consensus outcome | Count |
| --- | ---: |
| Correct suggested intent | 1,869 |
| Wrong suggested intent | 17 |
| Needs review | 1,194 |
| Total known test | 3,080 |

Accepted accuracy = 1,869 / 1,886 = **99.10%**, coverage = 1,886 / 3,080 = **61.23%**, and correct rate over all known test messages = **60.68%**. Of the 2,700 selected unfamiliar CLINC150 test messages, 2,697 were rejected (99.89%); the remaining 3 were incorrectly accepted. This is conditional on the selected unfamiliar dataset, not a universal rejection guarantee.

Strict thresholds selected on singleton validation: both models' leading score at least 0.95, both leading classes equal, and scope score at least 0.5. Validation accepted 911 of 1,495 known examples, 905 correctly, and rejected 1,799 of 1,800 unfamiliar examples.

## Sentiment

| Model | Raw accuracy (12,284 TweetEval test rows) | Macro F1 |
| --- | ---: | ---: |
| Trained MLP | 62.24% | 62.41% |
| Trained CNN | 63.55% | 63.32% |
| External pretrained Twitter-RoBERTa | 72.31% | 72.27% |

The two student-trained sentiment heads are not recommended as the primary sentiment classifier. The external model's strict confidence policy was selected on validation with a target of 95% accepted accuracy. On the official test, it accepted 2,347 rows, correctly classified 2,174 and misclassified 173 (92.63% accepted accuracy, 19.11% coverage). It fell short of the validation target on test. A separate deterministic singleton sample of 1,000 official test rows gave 72.80% raw accuracy; 169 correct and 10 wrong out of 179 accepted (94.41% accepted accuracy, 17.90% coverage). This sample is not the full test. The pretrained model is supplementary, not a substitute for the two-architecture comparison.

## Challenging live inputs

The first 109-case suite was used during development. The 42-case follow-up suite was written after the pilot. Both are small, author-labeled scenario sets and were reused as regression tests; neither is a blinded third-party evaluation. Class-label expectations are sometimes subjective (e.g. mixed sentiment, completed vs pending banking actions), and reported misses are retained rather than relabeled to match the model.

| Suite | Intent correct / known | Incorrect known | Known reviewed | Expected reviews correctly withheld |
| --- | ---: | ---: | ---: | ---: |
| Development (109) | 24/57 | 1 | 32 | 49/52 |
| Follow-up (42) | 10/20 | 0 | 10 | 22/22 |

| Suite | Pretrained sentiment correct / known | Incorrect known | Known reviewed | Expected reviews correctly withheld |
| --- | ---: | ---: | ---: | ---: |
| Development | 41/96 | 0 | 55 | 11/13 |
| Follow-up | 13/37 | 0 | 24 | 5/5 |

There are still difficult failures: in the first suite both intent heads confused physical-card activation with card linking, and three unsupported requests passed the strict scope policy. The transfer example from the earlier demo ("My transfer was successful, but the receiving person didn't get the transfer amount, I am worried") returned review for intent and sentiment; both intent heads incorrectly ranked transfer fee first, while the sentiment models ranked negative first. The suggestion policy did not present those ranks as verified classifications. No generative answer is produced.

The official test datasets remained outside fitting and threshold selection, but their results were inspected during iterative development. The next independent evaluation should collect new, independently labeled customer-support paraphrases, near-domain negatives and mixed/neutral sentiment from outside these datasets. More epochs alone do not solve these gaps.

The complete reference run, class-level metrics, confusion matrices and scenario results are in the experiment records. The broad repository test suite ran 57 tests, 54 passed and 3 skipped due to unavailable legacy artifacts/cache. All seven V5 unit tests passed. The saved V5 heads were reloaded and checked on actual benchmark and CLI inputs.
