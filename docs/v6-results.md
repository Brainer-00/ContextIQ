# V6 reference evaluation (seed 42)

## Intent

Official Banking77 test: 3,080 messages. The two original V5 trained heads achieve **91.01% MLP** and **92.14% CNN** raw top-1 accuracy. The new semantic candidate ranking, including the scope screen, yields 91.56% raw correct rate. The verifier is not a higher-accuracy replacement for the CNN; its role is evidence-based selective prediction.

| Policy | Correct suggestions | Wrong suggestions | Review | Coverage | Accuracy among suggestions |
| --- | ---: | ---: | ---: | ---: | ---: |
| V5 consensus | 1,869 | 17 | 1,194 | 61.23% | 99.10% |
| V6 balanced | 2,256 | 37 | 787 | 74.45% | 98.39% |
| V6 strict | 1,313 | 9 | 1,758 | 42.92% | 99.32% |

Balanced provides 387 more correct suggestions than V5 but also 20 more accepted mistakes. Strict avoids eight accepted mistakes relative to V5, with lower coverage. Reviews are not counted as correct.

### Unknown inputs

| Data | Count | V5 rejected | V6 balanced rejected | V6 strict rejected |
| --- | ---: | ---: | ---: | ---: |
| CLINC non-banking | 2,700 | 2,697 | 2,697 | 2,699 |
| MASSIVE non-banking | 900 | 899 | 899 | 900 |
| Generated banking-like negatives | 105 | 96 | 103 | 104 |
| Total | 3,705 | 3,692 | 3,699 | 3,703 |

Near-domain negatives use shared templates with disjoint entities across training, calibration and test; they are not equivalent to a new human-annotated dataset. Rejection of unknowns is not general-domain intent recognition. Results depend on the outside-scope population.

### New handwritten live scenarios

The 83-case suite includes 38 single-label supported intents and 45 inputs expected to be reviewed, including out-of-scope, ambiguous and multi-intent requests. The cases were written before the new evaluation. They are diagnostic examples, not a statistically representative population.

| Policy | Correct known | Wrong known | Known reviewed | Other reviewed |
| --- | ---: | ---: | ---: | ---: |
| V5 | 10/38 | 0/38 | 28/38 | 42/45 |
| V6 balanced | 16/38 | 0/38 | 22/38 | 44/45 |
| V6 strict | 5/38 | 0/38 | 33/38 | 45/45 |

Balanced incorrectly accepted one multi-intent request (lost card plus address change) as address change alone. This supports a limitation of the single-intent design; the system cannot promise to detect every mixed request.

## Emotion

Cross-domain calibration combines GoEmotions' fine-grained and basic pretrained model scores. The test reports label precision among suggestions, not accuracy on every message. GoEmotions is multi-label and subjective. DAIR has six labels; love is grouped with positive emotion according to the GoEmotions family mapping. Neither neutral nor disgust is annotated in DAIR. Upstream checkpoint training exposure to external datasets cannot be fully excluded, so DAIR is an external cross-domain check, not a guaranteed unseen checkpoint-level test.

| Dataset | Messages | Coverage | Correct suggested labels | Wrong suggested labels | Accepted label precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| GoEmotions official test | 5,427 | 39.93% | 1,903 | 269 | 87.62% |
| DAIR Emotion official test | 2,000 | 73.75% | 1,364 | 119 | 91.98% |

The policy does not enable disgust because its development evidence did not meet the support and precision requirements. Native fine-label scores are still reported for inspection. On the new scenarios, 26/78 messages had entirely correct emotion suggestions, 2/78 had wrong suggestions (a factual pet-registration request and sarcasm mistaken for joy), and 50/78 were reviewed. All five expected emotion-review inputs were reviewed. Factual neutral messages account for much of the review rate. These cases demonstrate the limits of the model rather than universal reliability.

The most important outstanding work is a genuinely independent, human-labeled set of short customer messages covering neutral, worried, sarcastic, mixed and ambiguous language. Adding more epochs to the same data cannot establish that this gap has been solved.

## Reproducibility

See [methodology](v6.md). The experiment records preserve validation and test totals, selected thresholds and actual challenge outcomes. The default V6 balanced mode and optional strict intent mode are separate from the V4 dashboard. No current dashboard scores have been changed.

Direct CLI checks include the previous problematic transfer example. Both trained heads still rank a transfer fee first; the semantic ranking moves the recipient-not-received label to first, but the evidence gate abstains. The fine emotion model ranks nervousness highest; its family gate abstains rather than suggesting joy. A separate declined-payment message explicitly expressing anger is correctly suggested as declined card payment and anger. A non-banking message about losing a pet is correctly rejected for banking intent but suggested as sadness. See the recorded live outputs.

Automated test suite: 64 tests run, 61 passed, three skipped because legacy saved weights/datasets or dashboard benchmark files were absent. New V6 tests passed; the live candidate was also exercised with its real weights.

### Rejected semantic emotion experiment

An additional NLI-based emotion evidence calibrator was fitted on 900 development messages from each source and calibrated on another 900 from each. On separately sampled 1,000-message tests from each source, it changed GoEmotions precision from 85.36% to 81.74% (coverage 40.10% to 43.80%), and DAIR precision from 91.90% to 93.85% (coverage 73.80% to 77.90%). This trade-off worsens precision on the more heterogeneous GoEmotions test. The semantic variant is **not enabled** in the final CLI. The experiment and results are preserved under validation and the experiment records, rather than introducing an unproven additional component into production emotion inference.

On a separate 26-message emotion diagnostic holdout, the retained policy produced 14 correct, two wrong and eight reviewed outcomes across 24 labeled messages, versus 12 correct, three wrong and nine reviewed for the semantic experiment. Both rejected the two invalid messages. The two wrong retained suggestions were sarcastic complaints classified as positive emotion; mixed feelings were only partially recognized. In this small diagnostic suite, "correct" means all accepted labels are among the expected labels, not that all expected labels are recovered.
