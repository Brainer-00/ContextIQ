# Reference and final backend evaluation (seed 42)

## Banking intent

![Actual training and validation curves](screenshots/training.webp)

The original independently trained heads remain at **91.01% MLP** and **92.14% CNN** raw top-1 accuracy on 3,080 official Banking77 test messages. The following selective classification results measure the verifier and retrieval ranker, not raw neural accuracy. They are measured before the additional live clause and language guards.

| Exact policy | Correct | Wrong | Review | Coverage | Accuracy among accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| V6 balanced | 2,256 | 37 | 787 | 74.45% | 98.39% |
| V7 balanced | 2,428 | 49 | 603 | 80.42% | 98.02% |
| V7 strict (retained V6 exact policy) | 1,313 | 9 | 1,758 | 42.92% | 99.32% |

The new strict ranker candidate reached only 98.57% accepted accuracy and was not adopted. Balanced increases correct output by 172 but accepts 12 additional incorrect exact labels. Strict prioritizes risk reduction.

**Topic fallback:** When exact classification is insufficient, ten broad topics can be returned without claiming an exact class. Combined exact-to-topic and fallback predictions: balanced 2,675 correct, 13 wrong, 392 review (87.27% coverage, 99.52% accepted topic accuracy); strict 2,627 correct, 21 wrong, 432 review (85.97% coverage, 99.21% accepted topic accuracy). Balanced fallback alone: 209 of 211 correct. Topics are easier than 77 fine labels and are never counted as exact correctness.

**Unknowns:** Among 3,705 held-out non-banking and hard-negative examples, both live policy components (exact plus topic) accepted two; rejection 99.95%. Balanced rejected all 105 constructed hard negatives. These counts apply to the particular CLINC/MASSIVE and constructed splits, not arbitrary novel text. The balanced V6 exact policy accepted six unknowns.

**Clause guards:** On 77 held-out pairs of two independently selected banking requests, 76 were rejected by the new clause policy compared with 58 before; one wrong exact suggestion remains. On 77 affect-appended requests the clause experiment produced 59 correct exact, one wrong, 17 review (baseline 54 correct, zero wrong). Additional integrated stress results are recorded separately.

## Emotion

The general lexical classifier trained on 61,523 deduplicated labeled utterances: 42,616 GoEmotions, 15,938 DAIR, 2,969 DailyDialog. The following are held-out **label precision among suggestions**, coverage of messages, and label recall; the general policy does not apply the banking-specific neutral/adaptation overrides.

| Test corpus | Balanced precision | Coverage | Strict precision | Coverage |
| --- | ---: | ---: | ---: | ---: |
| GoEmotions | 87.20% | 42.88% | 92.57% | 22.31% |
| DAIR Emotion | 92.12% | 80.75% | 95.24% | 52.45% |
| DailyDialog | 61.44% | 32.27% | 70.05% | 13.91% |

DailyDialog exposes substantial generalization weakness. On 2,000 balanced held-out EmoWOZ utterances, the task neutral detector alone accepted 676 neutral suggestions, 633 correct and 43 false (93.64% precision, 63.30% neutral recall). This is a detector-level result, not final combined emotion performance. On 746 composed held-out messages, the task adaptation candidate achieved 92.24% label precision at 62.20% coverage versus 68.07% at 37.13% before adaptation. The trained profile is used only for banking-scope balanced inputs with the independent neutral conflict check. The composed benchmark is artificial, not a replacement for real novel banking examples.

## Independent full-system challenge

On 65 authored input cases, 32 supported exact-intent cases, 33 other inputs (including six invalid), and 59 emotion-labeled cases:

| Measure | V6 | V7 |
| --- | ---: | ---: |
| Correct exact intent | 9/32 | 10/32 |
| Incorrect accepted exact intent | 0 | 0 |
| Correct broad topic | — | 13/32 |
| Incorrect accepted broad topic | — | 0 |
| Other inputs rejected for intent | 33/33 | 33/33 |
| Emotion suggestions with no incorrect family | 11/59 | 15/59 |
| Emotion cases with wrong family | 3/59 | 5/59 |
| Emotion review | 45/59 | 39/59 |
| Invalid cases rejected by both branches | 6/6 | 6/6 |

The emotion adapter improves coverage and the number of correct outputs on this natural challenge, but does not reduce false suggestions. Sarcasm and ambiguous expressions remain especially difficult. The low coverage of unfamiliar natural banking requests is not concealed by the high official-dataset accepted accuracy. These results do not justify claiming universal or near-perfect reliability. A larger independently human-labeled banking-emotion and intent corpus would be required to establish that.

The earlier unrestricted clause-based emotion rescue and the new strict intent ranker were rejected because their performance was insufficient. The final general contrast gate is a separately evaluated, more restrictive rule. The final interface should distinguish exact, topic and review; display raw model scores as unverified evidence, not as factual certainty; and avoid inventing emotion when evidence is weak.

## Software verification

The final software verification passed 29 unit tests and 16 dashboard demonstration/regression checks. All 65 natural-challenge cases and 281 transformation-stress cases were rerun; both summaries exactly reproduced the archived final records. The dashboard uses the same weights and decision policies as the CLI. Demonstration checks are smoke tests, not an independent accuracy benchmark.

Machine-readable results in [experiments/v7_seed42](experiments/v7_seed42) distinguish individual stages from complete inference. The dashboard reads the archived metrics separately from live analysis and displays the adopted strict policy rather than the rejected candidate.

### Final integrated transformation stress suite (281 input messages)

| Case group | Exact correct / rejected as expected | Incorrect accepted exact | Exact review | Correct topic / rejected as expected | Incorrect accepted topic |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original held-out examples (77) | 62 | 1 | 14 | 70 | 0 |
| Single character swaps (77) | 43 | 1 | 33 | 58 | 0 |
| Added worry expressions (77) | 61 | 1 | 15 | 68 | 0 |
| Two independent requests (40) | 39 | 1 | 39 | 39 | 1 |
| Other input (10) | 10 | 0 | 10 | 10 | 0 |

The original run before spelling recovery had 40 correct exact and 55 correct topic predictions on the character-swap group; the final dashboard shows the updated counts above. In the worry-expression group, 52 correct fear/worry suggestions, 0 wrong emotion suggestions, and 25 review. These are controlled transformations of held-out banking examples; the expected emotion refers to the appended clause. They are not representative of all spontaneous emotional text.


## Final inference safeguards

The trained neural heads and pretrained checkpoints are unchanged. These additional evaluations measure conservative inference changes, not new raw model accuracy.

| Recovery test | Before | After |
| --- | ---: | ---: |
| Typo variants, 154 held-out messages, correct exact intent | 50 | 83 |
| Wrong accepted typo labels | 0 | 0 |
| Clean comparison, 154 held-out messages, correct exact intent | 126 | 126 |
| New accepted unknowns after recovery, full 3,705-example audit | 0 | 0 |
| Additional correct original Banking77 test messages (3,080 total) | — | 3 |

The typo and clean subset are paired transformations; they must not be added to the 3,080 official test count. The mutated unknown subset (120) retains one pre-existing wrong acceptance, with no additional false acceptance from recovery.

| Emotion corroboration (held-out) | Before | After |
| --- | ---: | ---: |
| Composed support-message label precision | 87.12% | 87.42% |
| Composed message coverage | 66.62% | 62.87% |
| EmoWOZ false neutral suggestions on emotional utterances | 245 | 69 |
| EmoWOZ correct neutral suggestions | 903 | 848 |
| EmoWOZ neutral suggestion precision | 78.66% | 92.48% |

The composed test is synthetic; EmoWOZ only evaluates neutral versus emotional, not the correctness of individual emotion families. The corroboration rule reduces false neutral outputs at the expense of coverage.

A separate 160-message controlled contrast test (80 mixed, 80 emotional plus neutral) produced 105 correct and seven wrong labels before the general mixed-emotion gate; after, 119 correct and seven wrong, with full label-set matches rising from 51 to 65. This is not a universal mixed-emotion guarantee, and the gate is restricted to the general balanced profile.

On the final 65-case natural suite: 10/32 correct exact, zero wrong exact, 13/32 correct topics, zero wrong topic, 33/33 other inputs withheld for intent, 15/59 emotion suggestions with no incorrect family (14 exact sets), five wrong emotion cases and 39 reviews. All six invalid inputs were withheld by both branches. This demonstrates selective reliability, but limited exact coverage and meaningful remaining emotion errors. Do not claim near-perfect unfamiliar-message accuracy.

## Dashboard review behavior

Banking77 has refund-not-showing-up and request-refund classes, but no successful refund receipt class. A statement confirming a refund has arrived should not be forced into either missing-refund label. Similarly, a factual failed-transfer statement without expressed affect may receive no suggested emotion. Strict mode can abstain even when a human sees an explicit emotion, because the selected evidence threshold is not met. These cases are distinct from a verified Neutral prediction. The demo set includes both acceptance and review examples.
