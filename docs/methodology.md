# Methodology

## Main experiment: 77 banking intents

[Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) contains 10,003 original training messages and 3,080 official test messages. A stratified seed-42 split of the original training data provides 8,451 retained training examples and 1,495 validation examples after normalized overlap/conflict removal. Training-only spelling and affective variations bring the fit set to 15,500; the official test is not augmented for the primary comparison.

Both classifiers receive the same frozen, quantized [MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) contextual token representations (64 tokens, 384 features). Padding and special tokens are masked. The **MLP** pools token means and maxima and applies dense layers (128, 64); the **CNN** projects tokens to 64 channels, applies parallel 1D convolutions of widths 3 and 5, and pools maxima alongside mean features. Both use dropout, a 77-class softmax, sparse categorical cross-entropy, Adam with initial learning rate 0.001 and validation-loss early stopping.

This is a comparison of two student-trained neural heads on the same dataset, not a comparison of the pretrained components or a claim that CNN is universally better. CNN can handle text through convolution along the token axis.

## Intent inference

1. Reject malformed, confidently non-English, or overly long inputs.
2. Obtain both neural head scores and screen banking scope using logistic regression trained on Banking77 and selected [CLINC150](https://github.com/clinc/oos-eval) non-banking/unsupported requests.
3. Rank proposed classes using both heads, contextual similarity to descriptions and labeled training examples, and a frozen [NLI MiniLM](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768) verifier. The retrieval index contains 15,500 training examples; fitting and threshold selection use validation partitions.
4. Inspect separate clauses for conflicting requests and avoid choosing arbitrarily. If exact evidence is insufficient, use an independently fitted topic policy only when both heads support the broader group.
5. In balanced mode only, a review may be re-examined with conservative one-edit spelling corrections from training vocabulary. Accept only if both heads agree with the corrected exact suggestion, rank and scope thresholds pass, and no conflict is detected. Record the normalized text. Do not override accepted original predictions.

Exact, topic and review are distinct outcomes. Strict and balanced thresholds are separately selected for their intended tradeoffs. Out-of-scope classification is evaluated on CLINC and English [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive), plus authored hard negatives. Rejecting those splits does not prove rejection of every unfamiliar input.

## Expressed emotion

Independent pretrained [GoEmotions RoBERTa](https://huggingface.co/SamLowe/roberta-base-go_emotions-onnx) and [basic emotion DistilRoBERTa](https://huggingface.co/onnx-community/emotion-english-distilroberta-base-ONNX) checkpoints provide evidence. A trained word/character model combines real labeled text from GoEmotions, [DAIR Emotion](https://huggingface.co/datasets/dair-ai/emotion) and [DailyDialog](https://huggingface.co/datasets/DeepPavlov/daily_dialog). Families are anger/frustration, disgust, fear/worry, joy, neutral, sadness/disappointment and surprise/curiosity. These are broad families, not diagnoses.

A separate neutral detector uses [EmoWOZ](https://huggingface.co/datasets/ConvLab/emowoz) neutral/emotional dialogue labels. Banking-scope balanced messages also use task-adapted lexical evidence trained on source emotion utterances composed with neutral support messages. Require independent general emotion evidence and stronger specialist corroboration before returning neutral. Neutral is incompatible with simultaneous emotional suggestions. On general non-banking balanced messages joined by a single contrast conjunction, an independently supported second family can be added only when both clauses and the full message satisfy the contrast gate. Strict mode does not use that rescue. Mixed and implicit emotion, sarcasm and negation remain challenging.

All pretrained and run model assets are pinned and checksum-verified; the legacy artifact format is retained. Data revisions and hashes are in `contextiq/data.py`, `contextiq/assets.py`, `training/` and the validation scripts. The upstream exposure of pretrained checkpoints to benchmark material cannot be fully established. EmoWOZ is licensed for noncommercial academic use (CC BY-NC 4.0); review upstream terms before commercializing or redistributing derived assets.

## Presentation interpretation

Accuracy = correct raw classifications / known examples. Macro F1 gives each class equal weight. Selective coverage = accepted / total. Accepted accuracy = correct / accepted, not overall accuracy. Unknown rejection = reviewed unknowns / unknowns. Emotion permits multiple labels: label precision is correct suggested families / all suggested families. A review is an abstention, not a correct labeled prediction.
