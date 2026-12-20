# ContextIQ

A deep learning comparison for banking customer intent recognition and text-based emotion classification. The same CNN and BiLSTM architectures are trained independently for each task. The application reports both predictions side by side, with an explicit review state when the models disagree or evidence is weak.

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
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

After training, copy the generated `runs/seed42` directory into the local project and test both models:

```powershell
.\.venv\Scripts\python.exe predict.py "My card payment was declined and I am frustrated"
```

## Command-line experiment

```bash
python train.py --task both
python train.py --task both --seed 43
```

Use `--task intent` or `--task emotion` to run one task at a time. The training script refuses to overwrite existing task directories. Use a fresh `--output` for retraining or changes to settings.

## Outputs

Each experiment creates a settings file, split audit and class counts, fitted model files, label maps, metrics table, per-class reports, confusion matrices, learning curves, comparative metric bars, and misclassified examples. Model exports include the fitted vectorizer so the prediction pipeline accepts raw text. New training runs evaluate the exported model directly on held-out raw text, checking that the artifact used for inference matches the evaluated model.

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
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m ui.app
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser. The app runs on the local machine only and does not transmit messages to external services. The first inference loads the four saved models; subsequent requests reuse them. No training or external AI API is required.

The UI contains the message analyzer, model comparison, training curves with restored checkpoint markers, dataset distributions and split checks, confusion matrices, per-class metrics, and architecture formulas. All experimental data is read from the saved run, not hardcoded. The service checks that class counts, reports, training histories and confusion-matrix accuracy agree with the saved metrics before showing them.

## Prediction limitations

The classifiers are closed-set models, not generative language models. They can still predict incorrect classes, including with high softmax scores. The decision layer is a conservative, **unvalidated heuristic**, not a calibrated classifier: banking intent requires a banking-related term, both models must agree, each leading score must be at least 0.70 and each leading-versus-runner-up margin at least 0.45. Each task also requires at least 60% of non-padding tokens to be recognized by its saved training vocabulary. The latter is an additional heuristic, not an English-language detector or calibrated confidence score. Otherwise the suggested class is withheld and the raw top-three scores are shown for review. The domain check is lexical and can miss valid messages or accept unrelated ones mentioning banking. Emotion predictions describe text patterns, have no neutral label, and are not a determination of a person's actual feelings. Inputs exceeding 48 whitespace-separated words or 2,000 characters are rejected rather than silently truncated. The analyzer normalizes whitespace before inference. Use this as an educational research tool, not automatic customer support routing or financial advice.

The saved test metrics measure the individual trained models, not the agreement-and-abstention rules. A single seed does not establish statistical superiority or generalization to new domains.

## Demo verification

Run the test suite after pulling updates, then try messages that are not in the example list. Include a straightforward banking question, a message with mixed intent, an unrelated topic and unfamiliar words with a banking cue. Check both raw model outputs even if the suggestion is withheld. Test a blank or too-long input and switch between datasets, models, and themes. A review state is an intentional abstention rather than a failed request.

The saved model files do not need to be regenerated for UI or decision-layer updates. If you replace them, use all artifacts from the same run and restart the server so its model cache is refreshed.
