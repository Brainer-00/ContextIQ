# ContextIQ

A deep learning comparison for banking customer intent recognition and text-based emotion classification. The same CNN and BiLSTM architectures are trained independently for each task. The final application will report both predictions side by side.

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

Use Python 3.12.

```powershell
py -3.12 -m venv .venv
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

Use `--task intent` or `--task emotion` to run one task at a time. Use a fresh `--output` for changes to training settings.

## Outputs

Each experiment creates a settings file, split audit and class counts, fitted model files, label maps, metrics table, per-class reports, confusion matrices, learning curves, comparative metric bars, and misclassified examples. Model exports include the fitted vectorizer so the prediction pipeline accepts raw text.

Training and evaluation results will be recorded only after running the experiments. Streamlit and cloud deployment are intentionally deferred.
