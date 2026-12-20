# Presentation checklist

Complete these steps while connected to the internet, not immediately before class.

1. Open PowerShell in the repository with the virtual environment active.
2. Run `git pull origin main`.
3. Run `python -m unittest discover -s validation/tests -v`.
4. Run `python -m validation.calibrate` to fit and select the optional banking scope filter. This does not retrain CNN or BiLSTM. If no policy qualifies, use the original rule and inspect its measured results.
5. Run `python -m validation.benchmark --scope`, then `python -m validation.preflight`. Inspect coverage, wrong suggestions and non-banking false acceptance. Do not treat a passing artifact check as perfect prediction accuracy.
6. Run `python -m ui.app` and open http://127.0.0.1:8000. Test pages, both themes, a few new in-domain messages and a non-banking message. Close and restart before class; keep the same saved run and software environment.

On presentation day, only the last command and browser are required. Back up the entire `runs/seed42` directory, including the optional policy and benchmark results. No dataset downloads or internet calls are required for local inference.

## Explain the results

- The two architectures are 1D CNN and bidirectional LSTM, both trained from scratch on each dataset. Short local word patterns can help CNN classify banking requests; this experiment found CNN also had the higher macro F1 in both tasks. Another seed or dataset may differ.
- BANKING77 has 77 intents. Emotion has six labels and no neutral label. The emotion model was trained on social media text rather than banking conversations, so its result describes a text pattern, not a person's actual feeling.
- Test accuracy measures the original classifier over all test examples. Suggested accuracy measures only messages where the review rules provide a class. Coverage is the fraction that received a suggestion. Always report the two together.
- Review is an intentional abstention. The raw softmax candidates are still visible. A high score or agreement is not proof that a label is right.
- The optional scope filter only distinguishes likely banking from selected other topics. It is auxiliary, not another architecture in the Deep Learning comparison. Its thresholds are chosen on validation data, and the held-out results are separate.
- If an unfamiliar or ambiguous request is misclassified, explain that the models learn statistical patterns, cannot guarantee semantic understanding, and are not a production banking system. Do not change rules during the demonstration to make particular examples pass.

For a stronger experiment later, repeat the same neural training protocol on additional seeds and use macro F1 means and standard deviations. If the actual goal becomes banking-specific emotion, gather a separately labeled in-domain dataset with neutral/other and mixed-emotion examples.
