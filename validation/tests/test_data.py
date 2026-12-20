import unittest

import pandas as pd

from contextiq.data import prepare_splits, split_fingerprints, text_key


class DataTests(unittest.TestCase):
    def test_normalized_overlap_and_duplicates(self):
        frames = {
            "train": pd.DataFrame({"text": ["HELLO!", "validation", "new", "NEW!", "conflict", "conflict"], "label": [0, 0, 1, 1, 0, 1]}),
            "validation": pd.DataFrame({"text": ["Validation", "hello"], "label": [0, 0]}),
            "test": pd.DataFrame({"text": ["hello"], "label": [0]}),
        }
        splits, audit = prepare_splits(frames)
        self.assertEqual(splits["train"].text.tolist(), ["new"])
        self.assertEqual(splits["validation"].text.tolist(), ["Validation"])
        self.assertEqual(audit["train"]["removed"], 5)

    def test_split_fingerprints_detect_text_and_label_changes(self):
        frame = pd.DataFrame({"text": ["one", "two"], "label": [0, 1]})
        initial = split_fingerprints({"test": frame})
        self.assertEqual(initial, split_fingerprints({"test": frame.copy()}))
        changed = frame.copy()
        changed.loc[0, "label"] = 1
        self.assertNotEqual(initial, split_fingerprints({"test": changed}))
        self.assertNotEqual(initial, split_fingerprints({"test": frame.iloc[::-1]}))

    def test_stratified_split(self):
        frame = pd.DataFrame({"text": [f"sample {i}" for i in range(40)], "label": [i % 2 for i in range(40)]})
        splits, audit = prepare_splits({"train": frame, "test": pd.DataFrame({"text": ["unseen"], "label": [0]})})
        self.assertEqual(audit["train"]["cleaned_before_validation"], 40)
        self.assertEqual(audit["train"]["kept"] + audit["validation"]["kept"], 40)
        self.assertEqual(len(splits["validation"]), 6)
        self.assertEqual(splits["validation"].label.value_counts().to_dict(), {0: 3, 1: 3})
        self.assertFalse(set(splits["train"].text.map(text_key)) & set(splits["validation"].text.map(text_key)))


if __name__ == "__main__":
    unittest.main()
