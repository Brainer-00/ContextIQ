import gzip
import tempfile
import unittest
from pathlib import Path

import numpy as np

from contextiq.embeddings import glove_matrix


class EmbeddingTests(unittest.TestCase):
    def test_matched_and_unmatched_words(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "glove.gz"
            with gzip.open(path, "wt", encoding="utf-8") as file:
                file.write("3 100\n")
                file.write("card " + " ".join(["0.25"] * 100) + "\n")
                file.write("refund " + " ".join(["-0.5"] * 100) + "\n")
            vocab = ["", "[UNK]", "refund", "card", "unseen", "3"]
            matrix, count = glove_matrix(vocab, path)
            self.assertEqual(count, 2)
            self.assertEqual(matrix.shape, (6, 100))
            np.testing.assert_array_equal(matrix[0], np.zeros(100))
            np.testing.assert_allclose(matrix[2], -0.5)
            np.testing.assert_allclose(matrix[3], 0.25)
            np.testing.assert_array_equal(matrix, glove_matrix(vocab, path)[0])
            with self.assertRaises(ValueError):
                glove_matrix(["", "[UNK]", "other"], path)

    def test_invalid_vector(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "glove.txt"
            path.write_text("card 0.1 0.2\n")
            with self.assertRaisesRegex(ValueError, "Invalid 100-dimensional"):
                glove_matrix(["", "[UNK]", "card"], path)
