import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow is not installed")
class ModelTests(unittest.TestCase):
    def test_train_and_reload_both_architectures(self):
        import keras
        import tensorflow as tf

        from models import build_model, export_model, fit_vectorizer

        texts = tf.constant(["my card is missing", "my card works", "i need a refund"])
        vectorizer = fit_vectorizer(texts)
        tokens = vectorizer(texts).numpy()
        for architecture in ("cnn", "bilstm"):
            model = build_model(architecture, vectorizer.vocabulary_size(), 2)
            model.train_on_batch(tokens, np.array([0, 1, 0]))
            expected = model(tokens, training=False).numpy()
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "model.keras"
                export_model(model, vectorizer, path)
                actual = keras.models.load_model(path, compile=False)(texts, training=False).numpy()
            self.assertEqual(actual.shape, (3, 2))
            np.testing.assert_allclose(actual.sum(axis=1), 1.0, atol=1e-6)
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
