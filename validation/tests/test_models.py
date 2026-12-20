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

        from contextiq.models import build_model, export_model, fit_vectorizer
        from contextiq.predict import predict_task

        texts = tf.constant(["my card is missing", "my card works", "i need a refund"])
        vectorizer = fit_vectorizer(texts)
        tokens = vectorizer(texts).numpy()
        exported = {}
        for architecture in ("cnn", "bilstm"):
            model = build_model(architecture, vectorizer.vocabulary_size(), 2)
            model.train_on_batch(tokens, np.array([0, 1, 0]))
            expected = model(tokens, training=False).numpy()
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "model.keras"
                export_model(model, vectorizer, path)
                loaded = keras.models.load_model(path, compile=False)
                actual = loaded(texts, training=False).numpy()
                np.testing.assert_allclose(loaded.predict(texts, verbose=0), expected, rtol=1e-5, atol=1e-6)
                fitted_vectorizer = next(layer for layer in loaded.layers if isinstance(layer, keras.layers.TextVectorization))
                exported[architecture] = (loaded, ["first", "second"], fitted_vectorizer)
            self.assertEqual(actual.shape, (3, 2))
            np.testing.assert_allclose(actual.sum(axis=1), 1.0, atol=1e-6)
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

        scores, coverage = predict_task(exported, ["my card works", "my card xyzqqq"])
        self.assertEqual(scores["cnn"].shape, (2, 2))
        self.assertEqual(scores["bilstm"].shape, (2, 2))
        np.testing.assert_allclose(coverage, [1.0, 2 / 3])

    def test_pretrained_embedding_initialization(self):
        from contextiq.models import build_model

        matrix = np.random.default_rng(42).normal(size=(7, 100)).astype("float32")
        for architecture in ("cnn", "bilstm"):
            model = build_model(architecture, 7, 2, matrix)
            embedding = next(layer for layer in model.layers if layer.__class__.__name__ == "Embedding")
            np.testing.assert_allclose(embedding.get_weights()[0], matrix)
            self.assertTrue(embedding.trainable)
            model.train_on_batch(np.array([[2, 3] + [0] * 46]), np.array([1]))
