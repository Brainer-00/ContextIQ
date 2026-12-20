"""Same token vocabulary and GloVe initialization; two different classifiers."""
import keras
from keras import layers, ops

from contextiq.v4.data import DIM, LENGTH, VOCAB


def vectorizer_for(texts):
    layer = layers.TextVectorization(max_tokens=VOCAB, output_sequence_length=LENGTH)
    layer.adapt(texts)
    return layer


def build(architecture, matrix, classes=14):
    tokens = keras.Input(shape=(LENGTH,), dtype="int32", name="tokens")
    mask = ops.expand_dims(ops.not_equal(tokens, 0), -1)
    embedding = layers.Embedding(len(matrix), DIM, embeddings_initializer="zeros")
    embedded = embedding(tokens)
    embedding.set_weights([matrix])
    embedded = ops.where(mask, embedded, 0.)
    average = ops.sum(embedded, axis=1)/ops.maximum(ops.sum(ops.cast(mask, embedded.dtype), axis=1), 1.)
    if architecture == "mlp":
        maximum = ops.max(ops.where(mask, embedded, -1e6), axis=1)
        maximum = ops.where(ops.any(mask, axis=1), maximum, 0.)
        x = layers.Concatenate()([average, maximum])
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(.25)(x)
        x = layers.Dense(64, activation="relu")(x)
    elif architecture == "cnn":
        branches = [average]
        for width in (3, 5):
            conv = layers.Conv1D(48, width, padding="same", activation="relu")(embedded)
            branches.append(layers.GlobalMaxPooling1D()(ops.where(mask, conv, 0.)))
        x = layers.Concatenate()(branches)
        x = layers.Dense(128, activation="relu")(x)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    x = layers.Dropout(.25)(x)
    output = layers.Dense(classes, activation="softmax")(x)
    model = keras.Model(tokens, output, name=architecture)
    model.compile(optimizer=keras.optimizers.Adam(.001),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
