"""Trainable MLP and 1D CNN heads over identical frozen token features."""

import keras
from keras import layers, ops

from .encoder import LENGTH, DIM

ARCHITECTURES = ("mlp", "cnn")


def build(architecture, classes):
    inputs = keras.Input((LENGTH, DIM), name="contextual_tokens")
    mask = ops.any(ops.not_equal(inputs, 0), axis=-1, keepdims=True)
    tokens = layers.LayerNormalization(center=False, scale=False)(inputs)
    tokens = ops.where(mask, tokens, 0.0)
    mean = ops.sum(tokens, axis=1) / ops.maximum(
        ops.sum(ops.cast(mask, tokens.dtype), axis=1), 1.0
    )
    if architecture == "mlp":
        maximum = ops.max(ops.where(mask, tokens, -1e6), axis=1)
        maximum = ops.where(ops.any(mask, axis=1), maximum, 0.0)
        x = layers.Concatenate()([mean, maximum])
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(0.25)(x)
        x = layers.Dense(64, activation="relu")(x)
    elif architecture == "cnn":
        projected = layers.Dense(64, activation="relu")(tokens)
        projected = ops.where(mask, projected, 0.0)
        branches = [mean]
        for width in (3, 5):
            conv = layers.Conv1D(32, width, padding="same", activation="relu")(
                projected
            )
            branches.append(layers.GlobalMaxPooling1D()(ops.where(mask, conv, 0.0)))
        x = layers.Concatenate()(branches)
        x = layers.Dense(128, activation="relu")(x)
    else:
        raise ValueError("Unknown architecture")
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name=architecture)
    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
