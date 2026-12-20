"""Comparable CNN and BiLSTM using the same vectorizer and embedding dimensions."""
import keras
from keras import layers, ops

VOCAB = 20000
LENGTH = 64
DIM = 100


def vectorizer_for(texts):
    vectorizer = layers.TextVectorization(max_tokens=VOCAB, output_sequence_length=LENGTH)
    vectorizer.adapt(texts)
    return vectorizer


def build_model(architecture, vocab_size, classes, multilabel, embedding_matrix):
    tokens = keras.Input(shape=(LENGTH,), dtype="int32", name="tokens")
    embedding = layers.Embedding(vocab_size, DIM, mask_zero=architecture == "bilstm",
                                 embeddings_initializer=keras.initializers.Constant(embedding_matrix))
    x = embedding(tokens)
    if architecture == "cnn":
        mask = ops.expand_dims(ops.not_equal(tokens, 0), -1)
        x = ops.where(mask, x, 0.0)
        features = []
        for width in (3, 5):
            branch = layers.Conv1D(64, width, padding="same", activation="relu")(x)
            branch = ops.where(mask, branch, 0.0)
            features.append(layers.GlobalMaxPooling1D()(branch))
        x = layers.Concatenate()(features)
    elif architecture == "bilstm":
        x = layers.Bidirectional(layers.LSTM(64))(x)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    output = layers.Dense(classes, activation="sigmoid" if multilabel else "softmax")(x)
    model = keras.Model(tokens, output, name=architecture)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss="binary_crossentropy" if multilabel else "sparse_categorical_crossentropy")
    return model
