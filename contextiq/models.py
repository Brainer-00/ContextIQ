import keras
from keras import layers

VOCAB_SIZE = 12000
SEQUENCE_LENGTH = 48
EMBEDDING_DIM = 64


def fit_vectorizer(texts):
    vectorizer = layers.TextVectorization(
        max_tokens=VOCAB_SIZE, output_sequence_length=SEQUENCE_LENGTH,
    )
    vectorizer.adapt(texts)
    return vectorizer


def build_model(architecture, vocab_size, num_classes, embedding_matrix=None):
    tokens = keras.Input(shape=(SEQUENCE_LENGTH,), dtype="int32", name="tokens")
    dim = EMBEDDING_DIM if embedding_matrix is None else embedding_matrix.shape[1]
    initializer = "uniform" if embedding_matrix is None else keras.initializers.Constant(embedding_matrix)
    x = layers.Embedding(vocab_size, dim, embeddings_initializer=initializer,
                         mask_zero=architecture == "bilstm")(tokens)
    if architecture == "cnn":
        x = keras.ops.where(keras.ops.expand_dims(keras.ops.not_equal(tokens, 0), -1), x, 0.0)
        x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
        x = keras.ops.where(keras.ops.expand_dims(keras.ops.not_equal(tokens, 0), -1), x, 0.0)
        x = layers.GlobalMaxPooling1D()(x)
    elif architecture == "bilstm":
        x = layers.Bidirectional(layers.LSTM(32))(x)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(tokens, outputs, name=architecture)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def export_model(model, vectorizer, path):
    text = keras.Input(shape=(), dtype="string", name="text")
    inference_model = keras.Model(text, model(vectorizer(text)))
    inference_model.save(path)
    return inference_model
