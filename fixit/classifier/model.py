import tensorflow as tf

from fixit.classifier.config import (
    DENSE_UNITS,
    DROPOUT_RATE,
    EMBEDDING_DIM,
    LABELS,
    LEARNING_RATE,
    MAX_TOKENS,
    SEQUENCE_LENGTH,
)


@tf.keras.utils.register_keras_serializable(package="fixit")
def normalize_text(text: tf.Tensor) -> tf.Tensor:
    """Lowercase and strip accents and punctuation.

    Users often write without accents ("esta" for "está"), so both spellings
    must map to the same token. Registered so the saved model can be loaded.
    """
    text = tf.strings.lower(text, encoding="utf-8")
    text = tf.strings.regex_replace(text, "[áà]", "a")
    text = tf.strings.regex_replace(text, "[éè]", "e")
    text = tf.strings.regex_replace(text, "[íì]", "i")
    text = tf.strings.regex_replace(text, "[óò]", "o")
    text = tf.strings.regex_replace(text, "[úùü]", "u")
    text = tf.strings.regex_replace(text, "[^a-zñ0-9\\s]", " ")
    return tf.strings.strip(tf.strings.regex_replace(text, "\\s+", " "))


def build_vectorizer(train_texts: list[str]) -> tf.keras.layers.TextVectorization:
    """The vocabulary is adapted on the training split only."""
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=MAX_TOKENS,
        output_sequence_length=SEQUENCE_LENGTH,
        standardize=normalize_text,
    )
    vectorizer.adapt(tf.constant(train_texts))
    return vectorizer


def build_model(vectorizer: tf.keras.layers.TextVectorization) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(1,), dtype=tf.string, name="texto")
    x = vectorizer(inputs)
    x = tf.keras.layers.Embedding(
        input_dim=vectorizer.vocabulary_size(),
        output_dim=EMBEDDING_DIM,
        mask_zero=True,
    )(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dense(DENSE_UNITS, activation="relu")(x)
    x = tf.keras.layers.Dropout(DROPOUT_RATE)(x)
    outputs = tf.keras.layers.Dense(len(LABELS), activation="softmax", name="scores")(x)

    model = tf.keras.Model(inputs, outputs, name="fixit_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
