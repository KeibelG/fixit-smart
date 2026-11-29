import tensorflow as tf


def build_vectorizer(train_texts: list[str]) -> tf.keras.layers.TextVectorization:
    """Vocabulary is adapted on the training split only."""
    raise NotImplementedError


def build_model(vectorizer: tf.keras.layers.TextVectorization) -> tf.keras.Model:
    """Input -> TextVectorization -> Embedding -> GlobalAveragePooling1D -> Dense -> Dropout -> Softmax."""
    raise NotImplementedError
