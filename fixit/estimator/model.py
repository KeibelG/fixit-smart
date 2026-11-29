import tensorflow as tf

from fixit.estimator.config import (
    CATEGORICAL_FEATURES,
    HIDDEN_UNITS,
    LEARNING_RATE,
    NUMERIC_FEATURE,
)


def build_model(train_inputs: dict[str, tf.Tensor]) -> tf.keras.Model:
    """Inputs -> StringLookup one-hot + Normalization -> Concatenate -> Dense 64 -> Dense 32 -> Dense 1.

    Lookups and normalization are adapted on the training split only.
    """
    inputs: dict[str, tf.keras.Input] = {}
    encoded: list[tf.Tensor] = []

    for name in CATEGORICAL_FEATURES:
        inputs[name] = tf.keras.Input(shape=(1,), dtype=tf.string, name=name)
        lookup = tf.keras.layers.StringLookup(output_mode="one_hot", name=f"{name}_one_hot")
        lookup.adapt(train_inputs[name])
        encoded.append(lookup(inputs[name]))

    inputs[NUMERIC_FEATURE] = tf.keras.Input(shape=(1,), dtype=tf.float32, name=NUMERIC_FEATURE)
    normalization = tf.keras.layers.Normalization(axis=None, name=f"{NUMERIC_FEATURE}_normalized")
    normalization.adapt(train_inputs[NUMERIC_FEATURE])
    encoded.append(normalization(inputs[NUMERIC_FEATURE]))

    x = tf.keras.layers.Concatenate(name="service_features")(encoded)
    for units in HIDDEN_UNITS:
        x = tf.keras.layers.Dense(units, activation="relu")(x)
    output = tf.keras.layers.Dense(1, name="precio_usd")(x)

    model = tf.keras.Model(inputs, output, name="fixit_price_estimator")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="mean_absolute_error",
        metrics=[tf.keras.metrics.RootMeanSquaredError(name="rmse")],
    )
    return model
