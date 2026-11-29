import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from fixit.estimator.config import (
    ARTIFACTS_DIR,
    BATCH_SIZE,
    DATA_PATH,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    HIDDEN_UNITS,
    HISTORY_PLOT_PATH,
    LEARNING_RATE,
    MODEL_PATH,
    SEED,
    TRAINING_INFO_PATH,
)
from fixit.estimator.data import (
    dataset_fingerprint,
    load_splits,
    to_model_inputs,
    to_targets,
)
from fixit.estimator.model import build_model


def plot_history(history: tf.keras.callbacks.History) -> None:
    fig, (ax_mae, ax_rmse) = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history.history["loss"]) + 1)

    ax_mae.plot(epochs, history.history["loss"], label="Entrenamiento", color="#0B1F33")
    ax_mae.plot(epochs, history.history["val_loss"], label="Validación", color="#029404")
    ax_mae.set_title("MAE (USD)")
    ax_mae.set_xlabel("Época")
    ax_mae.legend()

    ax_rmse.plot(epochs, history.history["rmse"], label="Entrenamiento", color="#0B1F33")
    ax_rmse.plot(epochs, history.history["val_rmse"], label="Validación", color="#029404")
    ax_rmse.set_title("RMSE (USD)")
    ax_rmse.set_xlabel("Época")
    ax_rmse.legend()

    fig.tight_layout()
    fig.savefig(HISTORY_PLOT_PATH, dpi=120)
    plt.close(fig)


def save_training_info(history: tf.keras.callbacks.History, split_sizes: dict[str, int]) -> int:
    """`evaluate` uses the dataset hash to make sure it rebuilds the same split the model was trained on."""
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    info = {
        "dataset_sha256": dataset_fingerprint(DATA_PATH),
        "split_sizes": split_sizes,
        "epochs_run": len(history.history["loss"]),
        "best_epoch": best_epoch,
        "best_val_mae": round(float(history.history["val_loss"][best_epoch - 1]), 4),
        "hyperparameters": {
            "seed": SEED,
            "hidden_units": list(HIDDEN_UNITS),
            "learning_rate": LEARNING_RATE,
            "max_epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "loss": "mean_absolute_error",
        },
        "tensorflow_version": tf.__version__,
    }
    TRAINING_INFO_PATH.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return best_epoch


def train() -> tf.keras.Model:
    tf.keras.utils.set_random_seed(SEED)
    train_df, validation_df, test_df = load_splits()
    print(f"Train: {len(train_df)}  Validation: {len(validation_df)}  Test: {len(test_df)}")

    train_inputs = to_model_inputs(train_df)
    model = build_model(train_inputs)
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
    )
    history = model.fit(
        train_inputs,
        to_targets(train_df),
        validation_data=(to_model_inputs(validation_df), to_targets(validation_df)),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stopping],
        verbose=0,
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    plot_history(history)
    split_sizes = {"train": len(train_df), "validation": len(validation_df), "test": len(test_df)}
    best_epoch = save_training_info(history, split_sizes)

    print(f"Epochs run: {len(history.history['loss'])}  Best epoch: {best_epoch}")
    print(f"Best validation MAE: ${history.history['val_loss'][best_epoch - 1]:.2f}")
    print(f"Saved {MODEL_PATH.name}, {HISTORY_PLOT_PATH.name} and {TRAINING_INFO_PATH.name}")
    return model


if __name__ == "__main__":
    train()
