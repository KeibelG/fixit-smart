import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from fixit.classifier.config import (
    ARTIFACTS_DIR,
    BATCH_SIZE,
    DATA_PATH,
    DENSE_UNITS,
    DROPOUT_RATE,
    EARLY_STOPPING_PATIENCE,
    EMBEDDING_DIM,
    EPOCHS,
    HISTORY_PLOT_PATH,
    LABELS,
    LABELS_PATH,
    LEARNING_RATE,
    MAX_TOKENS,
    MODEL_PATH,
    SEED,
    SEQUENCE_LENGTH,
    TRAINING_INFO_PATH,
)
from fixit.classifier.data import dataset_fingerprint, encode_labels, load_splits
from fixit.classifier.model import build_model, build_vectorizer


def to_inputs(texts: list[str]) -> tf.Tensor:
    return tf.constant(np.array(texts, dtype=object).reshape(-1, 1))


def plot_history(history: tf.keras.callbacks.History) -> None:
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history.history["loss"]) + 1)

    ax_acc.plot(epochs, history.history["accuracy"], label="Entrenamiento", color="#0B1F33")
    ax_acc.plot(epochs, history.history["val_accuracy"], label="Validación", color="#1E9E2F")
    ax_acc.set_title("Accuracy")
    ax_acc.set_xlabel("Época")
    ax_acc.legend()

    ax_loss.plot(epochs, history.history["loss"], label="Entrenamiento", color="#0B1F33")
    ax_loss.plot(epochs, history.history["val_loss"], label="Validación", color="#1E9E2F")
    ax_loss.set_title("Pérdida")
    ax_loss.set_xlabel("Época")
    ax_loss.legend()

    fig.tight_layout()
    fig.savefig(HISTORY_PLOT_PATH, dpi=120)
    plt.close(fig)


def save_labels() -> None:
    mapping = {str(i): label for i, label in enumerate(LABELS)}
    LABELS_PATH.write_text(json.dumps(mapping, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save_training_info(history: tf.keras.callbacks.History, split_sizes: dict[str, int]) -> int:
    """`evaluate` uses the dataset hash to make sure it rebuilds the same split the model was trained on."""
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    info = {
        "dataset_sha256": dataset_fingerprint(DATA_PATH),
        "split_sizes": split_sizes,
        "epochs_run": len(history.history["loss"]),
        "best_epoch": best_epoch,
        "best_val_loss": round(float(history.history["val_loss"][best_epoch - 1]), 4),
        "best_val_accuracy": round(float(history.history["val_accuracy"][best_epoch - 1]), 4),
        "hyperparameters": {
            "seed": SEED,
            "max_tokens": MAX_TOKENS,
            "sequence_length": SEQUENCE_LENGTH,
            "embedding_dim": EMBEDDING_DIM,
            "dense_units": DENSE_UNITS,
            "dropout_rate": DROPOUT_RATE,
            "learning_rate": LEARNING_RATE,
            "max_epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        },
        "tensorflow_version": tf.__version__,
    }
    TRAINING_INFO_PATH.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return best_epoch


def train() -> tf.keras.Model:
    tf.keras.utils.set_random_seed(SEED)
    train_df, validation_df, test_df = load_splits()
    print(f"Train: {len(train_df)}  Validation: {len(validation_df)}  Test: {len(test_df)}")

    train_texts = train_df["texto"].tolist()
    model = build_model(build_vectorizer(train_texts))

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
    )
    history = model.fit(
        to_inputs(train_texts),
        encode_labels(train_df["categoria"]),
        validation_data=(
            to_inputs(validation_df["texto"].tolist()),
            encode_labels(validation_df["categoria"]),
        ),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stopping],
        verbose=2,
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    save_labels()
    plot_history(history)
    split_sizes = {"train": len(train_df), "validation": len(validation_df), "test": len(test_df)}
    best_epoch = save_training_info(history, split_sizes)

    print(f"Best epoch: {best_epoch}  val_accuracy: {history.history['val_accuracy'][best_epoch - 1]:.3f}")
    print(f"Saved {MODEL_PATH.name}, {LABELS_PATH.name}, {HISTORY_PLOT_PATH.name} and {TRAINING_INFO_PATH.name}")
    return model


if __name__ == "__main__":
    train()
