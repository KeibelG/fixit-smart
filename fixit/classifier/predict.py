from dataclasses import dataclass

import tensorflow as tf


@dataclass(frozen=True)
class Prediction:
    category: str
    scores: dict[str, float]
    is_conclusive: bool


def load_model() -> tuple[tf.keras.Model, list[str]]:
    """Load the trained model and its labels without retraining (RF-08)."""
    raise NotImplementedError


def validate_input(text: str) -> str | None:
    """Return an error message when the text is empty or too short (RF-02), otherwise None."""
    raise NotImplementedError


def predict(text: str, model: tf.keras.Model, labels: list[str]) -> Prediction:
    raise NotImplementedError
