import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf

from fixit.categories import CATEGORIES, CATEGORY_NAMES
from fixit.estimator.catalog import (
    COMPLEXITY_LEVELS,
    DURATION_STEP_MINUTES,
    REPAIR_TYPES_BY_ID,
    URGENCY_LEVELS,
    format_duration,
)
from fixit.estimator.config import CATEGORICAL_FEATURES, MODEL_PATH, NUMERIC_FEATURE

PriceModel = Callable[[dict[str, tf.Tensor]], tf.Tensor]


class InvalidPredictionError(RuntimeError):
    """The model returned a value that cannot be shown as a price (RF-09)."""


@dataclass(frozen=True)
class ServiceRequest:
    category: str | None
    repair_type: str | None
    complexity: str | None
    urgency: str | None
    duration_min: float | None


@dataclass(frozen=True)
class PriceEstimate:
    amount_usd: float
    request: ServiceRequest


def validate_request(request: ServiceRequest) -> str | None:
    """Return a user-facing error message, or None when the request is inside the training domain (RF-04)."""
    if not request.category:
        return "Selecciona la categoría del servicio."
    if request.category not in CATEGORIES:
        return "La categoría seleccionada no es válida."
    if not request.repair_type:
        return "Selecciona el tipo de reparación."
    repair = REPAIR_TYPES_BY_ID.get(request.repair_type)
    if repair is None or repair.category != request.category:
        category = CATEGORY_NAMES[request.category]
        return f"El tipo de reparación no corresponde a {category}. Selecciona uno de la lista."
    if request.complexity not in COMPLEXITY_LEVELS:
        return "Selecciona la complejidad del trabajo."
    if request.urgency not in URGENCY_LEVELS:
        return "Selecciona la urgencia del servicio."
    if request.duration_min is None or not math.isfinite(request.duration_min) or request.duration_min <= 0:
        return "Indica la duración aproximada del trabajo."
    if request.duration_min != int(request.duration_min) or int(request.duration_min) % DURATION_STEP_MINUTES:
        return f"La duración debe ir en pasos de {DURATION_STEP_MINUTES} minutos."
    if not repair.min_minutes <= request.duration_min <= repair.max_minutes:
        return (
            f"Para {repair.name.lower()} la duración admitida es de {format_duration(repair.min_minutes)} "
            f"a {format_duration(repair.max_minutes)}. Corrige el valor para obtener una estimación."
        )
    return None


def to_tensors(request: ServiceRequest) -> dict[str, tf.Tensor]:
    values = {
        "categoria": request.category,
        "tipo_reparacion": request.repair_type,
        "complejidad": request.complexity,
        "urgencia": request.urgency,
    }
    tensors = {name: tf.constant([[values[name]]], dtype=tf.string) for name in CATEGORICAL_FEATURES}
    tensors[NUMERIC_FEATURE] = tf.constant([[float(request.duration_min)]], dtype=tf.float32)
    return tensors


def compile_inference(model: tf.keras.Model) -> PriceModel:
    """Trace the model once into a graph; see fixit.classifier.predict.compile_inference."""
    signature = {name: tf.TensorSpec(shape=[None, 1], dtype=tf.string, name=name) for name in CATEGORICAL_FEATURES}
    signature[NUMERIC_FEATURE] = tf.TensorSpec(shape=[None, 1], dtype=tf.float32, name=NUMERIC_FEATURE)

    @tf.function(input_signature=[signature], autograph=False)
    def infer(inputs: dict[str, tf.Tensor]) -> tf.Tensor:
        return model(inputs, training=False)

    return infer


class PriceEstimator:
    def __init__(self, model: PriceModel) -> None:
        self.model = model

    @classmethod
    def load(cls, model_path: Path = MODEL_PATH) -> "PriceEstimator":
        """Load the trained regression model without retraining."""
        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path.name} not found. Train it first with: python -m fixit.estimator.train"
            )
        estimator = cls(compile_inference(tf.keras.models.load_model(model_path)))
        estimator.model(to_tensors(ServiceRequest("plomeria", "fuga", "media", "normal", 60)))
        return estimator

    def estimate(self, request: ServiceRequest) -> PriceEstimate:
        """The price always comes from the model; out-of-domain inputs are rejected, never extrapolated."""
        error = validate_request(request)
        if error:
            raise ValueError(error)
        raw = float(np.asarray(self.model(to_tensors(request))).reshape(-1)[0])
        if not math.isfinite(raw) or raw <= 0:
            raise InvalidPredictionError(f"The model returned an invalid price: {raw}")
        return PriceEstimate(amount_usd=round(raw, 2), request=request)
