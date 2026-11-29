import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import tensorflow as tf

from fixit.classifier.config import (
    CONFIDENCE_THRESHOLD,
    LABELS_PATH,
    MAX_CHARS,
    MIN_WORDS,
    MODEL_PATH,
)
from fixit.classifier.model import normalize_text

# Softmax always distributes 100% across the four classes, so a vague request
# like "hola buenas tardes" can still get a high score. A request with no
# technical term outside this list is treated as inconclusive (RF-06).
GENERIC_WORDS: frozenset[str] = frozenset(
    """
    a al algo alguien ante aqui asi ayer ayuda bien buen buena buenas buenos casa
    como con cosa cuando de del desde dia dias disculpe donde el ella ellos en epa
    es esa ese eso esta estan este esto falla favor funciona gracias hace hay hola
    hoy la las le les lo los mal malo mas me mi mis muy nada necesito ni no noches
    nos o otra otro para pero poco por porfa porque problema pues q que quiero
    reparar arreglar revisar roto rompio se señor señora servicio si sin sirve solo
    su sus tambien tardes te tecnico tengo tiene todo todos tu un una uno unos urgente
    usted y ya yo
    """.split()
)


class ScoringModel(Protocol):
    def __call__(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor: ...


@dataclass(frozen=True)
class Prediction:
    category: str
    scores: dict[str, float]
    is_conclusive: bool

    @property
    def confidence(self) -> float:
        return self.scores[self.category]


def validate_input(text: str | None) -> str | None:
    """Return a user-facing error message, or None when the text is valid (RF-02)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return "Describe la avería para poder analizarla."
    if len(cleaned) > MAX_CHARS:
        return f"La descripción es muy larga. Resúmela en {MAX_CHARS} caracteres o menos."
    words = [word for word in cleaned.split() if any(char.isalpha() for char in word)]
    if len(words) < MIN_WORDS:
        return f"Agrega más detalles. Usa al menos {MIN_WORDS} palabras para describir la avería."
    return None


@tf.function(input_signature=[tf.TensorSpec(shape=[], dtype=tf.string)], autograph=False)
def _normalize_graph(text: tf.Tensor) -> tf.Tensor:
    return normalize_text(text)


def tokenize(text: str) -> list[str]:
    normalized = _normalize_graph(tf.constant(text)).numpy().decode("utf-8")
    return normalized.split()


def compile_inference(model: tf.keras.Model) -> ScoringModel:
    """Trace the model once into a graph.

    Eager Keras calls dispatch every layer from Python. Inside a web server
    that contends for the GIL with other threads, that made one prediction
    take about 160 ms instead of 10 ms.
    """

    @tf.function(input_signature=[tf.TensorSpec(shape=[None, 1], dtype=tf.string)], autograph=False)
    def infer(inputs: tf.Tensor) -> tf.Tensor:
        return model(inputs, training=False)

    infer(tf.constant([["warm up"]]))
    return infer


def domain_vocabulary(model: tf.keras.Model) -> frozenset[str]:
    vectorizer = next(
        layer for layer in model.layers if isinstance(layer, tf.keras.layers.TextVectorization)
    )
    special_tokens = {"", "[UNK]"}
    return frozenset(vectorizer.get_vocabulary()) - GENERIC_WORDS - special_tokens


def load_labels(path: Path = LABELS_PATH) -> list[str]:
    mapping: dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
    return [mapping[str(i)] for i in range(len(mapping))]


class Classifier:
    def __init__(
        self,
        model: ScoringModel,
        labels: list[str],
        vocabulary: frozenset[str] | None = None,
        threshold: float = CONFIDENCE_THRESHOLD,
    ) -> None:
        self.model = model
        self.infer: ScoringModel = model
        self.labels = labels
        self.vocabulary = vocabulary
        self.threshold = threshold

    @classmethod
    def load(
        cls,
        model_path: Path = MODEL_PATH,
        labels_path: Path = LABELS_PATH,
        threshold: float = CONFIDENCE_THRESHOLD,
    ) -> "Classifier":
        """Load the trained model without retraining (RF-08)."""
        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path.name} not found. Train it first with: python -m fixit.classifier.train"
            )
        model = tf.keras.models.load_model(model_path)
        classifier = cls(model, load_labels(labels_path), domain_vocabulary(model), threshold)
        classifier.infer = compile_inference(model)
        tokenize("warm up")
        return classifier

    def has_domain_terms(self, text: str) -> bool:
        if self.vocabulary is None:
            return True
        return any(token in self.vocabulary for token in tokenize(text))

    def predict(self, text: str) -> Prediction:
        error = validate_input(text)
        if error:
            raise ValueError(error)

        raw = self.infer(tf.constant([[text.strip()]]))
        probabilities = np.asarray(raw, dtype="float64")[0]
        scores = {label: float(p) for label, p in zip(self.labels, probabilities, strict=True)}
        category = self.labels[int(np.argmax(probabilities))]
        return Prediction(
            category=category,
            scores=scores,
            is_conclusive=scores[category] >= self.threshold and self.has_domain_terms(text),
        )

