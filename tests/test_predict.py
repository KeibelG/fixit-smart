import time

import numpy as np
import pytest
import tensorflow as tf

from fixit.classifier.config import LABELS, MAX_CHARS, MODEL_PATH
from fixit.classifier.predict import Classifier, validate_input

requires_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="Model not trained yet")


class FixedScores:
    def __init__(self, scores: list[float]) -> None:
        self.scores = np.array([scores], dtype="float32")

    def __call__(self, inputs: tf.Tensor, training: bool = False) -> np.ndarray:
        return self.scores


@pytest.fixture(scope="module")
def classifier() -> Classifier:
    return Classifier.load()


@pytest.mark.parametrize("text", ["", "   ", None])
def test_empty_input_is_rejected(text: str | None) -> None:
    assert validate_input(text) is not None


@pytest.mark.parametrize("text", ["grifo", "se rompió", "123 456 789", "!!! ??? ..."])
def test_short_or_non_text_input_is_rejected(text: str) -> None:
    assert validate_input(text) is not None


def test_too_long_input_is_rejected() -> None:
    assert validate_input("la nevera no enfría " * (MAX_CHARS // 10)) is not None


def test_valid_input_passes() -> None:
    assert validate_input("El grifo de la cocina gotea.") is None


def test_predict_raises_on_invalid_input() -> None:
    with pytest.raises(ValueError):
        Classifier(FixedScores([1, 0, 0, 0]), list(LABELS)).predict("")


def test_low_score_is_not_conclusive() -> None:
    prediction = Classifier(FixedScores([0.45, 0.35, 0.15, 0.05]), list(LABELS)).predict(
        "No sé bien qué tiene la casa."
    )
    assert prediction.category == "plomeria"
    assert not prediction.is_conclusive


def test_high_score_is_conclusive() -> None:
    prediction = Classifier(FixedScores([0.02, 0.03, 0.9, 0.05]), list(LABELS)).predict(
        "La nevera no enfría nada."
    )
    assert prediction.category == "electrodomesticos"
    assert prediction.confidence == pytest.approx(0.9)
    assert prediction.is_conclusive


@requires_model
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Mi lavadora enciende, pero no centrifuga.", "electrodomesticos"),
        ("El grifo de la cocina gotea.", "plomeria"),
        ("No funciona el tomacorriente de la sala.", "electricidad"),
        ("La cerradura de la puerta se trabó.", "reparaciones_menores"),
        ("ai una fuga en el baño porfa", "plomeria"),
        ("se bota el breker cuando prendo el aire", "electricidad"),
        ("El televisor no enciende y se queda en negro.", "electrodomesticos"),
        ("El equipo de sonido no enciende.", "electrodomesticos"),
        ("La cafetera no prende.", "electrodomesticos"),
        ("Se bota el breaker cuando prendo el televisor.", "electricidad"),
    ],
)
def test_clear_requests_are_classified(classifier: Classifier, text: str, expected: str) -> None:
    prediction = classifier.predict(text)
    assert prediction.category == expected
    assert prediction.is_conclusive
    assert sum(prediction.scores.values()) == pytest.approx(1.0, abs=1e-4)


@requires_model
@pytest.mark.parametrize(
    "text",
    ["hola buenas tardes", "necesito ayuda con algo de la casa", "tengo un problema urgente porfa"],
)
def test_ambiguous_request_asks_for_details(classifier: Classifier, text: str) -> None:
    assert not classifier.predict(text).is_conclusive


def test_generic_text_is_not_conclusive_even_with_high_score() -> None:
    classifier = Classifier(FixedScores([0.97, 0.01, 0.01, 0.01]), list(LABELS), frozenset({"grifo", "nevera"}))
    assert not classifier.predict("hola buenas tardes señora").is_conclusive
    assert classifier.predict("Hola, el GRIFO gotea.").is_conclusive


@requires_model
def test_response_time_is_under_three_seconds(classifier: Classifier) -> None:
    start = time.perf_counter()
    classifier.predict("Mi nevera dejó de enfriar.")
    assert time.perf_counter() - start < 3
