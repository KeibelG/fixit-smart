import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fixit.categories import CATEGORIES
from fixit.estimator import evaluate
from fixit.estimator.catalog import (
    COMPLEXITY_LEVELS,
    REPAIR_TYPES,
    REPAIR_TYPES_BY_ID,
    URGENCY_LEVELS,
    duration_choices,
    format_duration,
    repair_types_for,
)
from fixit.estimator.config import MODEL_PATH
from fixit.estimator.data import (
    clean_dataset,
    dataset_fingerprint,
    load_dataset,
    load_splits,
)
from fixit.estimator.predict import (
    InvalidPredictionError,
    PriceEstimator,
    ServiceRequest,
    validate_request,
)

requires_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="Price model not trained yet")

VALID = ServiceRequest("plomeria", "fuga", "media", "normal", 60)


class FixedPrice:
    def __init__(self, value: float) -> None:
        self.value = value
        self.calls = 0

    def __call__(self, inputs: dict) -> np.ndarray:
        self.calls += 1
        return np.array([[self.value]], dtype="float32")


@pytest.fixture(scope="module")
def estimator() -> PriceEstimator:
    return PriceEstimator.load()


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    return clean_dataset(load_dataset())


def with_changes(**changes: object) -> ServiceRequest:
    return ServiceRequest(**{**VALID.__dict__, **changes})


def test_catalog_covers_every_category() -> None:
    for category in CATEGORIES:
        assert len(repair_types_for(category)) >= 4


def test_dataset_is_large_balanced_and_valid(dataset: pd.DataFrame) -> None:
    counts = dataset["categoria"].value_counts()
    assert len(dataset) >= 800
    assert set(counts.index) == set(CATEGORIES)
    assert counts.min() == counts.max()
    assert (dataset["precio_usd"] > 0).all()
    assert set(dataset["complejidad"]) == set(COMPLEXITY_LEVELS)
    assert set(dataset["urgencia"]) == set(URGENCY_LEVELS)


def test_dataset_rows_match_the_catalog(dataset: pd.DataFrame) -> None:
    for row in dataset.itertuples():
        repair = REPAIR_TYPES_BY_ID[row.tipo_reparacion]
        assert repair.category == row.categoria
        assert repair.min_minutes <= row.duracion_min <= repair.max_minutes


def test_every_repair_type_is_in_the_training_split() -> None:
    train, _, _ = load_splits()
    assert set(train["tipo_reparacion"]) == {repair.id for repair in REPAIR_TYPES}


def test_clean_drops_invalid_rows() -> None:
    raw = pd.DataFrame(
        {
            "categoria": ["plomeria", "plomeria", "electricidad", "plomeria", "plomeria", "plomeria"],
            "tipo_reparacion": ["fuga", "fuga", "fuga", "fuga", "fuga", "fuga"],
            "complejidad": ["media", "media", "media", "extrema", "media", "media"],
            "urgencia": ["normal", "normal", "normal", "normal", "normal", "normal"],
            "duracion_min": [60, 60, 60, 60, 600, 45],
            "precio_usd": [38.0, 38.0, 38.0, 38.0, 90.0, -5.0],
        }
    )
    cleaned = clean_dataset(raw)
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["duracion_min"] == 60


def test_no_scenario_group_crosses_partitions() -> None:
    train, validation, test = (set(part["grupo_id"]) for part in load_splits())
    assert not train & validation and not train & test and not validation & test


def test_split_sizes_are_70_15_15() -> None:
    parts = load_splits()
    total = sum(len(part) for part in parts)
    for part, ratio in zip(parts, (0.70, 0.15, 0.15), strict=True):
        assert abs(len(part) / total - ratio) < 0.01


def test_valid_request_passes() -> None:
    assert validate_request(VALID) is None


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"category": None}, "categoría"),
        ({"repair_type": None}, "tipo de reparación"),
        ({"complexity": None}, "complejidad"),
        ({"urgency": None}, "urgencia"),
        ({"duration_min": None}, "duración"),
        ({"duration_min": 0}, "duración"),
        ({"repair_type": "lavadora"}, "no corresponde"),
        ({"category": "jardineria"}, "no es válida"),
        ({"duration_min": 5}, "admitida es de 15 min a 2 h 30 min"),
        ({"duration_min": 300}, "admitida es de 15 min a 2 h 30 min"),
        ({"duration_min": 62}, "pasos de 5 minutos"),
        ({"duration_min": float("nan")}, "duración"),
    ],
)
def test_invalid_requests_are_rejected(changes: dict, expected: str) -> None:
    message = validate_request(with_changes(**changes))
    assert message is not None and expected in message


def test_estimate_comes_from_the_model() -> None:
    model = FixedPrice(42.567)
    estimate = PriceEstimator(model).estimate(VALID)
    assert model.calls == 1
    assert estimate.amount_usd == 42.57


@pytest.mark.parametrize("value", [-3.0, 0.0, float("nan"), float("inf")])
def test_invalid_model_output_is_never_shown(value: float) -> None:
    with pytest.raises(InvalidPredictionError):
        PriceEstimator(FixedPrice(value)).estimate(VALID)


def test_out_of_domain_request_never_reaches_the_model() -> None:
    model = FixedPrice(40.0)
    with pytest.raises(ValueError):
        PriceEstimator(model).estimate(with_changes(duration_min=500))
    assert model.calls == 0


def test_missing_model_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        PriceEstimator.load(tmp_path / "missing.keras")


def test_evaluate_refuses_when_dataset_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = tmp_path / "training_info.json"
    info.write_text(json.dumps({"dataset_sha256": "0" * 64}), encoding="utf-8")
    monkeypatch.setattr(evaluate, "TRAINING_INFO_PATH", info)
    with pytest.raises(RuntimeError, match="changed after training"):
        evaluate.check_dataset_unchanged()


def test_evaluate_accepts_unchanged_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = tmp_path / "training_info.json"
    info.write_text(json.dumps({"dataset_sha256": dataset_fingerprint()}), encoding="utf-8")
    monkeypatch.setattr(evaluate, "TRAINING_INFO_PATH", info)
    evaluate.check_dataset_unchanged()


@requires_model
def test_specification_example_gives_a_plausible_price(estimator: PriceEstimator) -> None:
    amount = estimator.estimate(VALID).amount_usd
    assert 25 <= amount <= 40


@requires_model
def test_every_catalog_combination_gives_a_valid_price(estimator: PriceEstimator) -> None:
    for repair in REPAIR_TYPES:
        for complexity in COMPLEXITY_LEVELS:
            for urgency in URGENCY_LEVELS:
                for minutes in (repair.min_minutes, repair.max_minutes):
                    request = ServiceRequest(repair.category, repair.id, complexity, urgency, minutes)
                    amount = estimator.estimate(request).amount_usd
                    assert math.isfinite(amount) and amount > 0


@requires_model
def test_urgency_raises_the_price(estimator: PriceEstimator) -> None:
    for repair in REPAIR_TYPES:
        minutes = (repair.min_minutes + repair.max_minutes) // 10 * 5
        normal = estimator.estimate(ServiceRequest(repair.category, repair.id, "media", "normal", minutes))
        urgent = estimator.estimate(ServiceRequest(repair.category, repair.id, "media", "urgente", minutes))
        assert urgent.amount_usd > normal.amount_usd, repair.id


@requires_model
def test_higher_complexity_raises_the_price(estimator: PriceEstimator) -> None:
    for repair in REPAIR_TYPES:
        minutes = (repair.min_minutes + repair.max_minutes) // 10 * 5
        low, high = (
            estimator.estimate(ServiceRequest(repair.category, repair.id, level, "normal", minutes)).amount_usd
            for level in ("baja", "alta")
        )
        assert high > low, repair.id


@requires_model
def test_longer_jobs_cost_more(estimator: PriceEstimator) -> None:
    for repair in REPAIR_TYPES:
        short = estimator.estimate(ServiceRequest(repair.category, repair.id, "media", "normal", repair.min_minutes))
        long = estimator.estimate(ServiceRequest(repair.category, repair.id, "media", "normal", repair.max_minutes))
        assert long.amount_usd > short.amount_usd, repair.id


@pytest.mark.parametrize(
    ("minutes", "expected"),
    [(15, "15 min"), (45, "45 min"), (60, "1 h"), (90, "1 h 30 min"), (120, "2 h"), (245, "4 h 5 min")],
)
def test_durations_are_shown_in_hours_and_minutes(minutes: int, expected: str) -> None:
    assert format_duration(minutes) == expected


def test_duration_choices_stay_inside_the_admitted_range() -> None:
    for repair in REPAIR_TYPES:
        choices = duration_choices(repair)
        assert choices[0] == repair.min_minutes
        assert choices[-1] == repair.max_minutes
        assert list(choices) == sorted(set(choices))
        assert all(validate_request(ServiceRequest(repair.category, repair.id, "media", "normal", m)) is None
                   for m in choices)


@requires_model
def test_minor_repairs_stay_affordable(estimator: PriceEstimator) -> None:
    """Typical minor repairs (medium complexity, normal urgency) must not cost like large jobs."""
    for repair in repair_types_for("reparaciones_menores"):
        for minutes in duration_choices(repair):
            request = ServiceRequest(repair.category, repair.id, "media", "normal", minutes)
            amount = estimator.estimate(request).amount_usd
            assert amount < 65, (repair.id, minutes, amount)
