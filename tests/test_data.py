import pandas as pd
import pytest

from fixit.classifier.config import LABELS
from fixit.classifier.data import (
    clean_dataset,
    encode_labels,
    load_dataset,
    load_splits,
    split_dataset,
)


@pytest.fixture(scope="module")
def splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return load_splits()


def test_dataset_is_complete_and_reasonably_balanced() -> None:
    df = clean_dataset(load_dataset())
    counts = df["categoria"].value_counts()
    assert len(df) >= 800
    assert set(counts.index) == set(LABELS)
    assert counts.min() >= 200
    assert counts.max() / counts.min() <= 1.25


def test_every_base_request_has_exactly_one_variant() -> None:
    df = clean_dataset(load_dataset())
    assert (df.groupby("grupo").size() == 2).all()
    assert (df.groupby("grupo")["origen"].apply(set) == {"simulado", "simulado_variante"}).all()


def test_clean_drops_empty_unknown_and_duplicates() -> None:
    raw = pd.DataFrame(
        {
            "texto": ["El grifo gotea.", "el grifo gotea.", "   ", None, "Algo raro.", "No prende la luz."],
            "categoria": ["plomeria", "plomeria", "plomeria", "plomeria", "jardineria", "electricidad"],
        }
    )
    cleaned = clean_dataset(raw)
    assert cleaned["texto"].tolist() == ["El grifo gotea.", "No prende la luz."]
    assert cleaned["grupo"].notna().all()


def test_split_sizes_are_70_15_15(splits: tuple[pd.DataFrame, ...]) -> None:
    total = sum(len(part) for part in splits)
    for part, ratio in zip(splits, (0.70, 0.15, 0.15), strict=True):
        assert abs(len(part) / total - ratio) < 0.01


def test_split_is_stratified(splits: tuple[pd.DataFrame, ...]) -> None:
    overall = pd.concat(splits)["categoria"].value_counts(normalize=True)
    for part in splits:
        shares = part["categoria"].value_counts(normalize=True)
        assert set(shares.index) == set(LABELS)
        assert (shares - overall).abs().max() < 0.02


def test_no_group_crosses_partitions(splits: tuple[pd.DataFrame, ...]) -> None:
    train, validation, test = (set(part["grupo"]) for part in splits)
    assert not train & validation
    assert not train & test
    assert not validation & test


def test_split_is_reproducible() -> None:
    df = clean_dataset(load_dataset())
    first = split_dataset(df)[2]["grupo"].tolist()
    second = split_dataset(df)[2]["grupo"].tolist()
    assert first == second


def test_encode_labels_follows_label_order() -> None:
    encoded = encode_labels(pd.Series(["reparaciones_menores", "plomeria", "electrodomesticos"]))
    assert encoded.tolist() == [3, 0, 2]
