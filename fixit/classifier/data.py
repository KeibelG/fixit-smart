import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from fixit.classifier.config import (
    DATA_PATH,
    LABELS,
    SEED,
    TRAIN_RATIO,
    VALIDATION_RATIO,
)

REQUIRED_COLUMNS = ("texto", "categoria")


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8")
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Drop empty texts, unknown labels and case-insensitive duplicates.

    Rows without `grupo` get their own group so the split still works.
    """
    df = df.copy()
    df["texto"] = df["texto"].astype("string").str.strip()
    df["categoria"] = df["categoria"].astype("string").str.strip()
    df = df[df["texto"].notna() & (df["texto"] != "")]
    df = df[df["categoria"].isin(LABELS)]
    df = df[~df["texto"].str.lower().duplicated()]

    if "grupo" not in df.columns:
        df["grupo"] = pd.NA
    missing_group = df["grupo"].isna()
    df.loc[missing_group, "grupo"] = [f"auto-{i}" for i in df.index[missing_group]]
    return df.reset_index(drop=True)


def split_dataset(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    validation_ratio: float = VALIDATION_RATIO,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by `grupo`, stratified by category.

    Near-identical variants share a group, so whole groups are assigned to a
    partition. Otherwise the test split would contain near-copies of training
    rows and the metrics would be inflated.
    """
    rng = np.random.default_rng(seed)
    group_category = df.groupby("grupo", sort=True)["categoria"].first()
    assignment: dict[str, str] = {}

    for category in LABELS:
        groups = group_category[group_category == category].index.to_numpy()
        rng.shuffle(groups)
        n_train = round(len(groups) * train_ratio)
        n_validation = round(len(groups) * validation_ratio)
        for i, group in enumerate(groups):
            if i < n_train:
                assignment[group] = "train"
            elif i < n_train + n_validation:
                assignment[group] = "validation"
            else:
                assignment[group] = "test"

    partition = df["grupo"].map(assignment)
    return (
        df[partition == "train"].reset_index(drop=True),
        df[partition == "validation"].reset_index(drop=True),
        df[partition == "test"].reset_index(drop=True),
    )


def encode_labels(categories: pd.Series) -> np.ndarray:
    index = {label: i for i, label in enumerate(LABELS)}
    return categories.map(index).to_numpy(dtype="int64")


def dataset_fingerprint(path: Path = DATA_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return split_dataset(clean_dataset(load_dataset()))
