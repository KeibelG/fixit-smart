import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from fixit.categories import CATEGORIES
from fixit.estimator.catalog import (
    COMPLEXITY_LEVELS,
    REPAIR_TYPES_BY_ID,
    URGENCY_LEVELS,
)
from fixit.estimator.config import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    GROUP_COLUMN,
    NUMERIC_FEATURE,
    SEED,
    TARGET,
    TRAIN_RATIO,
    VALIDATION_RATIO,
)

REQUIRED_COLUMNS = (*CATEGORICAL_FEATURES, NUMERIC_FEATURE, TARGET)


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8")
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")
    return df


def is_valid_row(row: pd.Series) -> bool:
    repair = REPAIR_TYPES_BY_ID.get(row["tipo_reparacion"])
    return (
        row["categoria"] in CATEGORIES
        and repair is not None
        and repair.category == row["categoria"]
        and row["complejidad"] in COMPLEXITY_LEVELS
        and row["urgencia"] in URGENCY_LEVELS
        and repair.min_minutes <= row[NUMERIC_FEATURE] <= repair.max_minutes
        and np.isfinite(row[TARGET])
        and row[TARGET] > 0
    )


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Keep valid combinations with positive prices and a duration inside the catalog range; drop duplicates."""
    df = df.copy()
    for column in CATEGORICAL_FEATURES:
        df[column] = df[column].astype("string").str.strip().str.lower()
    df[NUMERIC_FEATURE] = pd.to_numeric(df[NUMERIC_FEATURE], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=list(REQUIRED_COLUMNS))
    df = df[df.apply(is_valid_row, axis=1)]
    df = df.drop_duplicates(subset=[*CATEGORICAL_FEATURES, NUMERIC_FEATURE])

    if GROUP_COLUMN not in df.columns:
        df[GROUP_COLUMN] = pd.NA
    missing_group = df[GROUP_COLUMN].isna()
    df.loc[missing_group, GROUP_COLUMN] = [f"auto-{i}" for i in df.index[missing_group]]
    df[NUMERIC_FEATURE] = df[NUMERIC_FEATURE].astype("float32")
    df[TARGET] = df[TARGET].astype("float32")
    return df.reset_index(drop=True)


def split_dataset(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    validation_ratio: float = VALIDATION_RATIO,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by scenario group, stratified by category, so variants of a scenario never cross partitions."""
    rng = np.random.default_rng(seed)
    group_category = df.groupby(GROUP_COLUMN, sort=True)["categoria"].first()
    assignment: dict[str, str] = {}

    for category in CATEGORIES:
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

    partition = df[GROUP_COLUMN].map(assignment)
    return (
        df[partition == "train"].reset_index(drop=True),
        df[partition == "validation"].reset_index(drop=True),
        df[partition == "test"].reset_index(drop=True),
    )


def to_model_inputs(df: pd.DataFrame) -> dict[str, tf.Tensor]:
    inputs = {
        column: tf.constant(df[column].astype(str).to_numpy().reshape(-1, 1), dtype=tf.string)
        for column in CATEGORICAL_FEATURES
    }
    inputs[NUMERIC_FEATURE] = tf.constant(df[NUMERIC_FEATURE].to_numpy(dtype="float32").reshape(-1, 1))
    return inputs


def to_targets(df: pd.DataFrame) -> np.ndarray:
    return df[TARGET].to_numpy(dtype="float32")


def dataset_fingerprint(path: Path = DATA_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return split_dataset(clean_dataset(load_dataset()))
