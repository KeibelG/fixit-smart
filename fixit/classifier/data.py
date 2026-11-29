from pathlib import Path

import pandas as pd

from fixit.classifier.config import DATA_PATH


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the labeled requests CSV (UTF-8) with at least `texto` and `categoria`."""
    raise NotImplementedError


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates, empty rows and unknown labels."""
    raise NotImplementedError


def split_dataset(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 70/15/15 split keeping rows of the same `grupo` in one partition."""
    raise NotImplementedError


def encode_labels(categories: pd.Series) -> pd.Series:
    raise NotImplementedError
