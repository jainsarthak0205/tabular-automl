"""CSV loaders + automatic numeric / categorical feature-type detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import pandas as pd


@dataclass
class FeatureTypes:
    numeric: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=list)


def detect_feature_types(
    df: pd.DataFrame,
    *,
    max_unique_for_categorical: int = 20,
    exclude_columns: list[str] | None = None,
) -> FeatureTypes:
    """Automatically classify each column as numeric or categorical.

    Heuristic:
    - object / string dtype → categorical
    - bool dtype → categorical
    - numeric dtype with at most ``max_unique_for_categorical`` distinct
      non-null values *and* with non-float values → categorical
    - everything else numeric → numeric
    """
    exclude = set(exclude_columns or [])
    numeric: list[str] = []
    categorical: list[str] = []
    for col in df.columns:
        if col in exclude:
            continue
        series = df[col]
        if series.dtype == bool or series.dtype == object or pd.api.types.is_string_dtype(series):
            categorical.append(col)
            continue
        if pd.api.types.is_numeric_dtype(series):
            n_unique = int(series.dropna().nunique())
            # Float columns are always numeric, regardless of cardinality.
            if pd.api.types.is_float_dtype(series):
                numeric.append(col)
                continue
            if n_unique <= max_unique_for_categorical:
                categorical.append(col)
            else:
                numeric.append(col)
            continue
        # Fallback for unrecognized dtypes — treat as categorical.
        categorical.append(col)
    return FeatureTypes(numeric=numeric, categorical=categorical)


def load_csv(path: str | Path, target: str) -> tuple[pd.DataFrame, pd.Series]:
    """Read ``path`` as a CSV and split into ``(X, y)`` for the target column."""
    df = pd.read_csv(path)
    if target not in df.columns:
        raise KeyError(f"target column {target!r} not found in {path}")
    y = df[target]
    X = df.drop(columns=[target])
    return X, y


def load_bundled_classification() -> tuple[pd.DataFrame, pd.Series]:
    """Tiny synthetic binary classification dataset (50 rows, 5 features)."""
    path = resources.files("automl.data").joinpath("classification_demo.csv")
    df = pd.read_csv(path)
    return df.drop(columns=["purchased"]), df["purchased"]


def load_bundled_regression() -> tuple[pd.DataFrame, pd.Series]:
    """Tiny synthetic regression dataset (50 rows, 6 features, house prices)."""
    path = resources.files("automl.data").joinpath("regression_demo.csv")
    df = pd.read_csv(path)
    return df.drop(columns=["price"]), df["price"]
