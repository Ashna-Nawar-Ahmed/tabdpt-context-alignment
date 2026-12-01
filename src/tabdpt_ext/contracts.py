"""Shared pre-encoding contract. Model-specific encoding belongs to the adapter."""
from dataclasses import dataclass
from typing import Any, Literal
import hashlib
import json

import numpy as np
import pandas as pd

FeatureType = Literal["numeric", "categorical"]
CONTRACT_VERSION = "0.1"


@dataclass
class RawDataset:
    """One downloaded dataset before any split: features, labels, schema and provenance."""
    X: pd.DataFrame
    y: pd.Series
    feature_types: dict[str, FeatureType]
    metadata: dict[str, Any]


@dataclass
class DataSplit:
    """One split (train, val or test): features, labels and its natural-missingness mask."""
    X: pd.DataFrame
    y: pd.Series
    natural_missing_mask: np.ndarray

    @property
    def row_ids(self) -> np.ndarray:
        return self.X.index.to_numpy(copy=True)


@dataclass
class DatasetBundle:
    """Train/val/test splits of one dataset with the shared schema, class order and metadata."""
    train: DataSplit
    val: DataSplit
    test: DataSplit
    feature_types: dict[str, FeatureType]
    classes: tuple[str, ...]
    metadata: dict[str, Any]


@dataclass
class MissingnessResult:
    """Incomplete queries plus their natural, synthetic and combined masks (True = missing)."""
    X_masked: pd.DataFrame
    natural_missing_mask: np.ndarray
    synthetic_mask: np.ndarray
    combined_missing_mask: np.ndarray
    metadata: dict[str, Any]


def validate_frame(X: pd.DataFrame, feature_types=None) -> None:
    """Raise ValueError unless X follows the feature contract (unique IDs, schema order, value types)."""
    if not isinstance(X, pd.DataFrame) or X.empty:
        raise ValueError("X must be a nonempty DataFrame")
    if not X.index.is_unique or not X.columns.is_unique:
        raise ValueError("Row IDs and column names must be unique")
    if not all(isinstance(c, str) for c in X.columns):
        raise ValueError("Column names must be strings")
    if feature_types is not None:
        if list(feature_types) != list(X.columns):
            raise ValueError("Feature schema/order differs from X")
        if set(feature_types.values()) - {"numeric", "categorical"}:
            raise ValueError("Unknown feature type")
        for c, kind in feature_types.items():
            if kind == "numeric":
                values = X[c].to_numpy(dtype=float, na_value=np.nan)
                if np.isinf(values).any():
                    raise ValueError(f"Infinite value in {c}")
            elif not X[c].dropna().map(lambda v: isinstance(v, str)).all():
                raise ValueError(f"Categorical values must be strings: {c}")


def fingerprint(value) -> str:
    """Stable JSON hash for IDs, masks and experiment identities (not secrets)."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(",", ":")).encode()).hexdigest()
