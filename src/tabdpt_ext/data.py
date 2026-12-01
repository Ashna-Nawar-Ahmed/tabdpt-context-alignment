"""Pinned OpenML IDs, explicit Pima policy, and reproducible extension splits."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from .contracts import (CONTRACT_VERSION, RawDataset, DataSplit, DatasetBundle,
                        fingerprint, validate_frame)

DATASETS = {"diabetes": 37, "credit-g": 31, "qsar-biodegradation": 1494}
ZERO_MISSING_ALIASES = {
    "Glucose": ("glucose", "plas"),
    "BloodPressure": ("bloodpressure", "pres"),
    "SkinThickness": ("skinthickness", "skin"),
    "Insulin": ("insulin", "insu"),
    "BMI": ("bmi", "mass"),
}


def apply_diabetes_policy(X, policy):
    """Return a copy plus audit; paper_raw is passthrough, not an E1 runner."""
    if policy not in {"paper_raw", "pima_clean"}:
        raise ValueError("Diabetes policy must be paper_raw or pima_clean")
    out = X.copy(deep=True)
    audit = {"policy": policy, "converted_zero_counts": {}}
    if policy == "paper_raw":
        return out, audit
    normalized = {c: "".join(ch for ch in c.lower() if ch.isalnum()) for c in X}
    for measurement, aliases in ZERO_MISSING_ALIASES.items():
        matches = [c for c, name in normalized.items() if name in aliases]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {measurement} column; found {matches}")
        c = matches[0]
        values = pd.to_numeric(out[c], errors="raise").astype(float)
        zeros = values.eq(0)
        audit["converted_zero_counts"][c] = int(zeros.sum())
        out[c] = values.mask(zeros, np.nan)
    return out, audit


def load_raw_dataset(name, *, cache_dir="data/openml", expected_version=None):
    """Download by immutable OpenML data ID; never fetch 'latest' by name.

    Cache is managed by sklearn. Exact returned version and content hash are
    recorded. This function does not clean Pima zeros or choose an E1 split.
    """
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}")
    bunch = fetch_openml(data_id=DATASETS[name], as_frame=True,
                         data_home=cache_dir, parser="auto")
    details = bunch.details
    version = str(details["version"])
    if str(details["id"]) != str(DATASETS[name]):
        raise ValueError("Returned OpenML ID does not match requested ID")
    if expected_version is not None and version != str(expected_version):
        raise ValueError("OpenML version differs from expected_version")
    X = bunch.data.copy()
    if not isinstance(bunch.target, pd.Series) or bunch.target.isna().any():
        raise ValueError("Require one nonmissing target")
    ids = pd.Index([f"openml:{DATASETS[name]}:{i}" for i in range(len(X))], name="row_id")
    X.index = ids
    types = {}
    for c in X:
        if pd.api.types.is_numeric_dtype(X[c]):
            types[c] = "numeric"
            X[c] = X[c].astype(float)
        else:
            types[c] = "categorical"
            X[c] = X[c].map(lambda v: str(v) if pd.notna(v) else np.nan).astype(object)
    y = pd.Series(bunch.target.astype(str).to_numpy(), index=ids, name="target")
    validate_frame(X, types)
    payload = pd.concat([X, y], axis=1).to_json(orient="split", double_precision=15)
    return RawDataset(X, y, types, {
        "dataset": name, "openml_id": DATASETS[name], "openml_version": version,
        "source_sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "contract_version": CONTRACT_VERSION,
    })


def prepare_dataset(raw, *, split_seed, preprocessing_policy,
                    val_fraction=0.2, test_fraction=0.2):
    """Extension-only stratified split; defaults are explicit implementation choices."""
    if preprocessing_policy == "paper_raw":
        raise ValueError("For E1 use load_raw_dataset; scripts/reproduce_table2.py owns its split/protocol")
    if not (0 < val_fraction < 1 and 0 < test_fraction < 1 and
            val_fraction + test_fraction < 1):
        raise ValueError("Require positive train/val/test fractions")
    validate_frame(raw.X, raw.feature_types)
    if not raw.X.index.equals(raw.y.index) or raw.y.isna().any():
        raise ValueError("Targets must align with row IDs and contain no missing labels")
    if raw.metadata["dataset"] == "diabetes":
        if preprocessing_policy != "pima_clean":
            raise ValueError("Diabetes extension requires pima_clean")
        X, audit = apply_diabetes_policy(raw.X, preprocessing_policy)
    else:
        if preprocessing_policy != "as_provided":
            raise ValueError("Other datasets require as_provided")
        X, audit = raw.X.copy(), {"policy": preprocessing_policy}
    y = raw.y.astype(str)
    positions = np.arange(len(X))
    trainval, test = train_test_split(positions, test_size=test_fraction,
                                     random_state=split_seed, stratify=y)
    train, val = train_test_split(trainval, test_size=val_fraction / (1 - test_fraction),
                                 random_state=split_seed, stratify=y.iloc[trainval])
    def part(indices):
        # Preserve source row order within splits, independently of sklearn's shuffle order.
        frame = X.iloc[np.sort(indices)].copy()
        return DataSplit(frame, y.loc[frame.index].copy(), frame.isna().to_numpy())
    parts = {k: part(v) for k, v in (("train", train), ("val", val), ("test", test))}
    classes = tuple(sorted(parts["train"].y.unique()))
    if len(classes) != 2 or set(y) != set(classes):
        raise ValueError("This contract requires binary classes both represented in training")
    split_ids = {k: v.row_ids.tolist() for k, v in parts.items()}
    meta = {**raw.metadata, "protocol": "extension", "preprocessing_policy": preprocessing_policy,
            "split_seed": int(split_seed), "val_fraction": val_fraction,
            "test_fraction": test_fraction, "split_ids": split_ids,
            "split_hash": fingerprint(split_ids), "pima_audit": audit,
            "classes": list(classes)}
    return DatasetBundle(**parts, feature_types=raw.feature_types.copy(), classes=classes, metadata=meta)


def load_dataset(name, split_seed, preprocessing_policy, **kwargs):
    """Convenience extension loader. Raw E1 access is deliberately separate."""
    raw_args = {k: kwargs.pop(k) for k in ("cache_dir", "expected_version") if k in kwargs}
    return prepare_dataset(load_raw_dataset(name, **raw_args), split_seed=split_seed,
                           preprocessing_policy=preprocessing_policy, **kwargs)


def save_split_manifest(bundle, path):
    """Write the dataset metadata (split IDs, hashes, policy) and feature schema as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**bundle.metadata, "feature_types": bundle.feature_types},
                               indent=2, allow_nan=False) + "\n")
