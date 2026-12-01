"""Training-only auxiliary feature ranking and M4 column selection.

The auxiliary model is not TabDPT. Selection returns a boolean mask over
original features; the model adapter applies it to retrieved context rows.
"""
import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .contracts import fingerprint, validate_frame


def _check_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Seed must be an integer")
    if not 0 <= seed < 2**32:
        raise ValueError("Seed must be in [0, 2**32)")


def fit_feature_ranking(X_train, y_train, feature_types, *, seed=42):
    """Fit and assess an auxiliary model entirely within training data.

    80% of training rows fit preprocessing/model; the remaining 20% measure
    permutation importance. Neither project validation nor test is accepted.
    """
    _check_seed(seed)
    validate_frame(X_train, feature_types)
    if not isinstance(y_train, pd.Series):
        raise ValueError("y_train must be a Series")
    if not X_train.index.equals(y_train.index) or y_train.isna().any():
        raise ValueError("Training labels must align and contain no missing values")
    if not all(isinstance(v, str) for v in X_train.index):
        raise ValueError("Require string source row IDs")

    labels = y_train.astype(str)
    classes = sorted(labels.unique())
    if len(classes) != 2:
        raise ValueError("Require binary training labels")
    y = labels.eq(classes[1]).astype(int).to_numpy()

    fit_ids, probe_ids = train_test_split(
        np.arange(len(X_train)),
        test_size=0.2,
        random_state=seed,
        stratify=y,
    )
    fit_ids, probe_ids = np.sort(fit_ids), np.sort(probe_ids)
    X_fit = X_train.iloc[fit_ids].copy()
    X_probe = X_train.iloc[probe_ids].copy()

    if X_fit.isna().all().any():
        raise ValueError("An auxiliary fitting column is entirely missing")
    if len(np.unique(y[fit_ids])) != 2 or len(np.unique(y[probe_ids])) != 2:
        raise ValueError("Both auxiliary partitions must contain both classes")

    numeric = [c for c, kind in feature_types.items() if kind == "numeric"]
    categorical = [c for c, kind in feature_types.items() if kind == "categorical"]
    transformers = []
    if numeric:
        transformers.append(
            ("numeric", SimpleImputer(strategy="median"), numeric)
        )
    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("fill", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(
                    handle_unknown="ignore", sparse_output=False
                )),
            ]),
            categorical,
        ))

    model = Pipeline([
        ("prepare", ColumnTransformer(transformers)),
        ("forest", RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            min_samples_leaf=3,
            random_state=seed,
            n_jobs=1,
        )),
    ])
    model.fit(X_fit, y[fit_ids])
    baseline_auc = float(roc_auc_score(
        y[probe_ids], model.predict_proba(X_probe)[:, 1]
    ))

    # Permute original columns before encoding, so a categorical feature
    # is assessed as one feature rather than unrelated encoded columns.
    importance = permutation_importance(
        model, X_probe, y[probe_ids],
        scoring="roc_auc",
        n_repeats=5,
        random_state=seed,
        n_jobs=1,
    )
    means = importance.importances_mean
    if not np.isfinite(means).all():
        raise ValueError("Nonfinite feature importance")

    weak = baseline_auc <= 0.5 or not (means > 0).any()
    result = {
        "format": "m4-ranking-v1",
        "columns": X_train.columns.tolist(),
        "feature_types": dict(feature_types),
        "importance_mean": means.tolist(),
        "importance_sd": importance.importances_std.tolist(),
        "baseline_auxiliary_auc": baseline_auc,
        "classes": classes,
        "training_ids_hash": fingerprint(X_train.index.tolist()),
        "training_features_hash": fingerprint(
            X_train.to_json(orient="split", double_precision=15)
        ),
        "training_labels_hash": fingerprint(labels.tolist()),
        "auxiliary_fit_ids": X_fit.index.tolist(),
        "auxiliary_probe_ids": X_probe.index.tolist(),
        "parameters": {
            "seed": seed,
            "auxiliary_probe_fraction": 0.2,
            "n_estimators": 100,
            "max_depth": 6,
            "min_samples_leaf": 3,
            "permutation_repeats": 5,
            "importance_metric": "roc_auc",
            "masking_order": "lower_importance_first",
        },
        "versions": {
            name: version(name)
            for name in ("numpy", "pandas", "scikit-learn")
        },
        "warning": (
            "Weak auxiliary ranking: inspect model performance and importance "
            "uncertainty before interpretation."
            if weak else None
        ),
        "tabdpt_run": False,
    }
    result["ranking_hash"] = fingerprint(result)
    return result


def select_partial_mask(
    query_missing_mask, row_ids, columns, ranking, *,
    fraction, strategy="importance", seed=0
):
    """Select context columns from each query's missing columns only.

    fraction is the share of missing columns selected, rounded half-up.
    strategy='random' supplies an equal-budget random-subset control.
    Random selections are stable when queries are reordered or batched.
    """
    _check_seed(seed)
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        raise ValueError("fraction must be a number")
    if not np.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("fraction must be in [0, 1]")
    if strategy not in {"importance", "random"}:
        raise ValueError("Unknown selection strategy")

    body = {k: v for k, v in ranking.items() if k != "ranking_hash"}
    if ranking.get("format") != "m4-ranking-v1":
        raise ValueError("Unknown ranking format")
    if fingerprint(body) != ranking.get("ranking_hash"):
        raise ValueError("Ranking hash mismatch")

    columns, row_ids = list(columns), list(row_ids)
    if columns != ranking["columns"]:
        raise ValueError("Feature names/order do not match ranking")
    if len(set(row_ids)) != len(row_ids):
        raise ValueError("Query row IDs must be unique")
    if not all(isinstance(v, str) for v in row_ids):
        raise ValueError("Require string query row IDs")

    missing = np.asarray(query_missing_mask)
    if missing.dtype != bool or missing.shape != (len(row_ids), len(columns)):
        raise ValueError("Require a boolean [queries, features] missing mask")
    scores = np.asarray(ranking["importance_mean"], dtype=float)
    if scores.shape != (len(columns),) or not np.isfinite(scores).all():
        raise ValueError("Invalid importance scores")

    # Ties retain the original feature order.
    ranked = np.argsort(scores, kind="stable")
    selected = np.zeros_like(missing)
    for i, row_id in enumerate(row_ids):
        candidates = np.flatnonzero(missing[i])
        count = int(np.floor(fraction * len(candidates) + 0.5))
        if strategy == "importance":
            order = ranked[missing[i, ranked]]
        else:
            row_seed = int(fingerprint(
                {"seed": seed, "row_id": row_id}
            )[:16], 16)
            order = np.random.default_rng(row_seed).permutation(candidates)
        selected[i, order[:count]] = True
    return selected


def main():
    """Command line: write one ranking JSON per dataset into a new or empty --output directory."""
    from .data import DATASETS, load_dataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", *DATASETS], default="all")
    parser.add_argument("--output", default="results/m4_rankings_v1")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Use a new or empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    names = list(DATASETS) if args.dataset == "all" else [args.dataset]

    for name in names:
        policy = "pima_clean" if name == "diabetes" else "as_provided"
        bundle = load_dataset(name, 42, policy)
        ranking = fit_feature_ranking(
            bundle.train.X, bundle.train.y, bundle.feature_types
        )
        payload = {
            "dataset_metadata": bundle.metadata,
            "ranking": ranking,
        }
        path = output / f"{name}.json"
        with path.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
        print(
            f"{name}: saved {path}; auxiliary AUC="
            f"{ranking['baseline_auxiliary_auc']:.4f}; "
            f"warning={ranking['warning']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
