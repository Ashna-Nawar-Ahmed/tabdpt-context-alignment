"""Train-only median/mode and mixed-type kNN query repair.

This kNN baseline uses RMS distance over mutually observed fields: numeric
differences divided by TRAIN population standard deviation, categorical
0/1 mismatches. It is a documented mixed-type baseline, not sklearn's
numeric-only KNNImputer and not missForest. Query batches never donate values.
"""
import numpy as np
import pandas as pd

from .contracts import fingerprint, validate_frame


def _mode(values):
    counts = pd.Series(values).value_counts()
    return sorted(counts[counts == counts.max()].index.tolist())[0]


class TrainPoolImputer:
    """Query repair fitted on training features only: I1 (median_mode) or I2 (knn)."""
    def __init__(self, method="median_mode", n_neighbors=5):
        if method not in {"median_mode", "knn"}:
            raise ValueError("method must be median_mode or knn")
        if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, int) or n_neighbors < 1:
            raise ValueError("n_neighbors must be a positive integer")
        self.method = method
        self.n_neighbors = n_neighbors

    def fit(self, X_train, feature_types):
        """No label argument. IDs must be stable and disjoint from held-out queries."""
        validate_frame(X_train, feature_types)
        train = X_train.copy(deep=True)
        fallback, scales = {}, {}
        for c, kind in feature_types.items():
            values = train[c].dropna()
            if values.empty:
                raise ValueError(f"Training column {c} is entirely missing; no train-only estimate exists")
            if kind == "numeric":
                values = values.astype(float)
                fallback[c] = float(values.median())
                std = float(values.std(ddof=0))
                scales[c] = std if std > 0 else 1.0
                train[c] = train[c].astype(float)
            else:
                fallback[c] = _mode(values)
                train[c] = train[c].astype(object)
        self._train = train
        self.feature_types_ = dict(feature_types)
        self.fallback_ = fallback
        self.scales_ = scales
        self.train_ids_hash_ = fingerprint(train.index.tolist())
        self.train_feature_hash_ = fingerprint(train.to_json(orient="split", double_precision=15))
        return self

    def _distances(self, query):
        sums = np.zeros(len(self._train), dtype=float)
        counts = np.zeros(len(self._train), dtype=int)
        for c, kind in self.feature_types_.items():
            if pd.isna(query[c]):
                continue
            good = self._train[c].notna().to_numpy()
            if kind == "numeric":
                delta = (self._train.loc[good, c].to_numpy(float) - float(query[c])) / self.scales_[c]
                sums[good] += delta ** 2
            else:
                sums[good] += (self._train.loc[good, c].to_numpy() != query[c]).astype(float)
            counts[good] += 1
        out = np.full(len(self._train), np.inf)
        valid = counts > 0
        out[valid] = np.sqrt(sums[valid] / counts[valid])
        return out

    def transform(self, X_query_masked):
        """Return a copy of the queries with every missing cell filled, in original units."""
        if not hasattr(self, "_train"):
            raise ValueError("Call fit on training features first")
        validate_frame(X_query_masked, self.feature_types_)
        if len(self._train.index.intersection(X_query_masked.index)):
            raise ValueError("Query IDs overlap training IDs; use globally unique source row IDs")
        out = X_query_masked.copy(deep=True)
        for c, kind in self.feature_types_.items():
            out[c] = out[c].astype(float if kind == "numeric" else object)
        for row_id, query in X_query_masked.iterrows():
            missing = query.index[query.isna()]
            if not len(missing):
                continue
            distances = self._distances(query) if self.method == "knn" else None
            for c in missing:
                value = self.fallback_[c]
                if self.method == "knn":
                    donors = np.flatnonzero(self._train[c].notna().to_numpy() & np.isfinite(distances))
                    # Ties use stable training row order, itself pinned by the loader.
                    order = np.argsort(distances[donors], kind="stable")
                    donors = donors[order[:self.n_neighbors]]
                    if len(donors):
                        values = self._train.iloc[donors][c]
                        value = float(values.mean()) if self.feature_types_[c] == "numeric" else _mode(values)
                out.at[row_id, c] = value
        return out


def impute_query(X_train, X_query_masked, feature_types, method, *, n_neighbors=5):
    """One-shot wrapper; reuse a fitted TrainPoolImputer across queries in real runs."""
    return TrainPoolImputer(method, n_neighbors).fit(X_train, feature_types).transform(X_query_masked)
