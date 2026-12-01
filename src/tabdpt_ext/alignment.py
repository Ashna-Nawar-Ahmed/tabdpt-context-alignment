"""Context-column masks for M0-M4/I1/I2 and paired fixed-context prediction.

A context-column mask has shape [n_queries, n_features]; True means "treat this
feature as missing in every retrieved context row of this query". The backbone
applies it in TabDPT's model space with the native missing-value value (the
training mean after scaling), so a masked context cell is handled exactly like
a naturally missing training cell. Labels, context row IDs, query values and
row/feature order are never changed here.

The alignment mask is the saved combined (natural + synthetic) query mask from
BEFORE imputation; I1/I2 use it only to confirm identity, never to mask context.
"""
from dataclasses import dataclass

import numpy as np

from .contracts import fingerprint
from .feature_ranking import select_partial_mask

METHODS = ("M0", "M1", "M2", "M3", "M4", "I1", "I2")
QUERY_INPUT = {"M0": "query_reference_X", "M1": "query_masked", "M2": "query_masked",
               "M3": "query_masked", "M4": "query_masked", "I1": "query_median_mode",
               "I2": "query_knn"}
ALIGNMENT_MASK_POLICY = "combined"  # natural | synthetic, before imputation (missingness.py)


@dataclass(frozen=True)
class M4Settings:
    """M4 configuration: feature ranking, fraction of missing columns to hide, strategy and seed."""
    ranking: dict
    fraction: float
    strategy: str = "importance"
    seed: int = 0

    def identity(self):
        return {"ranking_hash": self.ranking["ranking_hash"], "fraction": float(self.fraction),
                "strategy": self.strategy, "seed": int(self.seed)}


def _check_mask(alignment_mask, row_ids, columns):
    mask = np.asarray(alignment_mask)
    if mask.dtype != bool or mask.shape != (len(row_ids), len(columns)):
        raise ValueError("alignment_mask must be boolean [n_queries, n_features]")
    if mask.all(axis=1).any():
        raise ValueError("A query has no observed feature")
    return mask


def random_equal_budget_mask(alignment_mask, row_ids, columns, *, seed=0):
    """M2: per query, as many random columns (from all features) as it has missing.

    Seeded per row ID, so selections do not depend on query order or batching.
    The chosen columns may include observed query features; that is the point
    of this control (removing information without matching it to the query).
    """
    mask = _check_mask(alignment_mask, row_ids, columns)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an integer in [0, 2**32)")
    selected = np.zeros_like(mask)
    for i, row_id in enumerate(row_ids):
        row_seed = int(fingerprint({"method": "M2", "seed": seed, "row_id": str(row_id)})[:16], 16)
        chosen = np.random.default_rng(row_seed).choice(mask.shape[1], int(mask[i].sum()), replace=False)
        selected[i, chosen] = True
    return selected


def context_column_mask(method, alignment_mask, row_ids, columns, *, m2_seed=0, m4=None):
    """Return the boolean context-column mask for one method."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}")
    mask = _check_mask(alignment_mask, row_ids, columns)
    if method in ("M0", "M1", "I1", "I2"):
        return np.zeros_like(mask)
    if method == "M2":
        return random_equal_budget_mask(mask, row_ids, columns, seed=m2_seed)
    if method == "M3":
        return mask.copy()
    if m4 is None:
        raise ValueError("M4 requires M4Settings (ranking, fraction, strategy, seed)")
    return select_partial_mask(mask, list(row_ids), list(columns), m4.ranking,
                               fraction=m4.fraction, strategy=m4.strategy, seed=m4.seed)


def verify_ranking(ranking, X_train):
    """The ranking must come from exactly this training pool (docs/methods.md, section 5)."""
    if ranking.get("training_ids_hash") != fingerprint(X_train.index.tolist()):
        raise ValueError("Ranking training IDs differ from the current training pool")
    features = fingerprint(X_train.to_json(orient="split", double_precision=15))
    if ranking.get("training_features_hash") != features:
        raise ValueError("Ranking training features differ from the current training pool")
    if ranking.get("columns") != X_train.columns.tolist():
        raise ValueError("Ranking feature order differs from the training schema")


def method_config(method, *, m2_seed=0, m4=None):
    """Method-specific settings kept as extra metadata, outside PAIR_KEYS."""
    if method == "M2":
        return {"m2_seed": m2_seed, "m2_candidates": "all_features"}
    if method == "M4":
        return m4.identity()
    return {}


def predict_with_context(backbone, X_query, context, method, alignment_mask, *, m2_seed=0, m4=None):
    """Fixed-context TabDPT prediction for one method.

    X_query must be the method's query input (QUERY_INPUT); context is the
    RetrievedContext frozen from the incomplete queries (or, for M0, the
    separate reference retrieval). Returns backbone.PredictionResult.
    """
    if list(X_query.index) != list(context.query_ids):
        raise ValueError("Query rows/order differ from the retrieved context")
    if method != "M0" and context.metadata.get("source") != "query_masked":
        raise ValueError("Paired methods must reuse context retrieved from the incomplete query")
    if method in ("M1", "M2", "M3", "M4") and not np.array_equal(
            np.asarray(alignment_mask), X_query.isna().to_numpy()):
        raise ValueError("Alignment mask does not match the incomplete query's missing cells")
    if method in ("I1", "I2") and X_query.isna().any().any():
        raise ValueError("Repaired query still contains missing values")
    columns = list(X_query.columns)
    mask = context_column_mask(method, alignment_mask, list(X_query.index), columns,
                               m2_seed=m2_seed, m4=m4)
    return backbone.predict_proba_fixed(X_query, context.positions, mask)
