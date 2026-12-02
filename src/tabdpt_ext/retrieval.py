"""Context retrieval from incomplete queries, using TabDPT's own retrieval.

Policy (docs/tabdpt.md, section 5):
- context_size >= training rows: upstream skips retrieval and gives every query
  the whole training pool, in training order. We return those positions.
- otherwise: upstream exact FAISS L2 kNN over mean-imputed, standard-scaled
  training features. A missing query cell is mean-imputed before the search,
  exactly as upstream does.

retrieve_random_context is a control for the context-size ablation
(docs/tabdpt.md, section 10): k training rows drawn at random for each query,
ignoring feature values, so selection by similarity can be separated from size.

Only training features and the incomplete query enter retrieval. No labels,
no hidden query values and no repaired (I1/I2) values are accepted. Positions
are computed once and frozen for every paired method.
"""
from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np

from .backbone import full_context_positions
from .contracts import fingerprint

FORMAT = "tabdpt-context-v1"
POLICY_FULL = "native_full_training_context"
POLICY_KNN = "native_faiss_l2_knn_mean_imputed_query"
POLICY_RANDOM = "random_training_rows_without_replacement"


@dataclass
class RetrievedContext:
    """Frozen context rows for each query: positions into the training split and their row IDs."""
    positions: np.ndarray          # [n_queries, context_size] positions into training rows
    row_ids: np.ndarray            # same shape, original training row IDs
    query_ids: list
    policy: str
    context_size: int
    metadata: dict = field(default_factory=dict)

    def subset(self, n):
        """First n queries, preserving order (for small smoke runs)."""
        return RetrievedContext(self.positions[:n].copy(), self.row_ids[:n].copy(),
                                self.query_ids[:n], self.policy, self.context_size,
                                {**self.metadata, "query_subset": f"first_{n}"})

    @property
    def ids_hash(self):
        return fingerprint(self.row_ids.tolist())


def retrieve_context(backbone, X_query_masked, context_size=None, *, source="query_masked"):
    """Retrieve training contexts for incomplete queries with a fitted backbone.

    The backbone holds only training features/labels; FAISS uses features only.
    """
    if list(X_query_masked.columns) != backbone.columns:
        raise ValueError("Query columns/order differ from the training schema")
    k = int(context_size or backbone.config.context_size)
    n_train = len(backbone.train_row_ids)
    if k >= n_train:
        positions = full_context_positions(len(X_query_masked), n_train)
        _, unknown = backbone.retrieval_space(X_query_masked)  # schema/overlap checks
        policy, k = POLICY_FULL, n_train
    else:
        positions, unknown = backbone.native_knn_positions(X_query_masked, k)
        policy = POLICY_KNN
    if positions.shape != (len(X_query_masked), k) or positions.min() < 0 or positions.max() >= n_train:
        raise RuntimeError("Retrieval returned invalid training positions")
    row_ids = backbone.train_row_ids[positions]
    metadata = {
        "format": FORMAT, "source": source, "requested_context_size": context_size,
        "n_train": n_train, "training_ids_hash": backbone.preprocessing["training_ids_hash"],
        "training_features_hash": backbone.preprocessing["training_features_hash"],
        "query_ids_hash": fingerprint(X_query_masked.index.tolist()),
        "query_features_hash": fingerprint(X_query_masked.to_json(orient="split", double_precision=15)),
        "unknown_categories": unknown, "faiss_metric": backbone.config.faiss_metric,
        "tabdpt_version": backbone.tabdpt_version,
    }
    return RetrievedContext(positions, row_ids, X_query_masked.index.tolist(), policy, k, metadata)


def retrieve_random_context(backbone, X_query_masked, context_size, *, seed=0, source="query_masked"):
    """Random training rows per query: a selection control for the context-size ablation.

    For each query, k training positions are drawn without replacement from a
    generator seeded by (seed, query ID). The draw is therefore reproducible,
    independent of query order and batching, and nested across sizes: for one
    seed, the k = 128 rows are the first 128 of the k = 256 rows. Feature
    values and labels are never used to choose rows.
    """
    if list(X_query_masked.columns) != backbone.columns:
        raise ValueError("Query schema differs from training schema")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("Invalid random context seed")
    k = int(context_size)
    n_train = len(backbone.train_row_ids)
    if not (1 <= k < n_train):
        raise ValueError("Invalid random context size")
    _, unknown = backbone.retrieval_space(X_query_masked)  # schema/overlap checks, unseen categories
    positions = np.empty((len(X_query_masked), k), dtype=np.int64)
    for i, query_id in enumerate(X_query_masked.index):
        h = fingerprint(str(query_id))
        entropy = [seed, int(h[:8], 16), int(h[8:16], 16)]
        rng = np.random.default_rng(np.random.SeedSequence(entropy))
        # A full permutation, then a prefix: smaller k gives a subset of larger k.
        positions[i] = rng.permutation(n_train)[:k]
    row_ids = backbone.train_row_ids[positions]
    metadata = {
        "format": FORMAT, "source": source, "requested_context_size": k,
        "n_train": n_train, "training_ids_hash": backbone.preprocessing["training_ids_hash"],
        "training_features_hash": backbone.preprocessing["training_features_hash"],
        "query_ids_hash": fingerprint(X_query_masked.index.tolist()),
        "query_features_hash": fingerprint(X_query_masked.to_json(orient="split", double_precision=15)),
        "unknown_categories": unknown, "faiss_metric": None,
        "tabdpt_version": backbone.tabdpt_version,
        "selection_method": "random_without_replacement", "selection_seed": seed,
    }
    return RetrievedContext(positions, row_ids, X_query_masked.index.tolist(),
                            f"{POLICY_RANDOM}_seed{seed}", k, metadata)


def save_context(context, path):
    """Write a RetrievedContext as JSON; refuses to overwrite an existing file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": FORMAT, "policy": context.policy, "context_size": context.context_size,
               "query_ids": context.query_ids, "positions": context.positions.tolist(),
               "row_ids": context.row_ids.tolist(), "context_ids_hash": context.ids_hash,
               "metadata": context.metadata}
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, allow_nan=False)


def load_context(path, *, query_ids, train_row_ids):
    """Reload a cached context and verify it against the current queries/training pool."""
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if obj.get("format") != FORMAT:
        raise ValueError("Unknown context cache format")
    positions = np.asarray(obj["positions"], dtype=np.int64)
    train_row_ids = np.asarray(train_row_ids)
    if obj["query_ids"] != list(query_ids):
        raise ValueError("Cached context query IDs/order differ")
    if positions.max() >= len(train_row_ids) or train_row_ids[positions].tolist() != obj["row_ids"]:
        raise ValueError("Cached context does not match the training pool")
    context = RetrievedContext(positions, train_row_ids[positions], obj["query_ids"], obj["policy"],
                               obj["context_size"], obj["metadata"])
    if context.ids_hash != obj["context_ids_hash"]:
        raise ValueError("Cached context hash mismatch")
    return context
