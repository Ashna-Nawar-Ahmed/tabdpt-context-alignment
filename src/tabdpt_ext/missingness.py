"""Observed-only synthetic masks with an explicit nonempty-query constraint."""
import json
from pathlib import Path
import numpy as np

from .contracts import MissingnessResult, fingerprint, validate_frame


def generate_missingness(X_query, observed_mask, mechanism, rate, seed):
    """Use combined natural+synthetic masks for alignment, before imputation.

    MCAR starts with Bernoulli(rate) per observed cell; if this erases a row,
    one randomly selected observed value is retained. Thus it is constrained
    MCAR, not strict independent MCAR. For outages, one group = this call.
    Select round-half-up(rate * n_features) columns in random order, skipping
    any column that would erase a row's last observation. A skipped column
    stays available for ALL rows, preserving a genuinely shared outage.
    """
    validate_frame(X_query)
    observed = np.asarray(observed_mask)
    if observed.dtype != bool or observed.shape != X_query.shape:
        raise ValueError("observed_mask must be a same-shaped boolean array")
    if not np.array_equal(observed, X_query.notna().to_numpy()):
        raise ValueError("observed_mask must describe the pre-synthetic query")
    if (~observed.any(axis=1)).any():
        raise ValueError("Input has naturally all-missing rows; cannot fabricate observations")
    if not np.isfinite(rate) or not 0 <= rate <= 1:
        raise ValueError("rate must be in [0, 1]")
    rng = np.random.default_rng(seed)
    synthetic = np.zeros(X_query.shape, dtype=bool)
    selected, repaired, skipped = [], 0, 0
    if mechanism == "mcar":
        synthetic = (rng.random(X_query.shape) < rate) & observed
        for i in np.flatnonzero((observed & ~synthetic).sum(axis=1) == 0):
            synthetic[i, rng.choice(np.flatnonzero(observed[i]))] = False
            repaired += 1
    elif mechanism == "shared_columns":
        requested = int(np.floor(rate * X_query.shape[1] + 0.5))
        remaining = observed.sum(axis=1).copy()
        for j in rng.permutation(X_query.shape[1]):
            if len(selected) == requested:
                break
            after = remaining - observed[:, j]
            if (after < 1).any():
                skipped += 1
                continue
            selected.append(int(j))
            synthetic[:, j] = observed[:, j]
            remaining = after
    else:
        raise ValueError("mechanism must be mcar or shared_columns")
    natural = ~observed
    masked = X_query.mask(synthetic)
    identity = {"row_ids": X_query.index.tolist(), "columns": X_query.columns.tolist(),
                "natural": natural.tolist(), "synthetic": synthetic.tolist()}
    meta = {"mechanism": mechanism, "requested_rate": float(rate), "mask_seed": int(seed),
            "realized_observed_cell_rate": float(synthetic.sum() / observed.sum()),
            "selected_columns": [X_query.columns[j] for j in selected],
            "retained_rows_mcar": repaired, "skipped_outage_columns": skipped,
            "alignment_mask_policy": "combined", "mask_hash": fingerprint(identity),
            "row_ids": X_query.index.tolist(), "columns": X_query.columns.tolist()}
    return MissingnessResult(masked, natural.copy(), synthetic, natural | synthetic, meta)


def save_missingness(result, path):
    """Safe NPZ without pickled objects; metadata includes ordered IDs and columns."""
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Mask artifact path must end with .npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, natural=result.natural_missing_mask,
                        synthetic=result.synthetic_mask, combined=result.combined_missing_mask,
                        metadata=np.array(json.dumps(result.metadata, allow_nan=False)))
