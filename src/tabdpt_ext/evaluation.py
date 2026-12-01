"""Binary metrics, explicit probability column order, and strict paired results."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from .contracts import fingerprint

METRICS = ("roc_auc", "balanced_accuracy", "log_loss", "accuracy")
# Same keys for paired methods: exclude method, timing and method hyperparameters.
PAIR_KEYS = ["dataset", "openml_id", "openml_version", "source_sha256", "protocol",
             "preprocessing_policy", "split_seed", "split_hash", "mask_seed", "mechanism",
             "requested_rate", "mask_hash", "query_ids_hash", "target_hash", "classes_hash",
             "context_ids_hash", "context_size", "checkpoint", "model_code_commit",
             "experiment_code_commit", "preprocessing_hash", "alignment_mask_policy",
             "inference_config_hash"]


def classification_metrics(y_true, probabilities, *, classes, probability_classes):
    """classes[1] is positive. Both label lists are mandatory, never inferred."""
    classes, probability_classes = tuple(classes), tuple(probability_classes)
    if len(classes) != 2 or len(set(classes)) != 2:
        raise ValueError("Require exactly two distinct class labels")
    if len(probability_classes) != 2 or set(probability_classes) != set(classes):
        raise ValueError("Probability columns must cover the same two classes")
    y = np.asarray(y_true)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or not len(y) or not set(y).issubset(set(classes)):
        raise ValueError("Nonempty known one-dimensional target labels required")
    if p.shape != (len(y), 2) or not np.isfinite(p).all():
        raise ValueError("Expected finite probability array [n_queries, 2]")
    if (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-7, rtol=0):
        raise ValueError("Invalid probabilities; do not silently normalize logits")
    p = p[:, [probability_classes.index(c) for c in classes]]
    encoded = np.array([classes.index(v) for v in y])
    pred = np.argmax(p, axis=1)  # exact ties choose classes[0]
    both = len(np.unique(encoded)) == 2
    return {
        "roc_auc": float(roc_auc_score(encoded, p[:, 1])) if both else None,
        "balanced_accuracy": float(np.mean([np.mean(pred[encoded == c] == c) for c in (0, 1)])) if both else None,
        "log_loss": float(log_loss(encoded, p, labels=[0, 1])),
        "accuracy": float(accuracy_score(encoded, pred)),
        "n_queries": len(y),
        "metric_warning": None if both else "single_class: AUC and binary balanced accuracy undefined",
    }


def make_result_record(metadata, *, method, query_ids, y_true, classes,
                       context_row_ids, metrics=None, error=None,
                       latency_seconds=None, peak_gpu_memory_bytes=None):
    """context_row_ids are ORIGINAL IDs [query, context], not local positions.

    Pass observed inference timing/memory or None. Failures remain records.
    Commit/checkpoint fields must be real in experiments; smoke uses explicit mock markers.
    """
    ids = list(query_ids)
    labels = list(y_true)
    contexts = np.asarray(context_row_ids)
    if len(ids) != len(set(ids)) or len(ids) != len(labels) or not ids:
        raise ValueError("Require unique ordered query IDs aligned with targets")
    if contexts.ndim != 2 or contexts.shape[0] != len(ids) or not contexts.shape[1]:
        raise ValueError("Context ID array must have shape [queries, positive context size]")
    if (metrics is None) == (error is None):
        raise ValueError("Supply either successful metrics or an error")
    identity = {"query_ids_hash": fingerprint(ids), "target_hash": fingerprint(labels),
                "classes_hash": fingerprint(list(classes)), "context_ids_hash": fingerprint(contexts),
                "context_size": contexts.shape[1]}
    record = {**metadata, **identity}
    missing = set(PAIR_KEYS) - set(record)
    if missing or any(record[k] is None for k in PAIR_KEYS if k in record):
        raise ValueError(f"Missing experiment identity fields: {sorted(missing)}")
    if metrics is not None:
        if metrics.get("n_queries") != len(ids) or not set(METRICS).issubset(metrics):
            raise ValueError("Metrics do not match query count/schema")
    for value in (latency_seconds, peak_gpu_memory_bytes):
        if value is not None and (not np.isfinite(value) or value < 0):
            raise ValueError("Timing/memory must be nonnegative or None")
    record.update(method=method, status="ok" if error is None else "failed", error=error,
                  latency_seconds=latency_seconds, peak_gpu_memory_bytes=peak_gpu_memory_bytes)
    record.update(metrics if metrics is not None else {**dict.fromkeys(METRICS), "n_queries": len(ids)})
    return record


def write_results(records, path):
    """Write result records as JSON lines."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in records))


def paired_deltas(records, baseline="M1"):
    """Strict one-to-one matches, no silent dropping, raw method-minus-M1 deltas.

    M0 is excluded because it may retrieve different contexts. Failed matches
    stay in output with paired_status='failed' and null deltas. Call separately
    per method configuration if comparing multiple hyperparameter settings.
    """
    frame = pd.DataFrame(records)
    required = set(PAIR_KEYS + ["method", "status"] + list(METRICS))
    if not required.issubset(frame):
        raise ValueError("Incomplete result schema")
    if frame[PAIR_KEYS].isna().any().any():
        raise ValueError("Null pair identities")
    if frame.duplicated(PAIR_KEYS + ["method"]).any():
        raise ValueError("Duplicate method-condition records")
    base = frame[frame.method == baseline]
    other = frame[~frame.method.isin([baseline, "M0"])]
    if base.empty or other.empty:
        raise ValueError("Need baseline and at least one comparison method")
    outputs = []
    for method, rows in other.groupby("method", sort=True):
        joined = rows.merge(base[PAIR_KEYS + ["status"] + list(METRICS)], on=PAIR_KEYS,
                            how="outer", suffixes=("", "_baseline"), validate="one_to_one", indicator=True)
        if not (joined._merge == "both").all():
            raise ValueError(f"Unpaired conditions for {method}; check masks/query/context identities")
        ok = (joined.status == "ok") & (joined.status_baseline == "ok")
        joined["paired_status"] = np.where(ok, "ok", "failed")
        for metric in METRICS:
            joined[f"delta_{metric}"] = (pd.to_numeric(joined[metric]) -
                                          pd.to_numeric(joined[f"{metric}_baseline"])).where(ok)
        outputs.append(joined.drop(columns="_merge"))
    return pd.concat(outputs, ignore_index=True)


def aggregate_seeds(pairs):
    """Aggregate only mask seeds; retain split/model/settings and failure counts.

    SD uses ddof=1 (undefined with one valid seed); no invented confidence interval.
    """
    group_keys = [k for k in PAIR_KEYS if k not in {"mask_seed", "mask_hash", "context_ids_hash"}]
    summaries = []
    for keys, group in pairs.groupby(group_keys + ["method"], dropna=False, sort=False):
        if group.mask_seed.duplicated().any():
            raise ValueError("Duplicate mask seeds in aggregation group")
        identity = dict(zip(group_keys + ["method"], keys))
        for metric in METRICS:
            values = group.loc[group.paired_status == "ok", f"delta_{metric}"].dropna()
            summaries.append({**identity, "metric": metric, "n_conditions": len(group),
                              "n_failed": int((group.paired_status != "ok").sum()),
                              "n_valid": len(values),
                              "mean_delta": float(values.mean()) if len(values) else None,
                              "sd_delta": float(values.std(ddof=1)) if len(values) > 1 else None})
    return pd.DataFrame(summaries)


def plot_paired_deltas(summary, path, *, metric="roc_auc"):
    """Plot one condition's mean paired differences with SD bars; matplotlib optional."""
    import matplotlib.pyplot as plt
    selected = summary[summary.metric == metric]
    if selected.empty or selected.method.duplicated().any():
        raise ValueError("Filter to one condition with one row per method first")
    fig, ax = plt.subplots(figsize=(6, 4))
    try:
        good = selected[selected.mean_delta.notna()]
        ax.bar(good.method, good.mean_delta, yerr=good.sd_delta.fillna(0), capsize=3)
        ax.axhline(0, color="black", linewidth=.8)
        ax.set_ylabel(f"{metric}: method minus M1 (mean ± SD)")
        fig.tight_layout()
        fig.savefig(path, dpi=180)
    finally:
        plt.close(fig)
