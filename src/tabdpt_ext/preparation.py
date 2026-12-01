"""Prepare reproducible extension inputs; never run a model or select a method."""
import csv
import hashlib
import itertools
import json
from importlib.metadata import version
from pathlib import Path
import platform
import subprocess

import numpy as np
import pandas as pd

from .contracts import fingerprint, validate_frame
from .data import DATASETS, load_dataset, save_split_manifest
from .imputation import TrainPoolImputer
from .missingness import generate_missingness, save_missingness

FORMAT_VERSION = "prepared-grid-1"
CONFIG_KEYS = {"datasets", "mechanisms", "rates", "mask_seeds", "split_seed",
               "query_split", "n_neighbors"}
SUMMARY_FIELDS = ["condition_id", "dataset", "query_split", "mechanism",
                  "requested_rate", "mask_seed", "status", "error",
                  "query_rows", "features", "realized_observed_cell_rate",
                  "realized_column_rate", "retained_rows_mcar",
                  "skipped_outage_columns", "mask_hash", "manifest", "model_run"]


def validate_config(config):
    """Reject typos/duplicates before downloading data or creating outputs."""
    if not isinstance(config, dict) or set(config) != CONFIG_KEYS:
        raise ValueError(f"Config must contain exactly: {sorted(CONFIG_KEYS)}")
    for key in ("datasets", "mechanisms", "rates", "mask_seeds"):
        values = config[key]
        if not isinstance(values, list) or not values:
            raise ValueError(f"{key} must be a nonempty list")
        if len({json.dumps(v, sort_keys=True) for v in values}) != len(values):
            raise ValueError(f"Duplicate values in {key}")
    if any(not isinstance(v, str) or v not in DATASETS for v in config["datasets"]):
        raise ValueError("Unknown dataset")
    if any(v not in ("mcar", "shared_columns") for v in config["mechanisms"]):
        raise ValueError("Unknown missingness mechanism")
    rates = config["rates"]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or
           not np.isfinite(v) or not 0 <= v <= 1 for v in rates):
        raise ValueError("Rates must be finite numbers in [0, 1]")
    if len(set(rates)) != len(rates):
        raise ValueError("Duplicate rates")
    for v in [config["split_seed"], *config["mask_seeds"]]:
        if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < 2**32:
            raise ValueError("Seeds must be integers in [0, 2**32)")
    if config["query_split"] not in ("val", "test"):
        raise ValueError("query_split must be val or test")
    k = config["n_neighbors"]
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("n_neighbors must be a positive integer")
    return config


def planned_conditions(config):
    """Expand a grid config into one entry per dataset x mechanism x rate x mask seed."""
    validate_config(config)
    return [dict(dataset=d, query_split=config["query_split"], mechanism=m,
                 requested_rate=float(r), mask_seed=s)
            for d, m, r, s in itertools.product(config["datasets"], config["mechanisms"],
                                               config["rates"], config["mask_seeds"])]


def _write_json(path, value):
    """Replace a complete file atomically; no partial index on interruption."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_frame(X, feature_types, path):
    """JSON with explicit schema/order, null for NaN, and round-trip floats.

    Original units and category strings are preserved. No encoder is fitted.
    These are feature-only artifacts, not pickled Python objects.
    """
    validate_frame(X, feature_types)
    if not all(isinstance(v, str) for v in X.index):
        raise ValueError("Prepared artifacts require string source row IDs")
    rows = [[None if pd.isna(value) else (float(value) if feature_types[c] == "numeric"
                                        else value)
             for c, value in zip(X.columns, row)]
            for row in X.itertuples(index=False, name=None)]
    _write_json(path, {"format_version": FORMAT_VERSION, "row_ids": X.index.tolist(),
                       "index_name": X.index.name, "columns": X.columns.tolist(),
                       "feature_types": feature_types, "values": rows})


def load_frame(path):
    """Read a feature artifact for the adapter without consulting any labels."""
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if obj["format_version"] != FORMAT_VERSION:
        raise ValueError("Unsupported prepared frame format")
    X = pd.DataFrame(obj["values"], columns=obj["columns"],
                     index=pd.Index(obj["row_ids"], name=obj["index_name"]))
    for c in X:
        X[c] = X[c].astype(float if obj["feature_types"][c] == "numeric" else object)
        if obj["feature_types"][c] == "categorical":
            X[c] = X[c].where(X[c].notna(), np.nan)
    types = {c: obj["feature_types"][c] for c in obj["columns"]}
    validate_frame(X, types)
    return X


def _save_labels(y, path):
    _write_json(path, {"row_ids": y.index.tolist(), "labels": y.tolist()})


def _artifact(path, root):
    return {"path": path.relative_to(root).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _code_state():
    repo = Path(__file__).resolve().parents[2]
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo,
                              capture_output=True, text=True, check=True, timeout=5)
        status = subprocess.run(["git", "status", "--porcelain"], cwd=repo,
                                capture_output=True, text=True, check=True, timeout=5)
        return {"commit": head.stdout.strip(), "dirty": bool(status.stdout.strip())}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def _write_progress(root, rows, config_hash):
    _write_json(root / "index.json", {"format_version": FORMAT_VERSION,
                "config_hash": config_hash, "model_run": False, "conditions": rows,
                "counts": {s: sum(r["status"] == s for r in rows)
                           for s in ("pending", "ok", "failed")}})
    tmp = root / "summary.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(root / "summary.csv")


def prepare_grid(config, output, *, cache_dir="data/openml", progress=print):
    """Return every planned condition, including failures; reuse train-only fits.

    Output must be new/empty. An interrupted run leaves pending conditions in
    index.json. There is deliberately no implicit resume or artifact overwrite.
    """
    conditions = planned_conditions(config)
    root = Path(output)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"Output is not an empty directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    config_hash = fingerprint(config)
    _write_json(root / "config.json", config)
    # Source file hashes make uncommitted additions identifiable as well.
    source_files = [Path(__file__), *[Path(__file__).with_name(n + ".py")
                    for n in ("contracts", "data", "missingness", "imputation")]]
    _write_json(root / "run.json", {"format_version": FORMAT_VERSION,
                "config_hash": config_hash, "model_run": False,
                "python": platform.python_version(),
                "packages": {n: version(n) for n in ("numpy", "pandas", "scikit-learn")},
                "code": _code_state(), "source_sha256": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}})
    rows = [{**c, "condition_id": f"{i:03d}_{c['dataset']}_{fingerprint(c)[:12]}",
             "status": "pending", "error": "", "model_run": False}
            for i, c in enumerate(conditions, 1)]
    _write_progress(root, rows, config_hash)
    for name in config["datasets"]:
        group = [r for r in rows if r["dataset"] == name]
        try:
            policy = "pima_clean" if name == "diabetes" else "as_provided"
            bundle = load_dataset(name, config["split_seed"], policy, cache_dir=cache_dir)
            query = getattr(bundle, config["query_split"])
            # Only training features enter either fit. Held-out labels are never read
            # by masking or imputation; writing them below is for later scoring only.
            imputers = {m: TrainPoolImputer(m, config["n_neighbors"]).fit(
                bundle.train.X, bundle.feature_types) for m in ("median_mode", "knn")}
            dataset_dir = root / "datasets" / name
            save_split_manifest(bundle, dataset_dir / "split_manifest.json")
            save_frame(bundle.train.X, bundle.feature_types, dataset_dir / "train_X.json")
            _save_labels(bundle.train.y, dataset_dir / "train_y.json")
            reference = root / "evaluation" / name
            save_frame(query.X, bundle.feature_types, reference / "query_reference_X.json")
            _save_labels(query.y, reference / "query_y.json")
            common = {"split_manifest": _artifact(dataset_dir / "split_manifest.json", root),
                      "train_X": _artifact(dataset_dir / "train_X.json", root),
                      "train_y": _artifact(dataset_dir / "train_y.json", root)}
            evaluation = {k: _artifact(reference / filename, root) for k, filename in
                          (("query_reference_X", "query_reference_X.json"),
                           ("query_y", "query_y.json"))}
        except Exception as exc:
            for row in group:
                row.update(status="failed", error=f"dataset preparation: {type(exc).__name__}: {exc}")
            _write_progress(root, rows, config_hash)
            if progress:
                progress(f"{name}: FAILED dataset preparation ({type(exc).__name__}: {exc})")
            continue
        for row in group:
            try:
                condition_dir = root / "conditions" / row["condition_id"]
                missing = generate_missingness(query.X, query.X.notna().to_numpy(),
                                               row["mechanism"], row["requested_rate"], row["mask_seed"])
                save_frame(missing.X_masked, bundle.feature_types, condition_dir / "query_masked.json")
                save_missingness(missing, condition_dir / "masks.npz")
                artifacts = {"query_masked": _artifact(condition_dir / "query_masked.json", root),
                             "masks": _artifact(condition_dir / "masks.npz", root)}
                imputation = {}
                for method, imputer in imputers.items():
                    repaired = imputer.transform(missing.X_masked)
                    remaining = int(repaired.isna().to_numpy().sum())
                    if remaining:
                        raise ValueError(f"{method} left {remaining} missing cells")
                    path = condition_dir / f"query_{method}.json"
                    save_frame(repaired, bundle.feature_types, path)
                    artifacts[f"query_{method}"] = _artifact(path, root)
                    imputation[method] = {"remaining_missing": remaining,
                        "n_neighbors": config["n_neighbors"] if method == "knn" else None,
                        "train_feature_hash": imputer.train_feature_hash_,
                        "train_ids_hash": imputer.train_ids_hash_}
                meta = missing.metadata
                row.update(query_rows=len(query.X), features=query.X.shape[1],
                    realized_observed_cell_rate=meta["realized_observed_cell_rate"],
                    realized_column_rate=(len(meta["selected_columns"]) / query.X.shape[1]
                                          if row["mechanism"] == "shared_columns" else None),
                    retained_rows_mcar=meta["retained_rows_mcar"],
                    skipped_outage_columns=meta["skipped_outage_columns"], mask_hash=meta["mask_hash"])
                manifest = condition_dir / "manifest.json"
                _write_json(manifest, {"format_version": FORMAT_VERSION,
                    "condition": {k: row[k] for k in ("condition_id", *conditions[0].keys())},
                    "config_hash": config_hash, "source_sha256": bundle.metadata["source_sha256"],
                    "split_hash": bundle.metadata["split_hash"], "classes": list(bundle.classes),
                    "model_run": False, "missingness": meta, "imputation": imputation,
                    "inference_inputs": {**common, **artifacts}, "evaluation_only": evaluation})
                row.update(status="ok", manifest=manifest.relative_to(root).as_posix())
            except Exception as exc:
                row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            _write_progress(root, rows, config_hash)
            if progress:
                progress(f"{row['condition_id']}: {row['status']}" +
                         (f" — {row['error']}" if row["error"] else ""))
    return rows
