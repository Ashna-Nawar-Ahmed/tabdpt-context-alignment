"""Choose the M4 fraction from validation runs only (run_model_condition.py outputs).

For each M4 setting, pairs it with M1 on every validation condition
(evaluation.paired_deltas), averages paired differences over mask seeds
(evaluation.aggregate_seeds), then over mechanism x rate cells. The selected
fraction maximises the mean paired ROC-AUC difference for the importance
strategy (ties: lower log-loss difference). The random strategy is the
equal-budget control and is reported, not selected. Test-split records are
refused, so test labels cannot influence the choice.

Example:
    python scripts/select_m4_fraction.py --runs results/model_runs/val_diabetes_v1 \
        --output results/model_runs/val_diabetes_v1_m4_selection.json
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from tabdpt_ext.evaluation import aggregate_seeds, paired_deltas


def load_records(root):
    """Read all results.jsonl records under a batch; refuse anything but validation records."""
    records = []
    for path in sorted(Path(root).glob("*/results.jsonl")):
        records += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not records:
        raise FileNotFoundError(f"No results.jsonl under {root}")
    splits = {r.get("query_split") for r in records}
    if splits != {"val"}:
        raise PermissionError(f"Selection must use validation records only; found {sorted(map(str, splits))}")
    return records


def summarise(records):
    """Mean paired change versus M1 for each run label (mask seeds first, then cells)."""
    baseline = [r for r in records if r["method"] == "M1"]
    labels = sorted({r["run_label"] for r in records if r["method"] not in ("M0", "M1")})
    rows = []
    for label in labels:
        batch = baseline + [r for r in records if r["run_label"] == label]
        summary = aggregate_seeds(paired_deltas(batch))
        wide = summary.pivot_table(index=["mechanism", "requested_rate"], columns="metric",
                                   values="mean_delta", aggfunc="first")
        counts = summary.groupby("metric")[["n_valid", "n_failed"]].sum()
        config = next(r["method_config"] for r in records if r["run_label"] == label)
        rows.append({"run_label": label, "method": label.split("_")[0], **config,
                     "cells": len(wide), "n_valid_pairs": int(counts.loc["roc_auc", "n_valid"]),
                     "n_failed_pairs": int(counts.loc["roc_auc", "n_failed"]),
                     **{f"mean_delta_{m}": float(wide[m].mean()) for m in wide.columns},
                     "per_cell_delta_roc_auc": {f"{k[0]}@{k[1]:g}": float(v)
                                                for k, v in wide["roc_auc"].items()}})
    return pd.DataFrame(rows)


def main():
    """Pick the importance fraction with the largest mean ROC-AUC change and write the selection."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, help="directory of run_model_condition.py outputs")
    p.add_argument("--output", required=True, help="selection JSON (CSV written alongside)")
    args = p.parse_args()
    records = load_records(args.runs)
    table = summarise(records)
    candidates = table[(table.method == "M4") & (table.strategy == "importance")]
    if candidates.empty:
        raise ValueError("No importance-strategy M4 runs found")
    best = candidates.sort_values(["mean_delta_roc_auc", "mean_delta_log_loss"],
                                  ascending=[False, True]).iloc[0]
    control = table[(table.method == "M4") & (table.strategy == "random") &
                    (table.fraction == best.fraction)]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.drop(columns="per_cell_delta_roc_auc").to_csv(out.with_suffix(".csv"), index=False)
    result = {
        "rule": "max mean paired ROC-AUC delta vs M1 over validation mechanism x rate cells "
                "(mask seeds averaged first); importance strategy only; tie -> lower log-loss delta",
        "selected_fraction": float(best.fraction), "selected_run_label": best.run_label,
        "selected_mean_delta_roc_auc": float(best.mean_delta_roc_auc),
        "random_control_mean_delta_roc_auc": (float(control.iloc[0].mean_delta_roc_auc)
                                              if len(control) else None),
        "ranking_hash": best.ranking_hash, "datasets": sorted({r["dataset"] for r in records}),
        "n_conditions": len({r["condition_id"] for r in records}),
        "experiment_code_commits": sorted({r["experiment_code_commit"] for r in records}),
        "table": json.loads(table.to_json(orient="records")),
    }
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(table.drop(columns="per_cell_delta_roc_auc").to_string(index=False))
    print(f"\nSelected M4 fraction: {result['selected_fraction']:g} "
          f"(mean dAUC {result['selected_mean_delta_roc_auc']:+.4f}; random control "
          f"{result['random_control_mean_delta_roc_auc']})")


if __name__ == "__main__":
    main()
