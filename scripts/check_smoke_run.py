"""Check one smoke-test run of condition 004 against committed reference hashes.

Needs no Windows prediction files: the reference (scripts/tacc/reference_condition004.json)
holds only hashes, mask counts and the Windows fp32 ROC-AUC per method.

Always enforced (exit 1 on failure):
- GPU execution (inference on cuda) and the pinned checkpoint (SHA256 inside the
  checkpoint identifier) with the expected attention setting (--precision);
- prepared-input integrity: split, training data, labels, masked queries, masks,
  ranking, source/split/mask/query/target hashes equal the reference;
- model outputs: every expected method present with status ok, probabilities
  finite, in [0, 1], rows summing to 1, the reference class order and query order;
- fixed context retrieval: M1-M4/I1/I2 share one context (the reference row IDs,
  native full-context policy, size = training rows), M0 uses the same policy;
- context masks: M1/I1/I2 mask nothing, M2 masks as many cells as M3, M4 masks at
  most M3's cells, and every method's mask hash equals the reference.

Enforced only when it is a fair comparison (fp32 and identical imputed queries and
preprocessing): |ROC-AUC - Windows fp32 ROC-AUC| <= --max-auc-diff. Otherwise reported.

    python scripts/check_smoke_run.py RUN_DIR --precision fp32 --output check.json
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

REFERENCE = Path(__file__).resolve().parent / "tacc" / "reference_condition004.json"
STRICT_INPUTS = ("split_manifest", "train_X", "train_y", "query_masked", "masks")
IMPUTED_INPUTS = ("query_median_mode", "query_knn")
ZERO_MASK = ("M1", "I1", "I2")


def check(run_dir, reference, precision, max_auc_diff=1e-3):
    run_dir, ref = Path(run_dir), reference
    errors, warnings, report = [], [], {}
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    records = {}
    for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["run_label"] in records:
                errors.append(f"duplicate record {r['run_label']}")
            records[r["run_label"]] = r

    # Execution: GPU, checkpoint, attention setting.
    identity = run["inference_identity"]
    if identity.get("device_type") != "cuda":
        errors.append(f"inference device {identity.get('device_type')}, expected cuda")
    if run["model"].get("checkpoint") != ref["checkpoint"]:
        errors.append(f"checkpoint {run['model'].get('checkpoint')} != {ref['checkpoint']}")
    want_flash = precision == "flash"
    if bool(identity.get("use_flash")) != want_flash:
        errors.append(f"use_flash={identity.get('use_flash')} but --precision {precision}")
    report["environment"] = {k: run["model"].get(k) for k in ("gpu", "torch", "cuda")}
    report["inference_identity"] = identity

    # Prepared-input integrity.
    if run["condition"]["condition_id"] != ref["condition_id"]:
        errors.append(f"condition {run['condition']['condition_id']} != {ref['condition_id']}")
    got = {k: v["sha256"] for k, v in run["input_artifacts"].items()}
    for key in STRICT_INPUTS:
        if got.get(key) != ref["input_artifacts_sha256"][key]:
            errors.append(f"input {key} sha256 differs from the reference")
    same_imputed = all(got.get(k) == ref["input_artifacts_sha256"][k] for k in IMPUTED_INPUTS)
    same_preprocessing = run["preprocessing_hash"] == ref["preprocessing_hash"]
    if not same_imputed:
        warnings.append("imputed query files differ from the reference (floating point?); AUC not gated")
    if not same_preprocessing:
        warnings.append("preprocessing hash differs from the reference; AUC not gated")
    if (run.get("m4_ranking") or {}).get("ranking_hash") != ref["m4_ranking_hash"]:
        errors.append("M4 ranking hash differs from the reference")
    if list(run["classes"]) != ref["classes"]:
        errors.append(f"classes {run['classes']} != {ref['classes']}")

    # Expected methods, all successful.
    expected = ["M0", *ref["labels"]]
    missing = sorted(set(expected) - set(records))
    if missing:
        errors.append(f"missing methods {missing}")
    for label, r in records.items():
        if r.get("status") != "ok":
            errors.append(f"{label}: status {r.get('status')} ({r.get('error')})")
        for key in ("mask_hash", "split_hash", "source_sha256", "query_ids_hash", "target_hash", "n_queries"):
            if r.get(key) != ref[key]:
                errors.append(f"{label}: {key} differs from the reference")

    # Model outputs.
    query_ids = None
    for label in records:
        path = run_dir / "predictions" / f"{label}.json"
        if not path.is_file():
            errors.append(f"{label}: prediction file missing")
            continue
        pred = json.loads(path.read_text(encoding="utf-8"))
        p = np.asarray(pred["probabilities"], dtype=float)
        if pred["probability_classes"] != ref["classes"]:
            errors.append(f"{label}: probability class order {pred['probability_classes']}")
        if p.shape != (ref["n_queries"], len(ref["classes"])):
            errors.append(f"{label}: probabilities shape {p.shape}")
            continue
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            errors.append(f"{label}: probabilities not finite or outside [0, 1]")
        if np.abs(p.sum(1) - 1).max() > 1e-6:
            errors.append(f"{label}: probability rows do not sum to 1")
        query_ids = query_ids or pred["query_ids"]
        if pred["query_ids"] != query_ids:
            errors.append(f"{label}: query order differs from the other methods")

    # Fixed context retrieval.
    for method, ctx in run["contexts"].items():
        if ctx["policy"] != ref["retrieval_policy"] or ctx["context_size"] != ref["n_train"]:
            errors.append(f"context {method}: policy {ctx['policy']} size {ctx['context_size']}")
        if method != "M0":
            if ctx["source"] != "query_masked":
                errors.append(f"context {method}: retrieved from {ctx['source']}, not the incomplete query")
            if ctx["context_ids_hash"] != ref["context_ids_hash"]:
                errors.append(f"context {method}: row IDs differ from the reference context")
    for label, r in records.items():
        if label != "M0" and r.get("context_ids_hash") != ref["context_ids_hash"]:
            errors.append(f"{label}: record context differs from the shared frozen context")

    # Context masks.
    cells = {k: r.get("masked_context_cells_per_query") for k, r in records.items()}
    for label in ZERO_MASK:
        if label in cells and cells[label] != 0:
            errors.append(f"{label}: masks {cells[label]} context cells per query, expected 0")
    if "M2" in cells and "M3" in cells and not math.isclose(cells["M2"], cells["M3"]):
        errors.append(f"M2 budget {cells['M2']} != M3 {cells['M3']}")
    for label, r in records.items():
        if label.startswith("M4_") and cells[label] > cells.get("M3", math.inf) + 1e-12:
            errors.append(f"{label}: masks more cells than M3")
        if label in ref["labels"] and r.get("context_mask_hash") != ref["labels"][label]["context_mask_hash"]:
            errors.append(f"{label}: context mask differs from the reference")

    # ROC-AUC against the Windows fp32 run.
    gate_auc = precision == "fp32" and same_imputed and same_preprocessing
    rows = []
    for label, info in ref["labels"].items():
        if label not in records or records[label].get("roc_auc") is None:
            continue
        diff = abs(records[label]["roc_auc"] - info["roc_auc_fp32_windows"])
        rows.append({"run_label": label, "roc_auc": records[label]["roc_auc"],
                     "roc_auc_windows_fp32": info["roc_auc_fp32_windows"], "abs_diff": diff})
        if diff > max_auc_diff:
            (errors if gate_auc else warnings).append(
                f"{label}: |dAUC| vs Windows fp32 {diff:.2e} > {max_auc_diff:g}")
    report.update(auc_vs_windows=rows, auc_gated=gate_auc, masked_cells_per_query=cells,
                  errors=errors, warnings=warnings, passed=not errors, run_dir=str(run_dir),
                  precision=precision, reference=ref["description"])
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--precision", required=True, choices=["fp32", "flash"])
    p.add_argument("--reference", default=str(REFERENCE))
    p.add_argument("--max-auc-diff", type=float, default=1e-3)
    p.add_argument("--output", help="write the report JSON here (must not exist)")
    args = p.parse_args(argv)
    ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    report = check(args.run_dir, ref, args.precision, args.max_auc_diff)
    for row in report["auc_vs_windows"]:
        print(f"{row['run_label']:<22} AUC {row['roc_auc']:.4f}  Windows fp32 {row['roc_auc_windows_fp32']:.4f}"
              f"  |d| {row['abs_diff']:.1e}")
    print(f"AUC gated: {report['auc_gated']}  environment: {report['environment']}")
    for w in report["warnings"]:
        print("WARNING:", w)
    for e in report["errors"]:
        print("ERROR:", e)
    print("PASSED" if report["passed"] else "FAILED")
    if args.output:
        with open(args.output, "x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
