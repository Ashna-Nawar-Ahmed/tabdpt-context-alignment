"""Check one smoke-test run of condition 004 against committed reference hashes.

Needs no Windows prediction files: the reference (scripts/tacc/reference_condition004.json)
holds only hashes, content digests, mask counts and the Windows fp32 ROC-AUC per method.

Always enforced (exit 1 on failure):
- GPU execution (inference on cuda) and the pinned checkpoint (SHA256 inside the
  checkpoint identifier) with the expected attention setting (--precision);
- prepared-input integrity for all seven inputs (split manifest, training
  features, training labels, masked queries, masks, both imputed queries): the file
  on disk must be the one the run verified, and its scientific content must equal
  the reference (see "Input content"); plus source/split/mask/query/target hashes;
- model outputs: every expected method present with status ok, probabilities
  finite, in [0, 1], rows summing to 1, the reference class order and query order;
- fixed context retrieval: M1-M4/I1/I2 share one context (the reference row IDs,
  native full-context policy, size = training rows), M0 uses the same policy;
- context masks: M1/I1/I2 mask nothing, M2 masks as many cells as M3, M4 masks at
  most M3's cells, and every method's mask hash equals the reference.

Enforced only when it is a fair comparison (fp32, identical imputed queries and
preprocessing): |ROC-AUC - Windows fp32 ROC-AUC| <= --max-auc-diff. Otherwise reported.

Input content. Raw file SHA256s are not portable: the Windows preparation wrote its
JSON in text mode (CRLF line endings), and an .npz is a zip whose bytes depend on the
platform (zip "create system" field) and the zlib build. An input whose raw SHA256
differs from the reference passes only if every content component is identical:
row IDs and their order, column order, feature types, every value exactly (JSON
floats round-trip, so equal digests mean equal doubles), missing-value positions,
labels, split membership, mask dtype/shape/positions and mask metadata. Any
difference fails, and the report names the component that differs.

    python scripts/check_smoke_run.py RUN_DIR --precision fp32 --output check.json
    python scripts/check_smoke_run.py --prepared-root PREPARED_VAL    # inputs only, CPU
    python scripts/check_smoke_run.py --describe-inputs PREPARED_VAL  # digests as JSON
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

REFERENCE = Path(__file__).resolve().parent / "tacc" / "reference_condition004.json"
STRICT_INPUTS = ("split_manifest", "train_X", "train_y", "query_masked", "masks")
IMPUTED_INPUTS = ("query_median_mode", "query_knn")
INPUTS = STRICT_INPUTS + IMPUTED_INPUTS
FRAME_INPUTS = ("train_X", "query_masked", *IMPUTED_INPUTS)
MASK_ARRAYS = ("natural", "synthetic", "combined")
CONTENT_VERSION = "input-content-v1"
ZERO_MASK = ("M1", "I1", "I2")


def _digest(value):
    """SHA256 of canonical JSON (sorted keys, no whitespace, shortest round-trip floats)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _frame_content(obj):
    rows, cols, ids = obj["values"], obj["columns"], obj["row_ids"]
    if len(rows) != len(ids) or any(len(r) != len(cols) for r in rows):
        raise ValueError("frame values do not match row IDs and columns")
    return {"shape": [len(rows), len(cols)], "row_ids": _digest(ids),
            "columns": _digest([obj["index_name"], cols]),
            "feature_types": _digest(obj["feature_types"]),
            "missing_positions": _digest([[i, j] for i, r in enumerate(rows)
                                          for j, v in enumerate(r) if v is None]),
            "values": _digest(rows), "document": _digest(obj)}


def _labels_content(obj):
    if len(obj["row_ids"]) != len(obj["labels"]):
        raise ValueError("labels do not match row IDs")
    return {"shape": [len(obj["labels"])], "row_ids": _digest(obj["row_ids"]),
            "labels": _digest(obj["labels"]), "document": _digest(obj)}


def _split_content(obj):
    out = {f"split_ids.{k}": _digest(v) for k, v in sorted(obj["split_ids"].items())}
    out.update(classes=_digest(obj["classes"]), feature_types=_digest(obj["feature_types"]),
               document=_digest(obj))
    return out


def _masks_content(path):
    with np.load(path, allow_pickle=False) as saved:
        keys = sorted(saved.files)
        arrays = {k: saved[k] for k in keys}
    out = {"keys": _digest(keys)}
    for name in MASK_ARRAYS:
        if name not in arrays:
            raise ValueError(f"mask array {name} missing")
        a = arrays[name]
        out[f"{name}.dtype_shape"] = _digest([a.dtype.str, list(a.shape)])
        out[f"{name}.true_positions"] = _digest(np.argwhere(a).tolist())
    out["metadata"] = _digest(json.loads(str(arrays["metadata"].item())))
    out["document"] = _digest(out)
    return out


def describe_input(key, path):
    """Raw SHA256, SHA256 after CRLF -> LF (JSON only) and content digests of one input."""
    raw = Path(path).read_bytes()
    info = {"sha256": hashlib.sha256(raw).hexdigest(), "sha256_crlf_to_lf": None}
    if key == "masks":
        info["content"] = _masks_content(path)
        return info
    info["sha256_crlf_to_lf"] = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    obj = json.loads(raw.decode("utf-8"))
    content = (_frame_content if key in FRAME_INPUTS else
               _labels_content if key == "train_y" else _split_content)
    info["content"] = content(obj)
    return info


def check_inputs(root, artifacts, ref, errors):
    """Compare the seven prepared inputs with the reference; return per-input evidence.

    root/artifacts: the prepared root and {key: {path, sha256}} the runner verified.
    """
    evidence = {}
    contents = ref.get("input_artifacts_content") or {}
    for key in INPUTS:
        item = (artifacts or {}).get(key)
        if not item or root is None:
            errors.append(f"input {key}: no recorded artifact, content cannot be verified")
            evidence[key] = "unverified"
            continue
        path = Path(root) / item["path"]
        if not path.is_file():
            errors.append(f"input {key}: {path} not found, content cannot be verified")
            evidence[key] = "unverified"
            continue
        try:
            got = describe_input(key, path)
        except Exception as exc:  # malformed artifact: report, never pass
            errors.append(f"input {key}: unreadable ({type(exc).__name__}: {exc})")
            evidence[key] = "unverified"
            continue
        if got["sha256"] != item["sha256"]:
            errors.append(f"input {key}: file on disk is not the one the run verified")
            evidence[key] = "unverified"
            continue
        if got["sha256"] == ref["input_artifacts_sha256"][key]:
            evidence[key] = "byte-identical"
            continue
        want = contents.get(key)
        if contents.get("version") != CONTENT_VERSION or not want:
            errors.append(f"input {key}: sha256 differs and the reference has no content digest")
            evidence[key] = "unverified"
            continue
        diff = sorted(k for k in set(want["content"]) | set(got["content"])
                      if want["content"].get(k) != got["content"].get(k))
        if diff:
            errors.append(f"input {key}: content differs from the reference ({', '.join(diff)})")
            evidence[key] = "different: " + ", ".join(diff)
        elif got["sha256_crlf_to_lf"] and got["sha256_crlf_to_lf"] == want.get("sha256_crlf_to_lf"):
            evidence[key] = "identical bytes after CRLF->LF"
        else:
            evidence[key] = "identical content, different serialization"
    return evidence


def condition_inputs(prepared_root, condition_id):
    """The manifest of one prepared condition (index.json -> manifest.json)."""
    root = Path(prepared_root)
    index = json.loads((root / "index.json").read_text(encoding="utf-8"))
    entry = next((r for r in index["conditions"] if r["condition_id"] == condition_id), None)
    if entry is None or entry.get("status") != "ok":
        raise ValueError(f"condition {condition_id} missing or not ok in {root / 'index.json'}")
    return json.loads((root / entry["manifest"]).read_text(encoding="utf-8"))


def check_prepared(prepared_root, ref):
    """Inputs-only check of a prepared root (no model run): content and manifest identity."""
    errors = []
    manifest = condition_inputs(prepared_root, ref["condition_id"])
    evidence = check_inputs(prepared_root, manifest["inference_inputs"], ref, errors)
    for key, got in (("prepared_config_hash", manifest["config_hash"]),
                     ("mask_hash", manifest["missingness"]["mask_hash"]),
                     ("split_hash", manifest["split_hash"]),
                     ("source_sha256", manifest["source_sha256"]),
                     ("classes", manifest["classes"])):
        if got != ref[key]:
            errors.append(f"manifest {key} differs from the reference")
    return {"input_evidence": evidence, "errors": errors, "passed": not errors,
            "prepared_root": str(prepared_root), "reference": ref["description"]}


def check(run_dir, reference, precision, max_auc_diff=1e-3):
    """Check one smoke run against the reference; return a report with errors and warnings."""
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

    # Prepared-input integrity (content, not just bytes).
    if run["condition"]["condition_id"] != ref["condition_id"]:
        errors.append(f"condition {run['condition']['condition_id']} != {ref['condition_id']}")
    if run.get("prepared_config_hash") != ref["prepared_config_hash"]:
        errors.append("prepared config hash differs from the reference")
    evidence = check_inputs(run.get("prepared_root"), run.get("input_artifacts"), ref, errors)
    report["input_evidence"] = evidence
    same_imputed = all(evidence.get(k, "unverified").startswith(("byte-identical", "identical"))
                       for k in IMPUTED_INPUTS)
    same_preprocessing = run["preprocessing_hash"] == ref["preprocessing_hash"]
    if not same_imputed:
        warnings.append("imputed query content not verified identical; AUC not gated")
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


def _print_evidence(report):
    for key, how in report["input_evidence"].items():
        print(f"input {key:<18} {how}")


def main(argv=None):
    """Command line: check a smoke run, or only the prepared inputs of condition 004."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", nargs="?", help="run_model_condition.py output of condition 004")
    p.add_argument("--precision", choices=["fp32", "flash"], help="required with RUN_DIR")
    p.add_argument("--prepared-root", help="check only the prepared inputs of condition 004")
    p.add_argument("--describe-inputs", metavar="PREPARED_ROOT",
                   help="print raw and content digests of condition 004's inputs as JSON")
    p.add_argument("--reference", default=str(REFERENCE))
    p.add_argument("--max-auc-diff", type=float, default=1e-3)
    p.add_argument("--output", help="write the report JSON here (must not exist)")
    args = p.parse_args(argv)
    if sum(x is not None for x in (args.run_dir, args.prepared_root, args.describe_inputs)) != 1:
        p.error("give exactly one of RUN_DIR, --prepared-root, --describe-inputs")
    if args.run_dir and not args.precision:
        p.error("--precision is required with RUN_DIR")
    ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))

    if args.describe_inputs:
        manifest = condition_inputs(args.describe_inputs, ref["condition_id"])
        root = Path(args.describe_inputs)
        report = {"version": CONTENT_VERSION, **{
            k: describe_input(k, root / manifest["inference_inputs"][k]["path"]) for k in INPUTS}}
        print(json.dumps(report, indent=2))
    elif args.prepared_root:
        report = check_prepared(args.prepared_root, ref)
        _print_evidence(report)
    else:
        report = check(args.run_dir, ref, args.precision, args.max_auc_diff)
        _print_evidence(report)
        for row in report["auc_vs_windows"]:
            print(f"{row['run_label']:<22} AUC {row['roc_auc']:.4f}  Windows fp32 {row['roc_auc_windows_fp32']:.4f}"
                  f"  |d| {row['abs_diff']:.1e}")
        print(f"AUC gated: {report['auc_gated']}  environment: {report['environment']}")
        for w in report["warnings"]:
            print("WARNING:", w)
    if not args.describe_inputs:
        for e in report["errors"]:
            print("ERROR:", e)
        print("PASSED" if report["passed"] else "FAILED")
    if args.output:
        with open(args.output, "x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
    return 0 if report.get("passed", True) else 1


if __name__ == "__main__":
    sys.exit(main())
