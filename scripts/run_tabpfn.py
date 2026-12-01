"""Run the fixed dataset comparison: smoke -> validation -> held-out test.

Reuses the TabDPT runner's hash-checked input loader, but never constructs a
TabDPT model. Finished conditions can be resumed; partial conditions are kept
for diagnosis and never silently overwritten. All settings are fixed in code.
"""
import argparse
import fcntl
import itertools
import json
from pathlib import Path
import traceback

import numpy as np
import pandas as pd

from run_model_condition import load_condition, load_evaluation, code_state
from tabdpt_ext.contracts import fingerprint
from tabdpt_ext.evaluation import (classification_metrics, make_result_record,
                                   paired_deltas, aggregate_seeds, write_results)
from tabdpt_ext.tabpfn_adapter import (METHODS, SETTINGS, CHECKPOINT_SHA256,
    PACKAGE_VERSION, TabPFNComparison, model_factory, verify_runtime,
    file_sha256, smoke_parity)


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def source_hashes():
    """SHA256 of this runner and every project source file, recorded in each run."""
    root = Path(__file__).resolve().parents[1]
    # Include the reused loader and every local source module, not just the wrapper.
    paths = [Path(__file__), root / "scripts/run_model_condition.py",
             *sorted((root / "src/tabdpt_ext").glob("*.py"))]
    return {p.relative_to(root).as_posix(): file_sha256(p) for p in paths}


DATASETS = ("diabetes", "credit-g", "qsar-biodegradation")


def plan(root, stage, dataset="diabetes"):
    """Require the agreed complete 2 mechanisms x 3 rates x 3 seeds grid."""
    if dataset not in DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    index = json.loads((Path(root) / "index.json").read_text())
    rows = [r for r in index["conditions"] if r["dataset"] == dataset]
    split = "test" if stage == "test" else "val"
    expected = set(itertools.product(("mcar", "shared_columns"), (.1, .3, .5), (0, 1, 2)))
    keys = [(r["mechanism"], r["requested_rate"], r["mask_seed"]) for r in rows]
    if len(rows) != 18 or set(keys) != expected or any(
            r["query_split"] != split or r["status"] != "ok" for r in rows):
        raise ValueError(f"Require 18 successful {dataset} {split} conditions with the fixed grid")
    if stage == "smoke":
        rows = [r for r in rows if (r["mechanism"], r["requested_rate"], r["mask_seed"])
                == ("mcar", .3, 0)]
    if stage == "pilot":
        rows = [r for r in rows if r["requested_rate"] == .3 and r["mask_seed"] == 0]
    return rows


def training_identity(data):
    """Hashes that identify the training pool, split and schema of a condition."""
    inputs = data["manifest"]["inference_inputs"]
    return {"dataset": data["entry"]["dataset"], "feature_types": data["feature_types"],
            "source_sha256": data["manifest"]["source_sha256"],
            "split_hash": data["manifest"]["split_hash"],
            "train_X": inputs["train_X"]["sha256"],
            "train_y": inputs["train_y"]["sha256"], "classes": list(data["classes"])}


def verified_completion(path, *, identity=None, stage=None):
    """Load a COMPLETE/DONE file after checking its identity, stage and artifact hashes."""
    path = Path(path)
    completed = json.loads(path.read_text())
    if identity is not None and completed["identity"] != identity:
        raise ValueError(f"Code/model/training configuration differs from {path}")
    if stage is not None and completed["stage"] != stage:
        raise ValueError(f"Expected {stage} completion, got {completed['stage']}")
    for name, sha in completed["artifacts"].items():
        if file_sha256(path.parent / name) != sha:
            raise ValueError(f"Completed artifact changed: {path.parent / name}")
    return completed


def run_condition(data, root, out, factory, identity, stage, reverse_method_order=False):
    """Predict all six methods for one condition, then score them and write the outputs."""
    query = data["queries"]["query_masked"]
    comparison = TabPFNComparison(factory, data["X_train"], data["y_train"], data["classes"],
                                  feature_types=data["feature_types"])
    encoding = comparison.encoding_identity()
    write_json(out / "input_artifacts.json", data["manifest"]["inference_inputs"])
    inputs = {"M1": query, "M2": query, "M3": query,
              "I1": data["queries"]["query_median_mode"],
              "I2": data["queries"]["query_knn"]}
    inputs["M0"] = load_evaluation(root, data["manifest"], "query_reference_X", query.index)
    if not np.array_equal(inputs["M0"].isna(), data["masks"]["natural"]):
        raise ValueError("M0 natural missingness differs from prepared masks")
    observed = ~data["masks"]["combined"]
    if not np.array_equal(inputs["M0"].to_numpy()[observed], query.to_numpy()[observed]):
        raise ValueError("M0 reference differs on observed values")
    predictions, errors = {}, {}
    for method in (tuple(reversed(METHODS)) if reverse_method_order else METHODS):
        try:
            predictions[method] = comparison.predict(inputs[method], data["masks"]["combined"], method)
            p = predictions[method]
            write_json(out / f"{method}.json", {"query_ids": query.index.tolist(),
                "probability_classes": list(data["classes"]), "probabilities": p.probabilities.tolist(),
                "context_column_mask": p.context_column_mask.tolist(),
                "n_context_fits": p.n_context_fits, "latency_seconds": p.latency_seconds,
                "peak_gpu_memory_bytes": p.peak_gpu_memory_bytes,
                "unknown_category_counts": p.unknown_category_counts})
            print(f"{method}: {len(query)} queries; {p.n_context_fits} context fits; "
                  f"{p.latency_seconds:.1f}s", flush=True)
        except Exception as exc:
            errors[method] = f"{type(exc).__name__}: {exc}"
            print(traceback.format_exc(), flush=True)
    # The only access to query targets occurs after all methods have attempted prediction.
    targets = load_evaluation(root, data["manifest"], "query_y", query.index)
    split = data["split"]
    meta = {k: split[k] for k in ("dataset", "openml_id", "openml_version", "source_sha256",
            "protocol", "preprocessing_policy", "split_seed", "split_hash")}
    meta.update({k: data["mask_meta"][k] for k in ("mask_seed", "mechanism", "requested_rate", "mask_hash")})
    meta.update(model_family="TabPFN-v2", alignment_mask_policy="combined",
        checkpoint=CHECKPOINT_SHA256,
        # The shared schema uses this name; its value is explicitly a release ID,
        # not an invented Git commit. Audited upstream source hashes are in run.json.
        model_code_commit=f"pypi:tabpfn=={PACKAGE_VERSION}",
        experiment_code_commit=identity["code_commit"],
        preprocessing_hash=fingerprint({"policy": SETTINGS, "train": identity["training"],
                                      "encoding": encoding}),
        inference_config_hash=fingerprint(identity), query_split=data["entry"]["query_split"],
        query_subset="first_12_smoke" if stage == "smoke" else "all",
        condition_id=data["entry"]["condition_id"], run_stage=stage,
        retrieval_policy=SETTINGS["context_policy"],
        experiment_scope=identity.get("experiment_scope", SETTINGS["experiment"]),
        feature_encoding=encoding,
        timing_scope="synchronized_context_fit_and_predict",
        memory_scope="peak_pytorch_allocated_per_method_including_resident_models")
    contexts = np.tile(data["X_train"].index.to_numpy(), (len(query), 1))
    records = []
    for method in METHODS:
        if method in errors:
            records.append(make_result_record(meta, method=method, query_ids=query.index,
                y_true=targets, classes=data["classes"], context_row_ids=contexts, error=errors[method]))
        else:
            p = predictions[method]
            metrics = classification_metrics(targets, p.probabilities, classes=data["classes"],
                                             probability_classes=data["classes"])
            method_meta = {"m2_seed": SETTINGS["m2_seed"], "m2_candidates": "all_features"} if method == "M2" else {}
            records.append(make_result_record({**meta, **method_meta, "n_context_fits": p.n_context_fits,
                "context_mask_hash": fingerprint(p.context_column_mask),
                "unknown_category_counts": p.unknown_category_counts}, method=method,
                query_ids=query.index, y_true=targets, classes=data["classes"],
                context_row_ids=contexts, metrics=metrics, latency_seconds=p.latency_seconds,
                peak_gpu_memory_bytes=p.peak_gpu_memory_bytes))
    write_results(records, out / "results.jsonl")
    paired_deltas(records).to_csv(out / "paired.csv", index=False)
    if errors:
        raise RuntimeError(f"Failed methods recorded in {out}: {errors}")
    if stage == "smoke":
        audit = smoke_parity(comparison, query, inputs["I1"], data["masks"]["combined"])
        write_json(out / "parity.json", audit)
        print("SMOKE PARITY PASSED", audit, flush=True)
    return records



def verify_repeat_gate(report_path, prerequisite, identity):
    """Do not score a new dataset's test grid until independent validation agrees."""
    if report_path is None:
        raise ValueError("Provide --repeat-check for the new dataset test gate")
    from check_tabpfn_repeat import check
    report_path = Path(report_path)
    first, second = report_path.parent / "validation", report_path.parent / "validation_repeat"
    if Path(prerequisite).resolve() != (second / "COMPLETE.json").resolve():
        raise ValueError("Test prerequisite must be validation_repeat/COMPLETE.json")
    report = json.loads(report_path.read_text())
    verified = check(first, second)
    if report != verified or report["identity"] != identity:
        raise ValueError("Repeat-check report is stale or belongs to different inputs/settings")


def main(argv=None):
    """Run one stage for one dataset, resuming verified conditions and refusing changed inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "pilot", "validation", "test"), required=True)
    parser.add_argument("--dataset", choices=DATASETS, default="diabetes")
    parser.add_argument("--repeat-check", type=Path, help="Verified reversed-order validation report; required for new dataset tests")
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prerequisite", type=Path, help="previous stage's COMPLETE.json")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reverse-method-order", action="store_true",
                        help="validation repeat only: reverse condition and method execution order")
    args = parser.parse_args(argv)
    rows = plan(args.prepared, args.stage, args.dataset)
    if args.reverse_method_order:
        if args.stage != "validation":
            raise ValueError("Reverse-order repeat is validation only")
        rows = list(reversed(rows))
    print(f"Planned {len(rows)} {args.dataset} conditions; stage={args.stage}; methods={METHODS}", flush=True)
    if args.dry_run:
        return 0
    if args.device == "cpu" and args.stage != "smoke":
        raise ValueError("Full comparisons must use CUDA; CPU is for development smoke only")
    code = code_state()
    if code["dirty"] is not False or not code["commit"]:
        raise ValueError("Commit the code and keep this checkout clean before model runs")
    runtime = verify_runtime(args.checkpoint, args.device)
    factory = model_factory(args.checkpoint, args.device)
    first = load_condition(args.prepared, rows[0]["condition_id"], 12 if args.stage == "smoke" else None)
    identity = {"experiment_scope": "multidata_v5_rowwise_query", "settings": SETTINGS, "methods": list(METHODS), "runtime": runtime,
                "code_commit": code["commit"], "source_hashes": source_hashes(),
                "training": training_identity(first)}
    if args.stage != "smoke":
        if args.prerequisite is None:
            raise ValueError("Provide the previous stage's COMPLETE.json")
        verified_completion(args.prerequisite, identity=identity,
                            stage="validation" if args.stage == "test" else "smoke")
    if args.stage == "test" and (args.dataset != "diabetes" or args.repeat_check):
        verify_repeat_gate(args.repeat_check, args.prerequisite, identity)
    expected = {"stage": args.stage, "identity": identity,
                "reverse_method_order": args.reverse_method_order,
                "condition_ids": [r["condition_id"] for r in rows],
                "prepared_index_sha256": file_sha256(args.prepared / "index.json"),
                "manifest_sha256": {r["condition_id"]: file_sha256(args.prepared / r["manifest"])
                                    for r in rows}}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    # OS lock is released even if a job is killed. No two jobs write one run.
    with (out / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "run.json").exists():
            if json.loads((out / "run.json").read_text()) != expected:
                raise ValueError("Existing output belongs to different inputs/code/settings")
        else:
            if any(p.name != ".run.lock" for p in out.iterdir()):
                raise ValueError("Output is nonempty and has no recognized run.json")
            write_json(out / "run.json", expected)
        records = []
        condition_completions = []
        for row in rows:
            cid = row["condition_id"]
            directory = out / cid
            if (directory / "DONE.json").exists():
                verified_completion(directory / "DONE.json", identity=identity, stage=args.stage)
                print(f"{cid}: verified completed condition; skipping", flush=True)
            else:
                if directory.exists():
                    raise FileExistsError(f"Partial condition retained at {directory}; move it outside the run before retry")
                directory.mkdir()
                data = load_condition(args.prepared, cid, 12 if args.stage == "smoke" else None)
                if training_identity(data) != identity["training"]:
                    raise ValueError("Training pool or split differs across conditions")
                print(f"{cid}: starting", flush=True)
                run_condition(data, args.prepared, directory, factory, identity, args.stage,
                              reverse_method_order=args.reverse_method_order)
                write_json(directory / "DONE.json", {"stage": args.stage, "identity": identity,
                    "artifacts": {p.name: file_sha256(p) for p in sorted(directory.iterdir()) if p.is_file()}})
            records.extend(json.loads(line) for line in (directory / "results.jsonl").read_text().splitlines())
            condition_completions.append(directory / "DONE.json")
        write_results(records, out / "results.jsonl")
        pd.DataFrame(records).to_csv(out / "metrics.csv", index=False)
        pairs = paired_deltas(records)
        pairs.to_csv(out / "paired.csv", index=False)
        aggregate_seeds(pairs).to_csv(out / "paired_summary.csv", index=False)
        # Include all prediction/score files in the completion integrity check.
        artifacts = [out / n for n in ("run.json", "results.jsonl", "metrics.csv", "paired.csv", "paired_summary.csv")]
        for done in condition_completions:
            artifacts.append(done)
            artifacts.extend(done.parent / n for n in json.loads(done.read_text())["artifacts"])
        write_json(out / "COMPLETE.json", {"stage": args.stage, "identity": identity,
            "n_conditions": len(rows), "n_records": len(records),
            "artifacts": {p.relative_to(out).as_posix(): file_sha256(p) for p in artifacts}})
    print(f"TABPFN {args.stage.upper()} PASSED: {out / 'COMPLETE.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
