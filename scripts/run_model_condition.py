"""Run one prepared condition through the real TabDPT v1.1 adapter and score it.

Inputs come from scripts/prepare_grid.py output (hash-verified). Contexts are
retrieved once from the incomplete queries and reused by M1-M4/I1/I2; M0 uses a
separate retrieval from the reference queries. Labels are read only after all
predictions exist. Test-split conditions need --final-test, so that test scores
cannot be produced by accident during method/fraction selection.

Example (validation smoke test, run from the repository root):
    python scripts/run_model_condition.py \
        --prepared results/prepared_validation_v1 \
        --condition 004_diabetes_8e48ef3914d6 --methods M1,M3,I1,I2 \
        --output results/model_runs/diabetes_val_mcar30_s0_smoke --max-queries 40
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd

from tabdpt_ext.alignment import (
    ALIGNMENT_MASK_POLICY, METHODS, QUERY_INPUT, M4Settings, method_config,
    predict_with_context, verify_ranking,
)
from tabdpt_ext.backbone import CATEGORICAL_POLICY, BackboneConfig, TabDPTBackbone
from tabdpt_ext.contracts import fingerprint
from tabdpt_ext.evaluation import (
    METRICS, classification_metrics, make_result_record, paired_deltas, write_results,
)
from tabdpt_ext.preparation import load_frame
from tabdpt_ext.retrieval import retrieve_context, retrieve_random_context, save_context

FORMAT = "tabdpt-model-run-v1"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prepared", required=True, help="prepare_grid.py output root")
    p.add_argument("--condition", required=True, help="condition_id from index.json")
    p.add_argument("--methods", default="M1,M3,I1,I2", help=f"comma list from {','.join(METHODS)}")
    p.add_argument("--output", required=True, help="new or empty output directory")
    p.add_argument("--max-queries", type=int, help="score only the first N queries (smoke tests)")
    p.add_argument("--final-test", action="store_true", help="required to score a test-split condition")
    m = p.add_argument_group("model (defaults follow upstream TabDPT v1.1)")
    m.add_argument("--context-size", type=int, default=2048)
    m.add_argument("--context-selection", choices=("native", "random"), default="native",
                   help="native: TabDPT's own retrieval; random: random training rows per query "
                        "(ablation control, needs --context-size below the training pool)")
    m.add_argument("--context-seed", type=int, default=0, help="seed for --context-selection random")
    m.add_argument("--n-ensembles", type=int, default=8)
    m.add_argument("--temperature", type=float, default=0.8)
    m.add_argument("--seed", type=int, default=0, help="TabDPT inference seed")
    m.add_argument("--device", default=None, help="cuda, cpu or cuda:N (default: cuda if available)")
    m.add_argument("--no-flash", action="store_true",
                   help="fp32 attention; required on Windows (no flash kernel)")
    m.add_argument("--compile", action="store_true", help="torch.compile (needs Triton)")
    m.add_argument("--batch-size", type=int, default=64, help="queries per forward pass")
    m.add_argument("--weights", default=None, help="local tabdpt1_1.safetensors (default: HF download)")
    a = p.add_argument_group("alignment methods")
    a.add_argument("--m2-seed", type=int, default=0)
    a.add_argument("--m4-ranking", help="ranking JSON from python -m tabdpt_ext.feature_ranking")
    a.add_argument("--m4-fractions", default="0.5", help="comma list; each is a separate M4 batch")
    a.add_argument("--m4-strategies", default="importance", help="importance,random")
    a.add_argument("--m4-seed", type=int, default=0)
    return p.parse_args(argv)


def checked(root, item):
    path = root / item["path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(f"Artifact hash mismatch: {item['path']}")
    return path


def code_state():
    """Current commit and whether the checkout has uncommitted changes."""
    repo = Path(__file__).resolve().parents[1]
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                              text=True, check=True, timeout=10).stdout.strip()
        # Untracked (non-ignored) files count: an uncommitted new module must not
        # be hidden behind a clean-looking commit label.
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True,
                                    text=True, check=True, timeout=10).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None, "label": "unknown"}
    return {"commit": head, "dirty": dirty, "label": head + ("-dirty" if dirty else "")}


def load_condition(root, condition_id, max_queries):
    """Load one prepared condition after verifying every input file's hash."""
    index = json.loads((root / "index.json").read_text(encoding="utf-8"))
    entry = next((r for r in index["conditions"] if r["condition_id"] == condition_id), None)
    if entry is None:
        raise KeyError(f"Unknown condition {condition_id}")
    if entry["status"] != "ok":
        raise ValueError(f"Condition {condition_id} has status {entry['status']}")
    manifest = json.loads((root / entry["manifest"]).read_text(encoding="utf-8"))
    inputs = manifest["inference_inputs"]
    X_train = load_frame(checked(root, inputs["train_X"]))
    labels = json.loads(checked(root, inputs["train_y"]).read_text(encoding="utf-8"))
    y_train = pd.Series(labels["labels"], index=pd.Index(labels["row_ids"], name=X_train.index.name))
    split = json.loads(checked(root, inputs["split_manifest"]).read_text(encoding="utf-8"))
    queries = {k: load_frame(checked(root, inputs[k]))
               for k in ("query_masked", "query_median_mode", "query_knn")}
    with np.load(checked(root, inputs["masks"]), allow_pickle=False) as saved:
        masks = {k: saved[k].copy() for k in ("natural", "synthetic", "combined")}
        mask_meta = json.loads(saved["metadata"].item())

    X_query = queries["query_masked"]
    if X_train.index.tolist() != y_train.index.tolist():
        raise ValueError("Training features and labels are misaligned")
    if set(X_train.index) & set(X_query.index):
        raise ValueError("Query rows overlap the training pool")
    if mask_meta["row_ids"] != X_query.index.tolist() or mask_meta["columns"] != X_query.columns.tolist():
        raise ValueError("Mask rows/columns differ from the queries")
    if not np.array_equal(masks["natural"] | masks["synthetic"], masks["combined"]):
        raise ValueError("Combined mask is not natural | synthetic")
    if not np.array_equal(masks["combined"], X_query.isna().to_numpy()):
        raise ValueError("Combined mask differs from the incomplete query")
    for name in ("query_median_mode", "query_knn"):
        repaired = queries[name]
        if not (repaired.index.equals(X_query.index) and repaired.columns.equals(X_query.columns)):
            raise ValueError(f"{name} rows/columns differ")
        if repaired.isna().any().any():
            raise ValueError(f"{name} contains missing values")
        observed = ~masks["combined"]
        if not np.array_equal(repaired.to_numpy(dtype=object)[observed], X_query.to_numpy(dtype=object)[observed]):
            raise ValueError(f"{name} changed observed query values")
    if X_query.columns.tolist() != X_train.columns.tolist():
        raise ValueError("Query and training feature order differ")

    n = len(X_query) if max_queries is None else min(max_queries, len(X_query))
    queries = {k: v.iloc[:n] for k, v in queries.items()}
    masks = {k: v[:n] for k, v in masks.items()}
    feature_types = {c: split["feature_types"][c] for c in X_train.columns}
    return dict(entry=entry, manifest=manifest, split=split, X_train=X_train, y_train=y_train,
                queries=queries, masks=masks, mask_meta=mask_meta, feature_types=feature_types,
                classes=tuple(manifest["classes"]), n_queries=n, n_total=len(X_query),
                prepared_config_hash=index["config_hash"])


def load_evaluation(root, manifest, key, query_ids):
    """Evaluation-only artifacts, read after inference (labels) or for M0 only (reference)."""
    path = checked(root, manifest["evaluation_only"][key])
    if key == "query_reference_X":
        return load_frame(path).loc[list(query_ids)]
    obj = json.loads(path.read_text(encoding="utf-8"))
    y = pd.Series(obj["labels"], index=obj["row_ids"])
    return y.loc[list(query_ids)].tolist()


def run(args):
    """Fit TabDPT, retrieve contexts, predict every method, then score and write outputs."""
    root, out = Path(args.prepared), Path(args.output)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if not methods or set(methods) - set(METHODS) or len(set(methods)) != len(methods):
        raise ValueError(f"--methods must be distinct values from {METHODS}")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"Output must be a new or empty directory: {out}")

    data = load_condition(root, args.condition, args.max_queries)
    condition = data["manifest"]["condition"]
    if condition["query_split"] == "test" and not args.final_test:
        raise PermissionError("Test-split condition: pass --final-test only for frozen final evaluation")

    m4_settings = []
    if "M4" in methods:
        if not args.m4_ranking:
            raise ValueError("M4 requires --m4-ranking")
        ranking = json.loads(Path(args.m4_ranking).read_text(encoding="utf-8"))["ranking"]
        verify_ranking(ranking, data["X_train"])
        m4_settings = [M4Settings(ranking, float(f), s.strip(), args.m4_seed)
                       for s in args.m4_strategies.split(",") for f in args.m4_fractions.split(",")]

    out.mkdir(parents=True, exist_ok=True)
    config = BackboneConfig(context_size=args.context_size, n_ensembles=args.n_ensembles,
                            temperature=args.temperature, seed=args.seed, device=args.device,
                            use_flash=False if args.no_flash else None, compile=args.compile,
                            inf_batch_size=args.batch_size, model_weight_path=args.weights)
    started = time.time()
    backbone = TabDPTBackbone(config).fit(data["X_train"], data["y_train"], data["feature_types"],
                                          data["classes"])
    split = data["split"]
    preprocessing_hash = backbone.preprocessing_hash({
        "source_sha256": split["source_sha256"], "split_hash": split["split_hash"],
        "categorical_policy": CATEGORICAL_POLICY})

    X_masked = data["queries"]["query_masked"]
    # One shared context per condition, from the incomplete queries (M0 keeps native retrieval below).
    if args.context_selection == "random":
        primary = retrieve_random_context(backbone, X_masked, args.context_size,
                                          seed=args.context_seed, source="query_masked")
    else:
        primary = retrieve_context(backbone, X_masked, args.context_size, source="query_masked")
    if data["n_queries"] < data["n_total"]:
        primary.metadata["query_subset"] = f"first_{data['n_queries']}_of_{data['n_total']}"
    save_context(primary, out / "contexts" / "primary.json")
    contexts = {m: primary for m in methods if m != "M0"}
    inputs = {"query_masked": X_masked, "query_median_mode": data["queries"]["query_median_mode"],
              "query_knn": data["queries"]["query_knn"]}
    if "M0" in methods:
        reference = load_evaluation(root, data["manifest"], "query_reference_X", X_masked.index)
        if not np.array_equal(reference.isna().to_numpy(), data["masks"]["natural"]):
            raise ValueError("Reference query missingness differs from the natural mask")
        inputs["query_reference_X"] = reference
        contexts["M0"] = retrieve_context(backbone, reference, args.context_size, source="query_reference_X")
        save_context(contexts["M0"], out / "contexts" / "m0_reference.json")

    inference_identity = {**backbone.inference_identity, "retrieval_policy": primary.policy}
    base_meta = {k: split[k] for k in ("dataset", "openml_id", "openml_version", "source_sha256",
                                        "protocol", "preprocessing_policy", "split_seed", "split_hash")}
    meta_mask = data["mask_meta"]
    base_meta.update(mask_seed=meta_mask["mask_seed"], mechanism=meta_mask["mechanism"],
                     requested_rate=meta_mask["requested_rate"], mask_hash=meta_mask["mask_hash"],
                     alignment_mask_policy=ALIGNMENT_MASK_POLICY,
                     checkpoint=backbone.metadata["checkpoint"],
                     model_code_commit=backbone.metadata["model_code_commit"],
                     experiment_code_commit=code_state()["label"],
                     preprocessing_hash=preprocessing_hash,
                     inference_config_hash=fingerprint(inference_identity),
                     condition_id=args.condition, query_split=condition["query_split"],
                     query_subset=primary.metadata.get("query_subset", "all"),
                     retrieval_policy=primary.policy)

    jobs = []
    for method in methods:
        if method == "M4":
            jobs += [(method, s, f"M4_{s.strategy}_f{s.fraction:g}") for s in m4_settings]
        else:
            jobs.append((method, None, method))
    predictions = {}
    for method, m4, label in jobs:
        X = inputs[QUERY_INPUT[method]]
        alignment = data["masks"]["natural"] if method == "M0" else data["masks"]["combined"]
        try:
            predictions[label] = (method, m4, predict_with_context(
                backbone, X, contexts[method], method, alignment, m2_seed=args.m2_seed, m4=m4), None)
            print(f"{label}: predicted {len(X)} queries in "
                  f"{predictions[label][2].latency_seconds:.2f}s", flush=True)
        except Exception as exc:  # recorded, never hidden
            predictions[label] = (method, m4, None, f"{type(exc).__name__}: {exc}")
            print(f"{label}: FAILED {predictions[label][3]}\n{traceback.format_exc()}", flush=True)

    # Labels enter only now, after every prediction exists.
    y_true = load_evaluation(root, data["manifest"], "query_y", X_masked.index)
    records = []
    (out / "predictions").mkdir()
    for label, (method, m4, result, error) in predictions.items():
        extra = {**base_meta, "run_label": label, "method_config": method_config(
            method, m2_seed=args.m2_seed, m4=m4)}
        context = contexts[method]
        if result is None:
            records.append(make_result_record(extra, method=method, query_ids=X_masked.index,
                                              y_true=y_true, classes=data["classes"],
                                              context_row_ids=context.row_ids, error=error))
            continue
        metrics = classification_metrics(y_true, result.probabilities, classes=data["classes"],
                                         probability_classes=result.probability_classes)
        extra.update(context_mask_hash=fingerprint(result.context_column_mask),
                     masked_context_cells_per_query=float(result.context_column_mask.sum(1).mean()))
        records.append(make_result_record(
            extra, method=method, query_ids=result.query_ids, y_true=y_true, classes=data["classes"],
            context_row_ids=result.context_row_ids, metrics=metrics,
            latency_seconds=result.latency_seconds, peak_gpu_memory_bytes=result.peak_gpu_memory_bytes))
        (out / "predictions" / f"{label}.json").write_text(json.dumps({
            "query_ids": result.query_ids, "probability_classes": list(result.probability_classes),
            "probabilities": result.probabilities.tolist(),
            "context_column_mask": result.context_column_mask.tolist()}, allow_nan=False))
    write_results(records, out / "results.jsonl")

    paired = []
    if "M1" in methods:
        main = [r for r in records if r["method"] not in ("M0", "M4")]
        batches = [("main", main)] + [(r["run_label"], [x for x in records if x["method"] == "M1"] + [r])
                                       for r in records if r["method"] == "M4"]
        for name, batch in batches:
            if len(batch) > 1:
                frame = paired_deltas(batch)
                frame.insert(0, "batch", name)
                paired.append(frame)
    if paired:
        pd.concat(paired, ignore_index=True).to_csv(out / "paired.csv", index=False)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["run_label", "method", "status", *METRICS, "n_queries", "latency_seconds",
                  "peak_gpu_memory_bytes", "error"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    (out / "run.json").write_text(json.dumps({
        "format": FORMAT, "argv": sys.argv, "args": vars(args), "prepared_root": str(root),
        "prepared_config_hash": data["prepared_config_hash"], "condition": condition,
        "input_artifacts": data["manifest"]["inference_inputs"],
        "n_queries": data["n_queries"], "n_queries_total": data["n_total"],
        "classes": list(data["classes"]), "positive_class": data["classes"][1],
        "model": backbone.metadata, "inference_identity": inference_identity,
        "preprocessing": backbone.preprocessing, "preprocessing_hash": preprocessing_hash,
        "contexts": {m: {"policy": c.policy, "context_size": c.context_size,
                         "context_ids_hash": c.ids_hash, "source": c.metadata["source"]}
                     for m, c in contexts.items()},
        "m4_ranking": None if not m4_settings else {"path": args.m4_ranking,
                                                    "ranking_hash": m4_settings[0].ranking["ranking_hash"]},
        "code": code_state(), "wall_seconds": time.time() - started,
    }, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    failed = [r["run_label"] for r in records if r["status"] != "ok"]
    print(json.dumps({"output": str(out), "records": len(records), "failed": failed,
                      "summary": [{k: r[k] for k in ("run_label", "roc_auc", "accuracy", "log_loss")}
                                  for r in records]}, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(run(parse_args()))
