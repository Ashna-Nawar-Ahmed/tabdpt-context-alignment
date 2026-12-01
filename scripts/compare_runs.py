"""Compare two run_model_condition.py outputs of the same condition (e.g. TACC vs Windows).

Gate (exit 1 on failure):
- identical inputs: every input artifact SHA256, query IDs, classes. With
  --content-reference REF (the smoke-test reference JSON), a raw SHA256 difference
  is accepted only if RUN_B's inputs are exactly the reference's bytes and RUN_A's
  inputs (read from its prepared root) have the reference's content digests
  (scripts/check_smoke_run.py); this covers Windows (CRLF) vs Linux (LF) files;
- identical retrieved contexts (context_ids_hash per method) and context masks;
- per shared run label: max |p_a - p_b| <= --max-abs-prob, and the predicted class
  agrees except where a probability lies within --max-abs-prob of 0.5 (a tie);
- |ROC-AUC_a - ROC-AUC_b| <= --max-auc-diff.

Defaults (1e-4 / 1e-3) are for two fp32 runs (--no-flash) on different GPUs and
CUDA/PyTorch builds: the Windows-vs-upstream parity was ~1e-6, so 1e-4 leaves room
for different kernels while catching any change of inputs, contexts or masking.
Flash attention (bf16/fp16 autocast) is a different numerical setting; compare it
with --report-only, which prints the same table without gating.

    python scripts/compare_runs.py RUN_A RUN_B --output comparison.json
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def load(run_dir):
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    records = {}
    for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            records[r["run_label"]] = r
    preds = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (run_dir / "predictions").glob("*.json")}
    return run, records, preds


def content_equivalent(run_a, run_b, reference):
    """Problems preventing raw-hash-different inputs from counting as identical."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from check_smoke_run import check_inputs

    problems = []
    raw_b = {k: v["sha256"] for k, v in run_b["input_artifacts"].items()}
    if any(raw_b.get(k) != v for k, v in reference["input_artifacts_sha256"].items()):
        problems.append("run B inputs are not the reference files")
    check_inputs(run_a.get("prepared_root"), run_a.get("input_artifacts"), reference, problems)
    return problems


def compare(dir_a, dir_b, max_abs_prob=1e-4, max_auc_diff=1e-3, content_reference=None):
    """Compare inputs, contexts, masks and per-query probabilities of two runs of one condition."""
    run_a, rec_a, pred_a = load(dir_a)
    run_b, rec_b, pred_b = load(dir_b)
    problems = []
    if run_a["condition"]["condition_id"] != run_b["condition"]["condition_id"]:
        problems.append("different conditions")
    hashes = lambda run: {k: v["sha256"] for k, v in run["input_artifacts"].items()}
    if hashes(run_a) != hashes(run_b):
        diff = sorted(k for k in set(hashes(run_a)) | set(hashes(run_b))
                      if hashes(run_a).get(k) != hashes(run_b).get(k))
        if content_reference is None:
            problems.append(f"input artifacts differ: {diff}")
        else:
            problems += [f"input artifacts differ: {diff}: {e}"
                         for e in content_equivalent(run_a, run_b, content_reference)]
    if run_a["preprocessing_hash"] != run_b["preprocessing_hash"]:
        problems.append("preprocessing hash differs")
    if run_a["model"]["checkpoint"] != run_b["model"]["checkpoint"]:
        problems.append("checkpoint differs")
    shared = sorted(set(pred_a) & set(pred_b))
    if not shared:
        problems.append("no shared run labels")
    rows = []
    for label in shared:
        pa, pb = pred_a[label], pred_b[label]
        ra, rb = rec_a[label], rec_b[label]
        row = {"run_label": label}
        if pa["query_ids"] != pb["query_ids"] or pa["probability_classes"] != pb["probability_classes"]:
            problems.append(f"{label}: query IDs or class order differ")
            rows.append(row)
            continue
        for key in ("context_ids_hash", "context_mask_hash", "query_ids_hash", "target_hash"):
            if ra.get(key) != rb.get(key):
                problems.append(f"{label}: {key} differs")
        a, b = np.asarray(pa["probabilities"], float), np.asarray(pb["probabilities"], float)
        delta = np.abs(a - b)
        tie = (np.abs(a[:, 1] - 0.5) <= max_abs_prob) | (np.abs(b[:, 1] - 0.5) <= max_abs_prob)
        disagree = (a.argmax(1) != b.argmax(1)) & ~tie
        auc_a, auc_b = ra.get("roc_auc"), rb.get("roc_auc")
        auc_diff = None if auc_a is None or auc_b is None else abs(auc_a - auc_b)
        row.update(n_queries=len(a), max_abs_prob_diff=float(delta.max()),
                   mean_abs_prob_diff=float(delta.mean()),
                   argmax_agreement=float((a.argmax(1) == b.argmax(1)).mean()),
                   argmax_disagreements_excluding_ties=int(disagree.sum()),
                   roc_auc_a=auc_a, roc_auc_b=auc_b, roc_auc_abs_diff=auc_diff)
        rows.append(row)
        if delta.max() > max_abs_prob:
            problems.append(f"{label}: max |dp| {delta.max():.2e} > {max_abs_prob:g}")
        if disagree.any():
            problems.append(f"{label}: {int(disagree.sum())} predicted-class disagreements")
        if auc_diff is not None and auc_diff > max_auc_diff:
            problems.append(f"{label}: |dAUC| {auc_diff:.2e} > {max_auc_diff:g}")
    settings = lambda run: {k: run["inference_identity"].get(k) for k in ("device_type", "use_flash", "precision")}
    return {"run_a": str(dir_a), "run_b": str(dir_b), "settings_a": settings(run_a),
            "settings_b": settings(run_b), "environment_a": {k: run_a["model"].get(k) for k in ("torch", "cuda", "gpu")},
            "environment_b": {k: run_b["model"].get(k) for k in ("torch", "cuda", "gpu")},
            "tolerances": {"max_abs_prob": max_abs_prob, "max_auc_diff": max_auc_diff},
            "only_in_a": sorted(set(pred_a) - set(pred_b)), "only_in_b": sorted(set(pred_b) - set(pred_a)),
            "labels": rows, "problems": problems, "passed": not problems}


def main(argv=None):
    """Command line: print the comparison; exit code 1 on a failed check unless --report-only."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("--max-abs-prob", type=float, default=1e-4)
    p.add_argument("--max-auc-diff", type=float, default=1e-3)
    p.add_argument("--report-only", action="store_true", help="print differences; never fail")
    p.add_argument("--content-reference", help="reference JSON allowing serialization-only input differences")
    p.add_argument("--output", help="write the comparison JSON here (must not exist)")
    args = p.parse_args(argv)
    reference = (json.loads(Path(args.content_reference).read_text(encoding="utf-8"))
                 if args.content_reference else None)
    result = compare(args.run_a, args.run_b, args.max_abs_prob, args.max_auc_diff, reference)
    result["report_only"] = args.report_only
    for row in result["labels"]:
        if "max_abs_prob_diff" in row:
            print(f"{row['run_label']:<22} max|dp| {row['max_abs_prob_diff']:.2e}  "
                  f"argmax agree {row['argmax_agreement']:.4f}  AUC {row['roc_auc_a']:.4f} vs {row['roc_auc_b']:.4f}")
    print(f"settings A {result['settings_a']}  B {result['settings_b']}")
    for line in result["problems"]:
        print("PROBLEM:", line)
    print("PASSED" if result["passed"] else ("DIFFERENCES (report only)" if args.report_only else "FAILED"))
    if args.output:
        with open(args.output, "x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
    return 0 if result["passed"] or args.report_only else 1


if __name__ == "__main__":
    sys.exit(main())
