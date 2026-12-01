"""Prediction-comparison helpers shared by the TabPFN checks.

`DATA_KEYS` and `compare_predictions` are used by check_tabpfn_repeat.py and
check_tabpfn_inputs.py. The command-line entry point compares an earlier run
with a later run that adds methods: shared methods must keep identical inputs
and predictions (within 1e-4). It checks numerical reproducibility, not whether
any method improves accuracy.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from run_tabpfn import verified_completion, write_json


DATA_KEYS = ("dataset", "source_sha256", "preprocessing_policy", "split_seed",
             "split_hash", "mask_seed", "mechanism", "requested_rate", "mask_hash",
             "query_ids_hash", "target_hash", "classes_hash", "context_ids_hash",
             "context_size", "alignment_mask_policy", "query_split", "n_queries")


def compare_predictions(old, new, tolerance=1e-4):
    """Return the largest probability difference; raise if identities differ or it exceeds tolerance."""
    for key in ("query_ids", "probability_classes", "context_column_mask"):
        if old[key] != new[key]:
            raise ValueError(f"Changed prediction identity: {key}")
    a, b = np.asarray(old["probabilities"]), np.asarray(new["probabilities"])
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid prediction shape or values")
    difference = float(np.max(np.abs(a - b)))
    if difference > tolerance:
        raise ValueError(f"Original-method probability difference {difference} > {tolerance}")
    return difference


def check(old_root, new_root):
    """Compare shared methods of two completed 18-condition runs of the same stage."""
    old_root, new_root = Path(old_root), Path(new_root)
    old_done = verified_completion(old_root / "COMPLETE.json")
    new_done = verified_completion(new_root / "COMPLETE.json")
    if old_done["stage"] != new_done["stage"]:
        raise ValueError("Different stages")
    for key in ("training", "runtime"):
        if old_done["identity"][key] != new_done["identity"][key]:
            raise ValueError(f"Changed original identity: {key}")
    old_dirs = {p.parent.name: p.parent for p in old_root.glob("*/DONE.json")}
    new_dirs = {p.parent.name: p.parent for p in new_root.glob("*/DONE.json")}
    if old_dirs.keys() != new_dirs.keys() or len(old_dirs) != 18:
        raise ValueError("Require the same 18 completed conditions")
    largest = 0.0
    for cid in sorted(old_dirs):
        old_rows = [json.loads(s) for s in (old_dirs[cid] / "results.jsonl").read_text().splitlines()]
        new_rows = [json.loads(s) for s in (new_dirs[cid] / "results.jsonl").read_text().splitlines()]
        old = {r["method"]: r for r in old_rows}
        new = {r["method"]: r for r in new_rows}
        if len(old) != 5 or len(new) != 6 or len(old_rows) != 5 or len(new_rows) != 6:
            raise ValueError("Wrong method count or duplicates")
        if set(old) != {"M0", "M1", "M3", "I1", "I2"} or set(new) != set(old) | {"M2"}:
            raise ValueError("Wrong methods")
        if any(r["status"] != "ok" for r in old_rows + new_rows):
            raise ValueError("Failed method record")
        for method in old:
            for key in DATA_KEYS:
                if old[method][key] != new[method][key]:
                    raise ValueError(f"{cid}/{method}: changed {key}")
            largest = max(largest, compare_predictions(
                json.loads((old_dirs[cid] / f"{method}.json").read_text()),
                json.loads((new_dirs[cid] / f"{method}.json").read_text())))
        for key in DATA_KEYS:
            if new["M1"][key] != new["M2"][key]:
                raise ValueError(f"M2 pairing differs: {key}")
        m2 = np.asarray(json.loads((new_dirs[cid] / "M2.json").read_text())["context_column_mask"])
        m3 = np.asarray(json.loads((new_dirs[cid] / "M3.json").read_text())["context_column_mask"])
        if not np.array_equal(m2.sum(1), m3.sum(1)):
            raise ValueError("Unequal M2/M3 context masking budgets")
        if any(r["peak_gpu_memory_bytes"] is None or r["peak_gpu_memory_bytes"] <= 0 for r in new_rows):
            raise ValueError("GPU memory measurements missing")
    return {"status": "passed", "stage": new_done["stage"], "conditions": 18,
            "original_method_probability_max_difference": largest, "tolerance": 1e-4,
            "m2_equal_budget_verified": True, "gpu_memory_recorded": True}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--supplement", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = check(a.original, a.supplement)
    write_json(a.output, result)
    print(json.dumps(result, indent=2))
