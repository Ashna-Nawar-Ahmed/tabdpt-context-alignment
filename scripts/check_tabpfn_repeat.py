"""Verify that two complete validation runs agree, the second in reversed order.

This gate compares predictions (tolerance 1e-4), not whether any method
improves a score. The test stage runs only after this check passes.
"""
import argparse
import json
from pathlib import Path

from check_tabpfn_controls import DATA_KEYS, compare_predictions
from run_tabpfn import verified_completion, write_json
from tabdpt_ext.tabpfn_adapter import METHODS, file_sha256


def check(first, second):
    """Verify both runs and compare every prediction; return the report written by main."""
    first, second = Path(first).resolve(), Path(second).resolve()
    if first == second:
        raise ValueError("Need two separate validation executions")
    a = verified_completion(first / "COMPLETE.json", stage="validation")
    b = verified_completion(second / "COMPLETE.json", identity=a["identity"], stage="validation")
    if a["n_conditions"] != 18 or b["n_conditions"] != 18:
        raise ValueError("Need 18 conditions in both runs")
    if a["n_records"] != 108 or b["n_records"] != 108:
        raise ValueError("Need 108 records in both runs")
    run_a = json.loads((first / "run.json").read_text())
    run_b = json.loads((second / "run.json").read_text())
    if run_a["reverse_method_order"] is not False or run_b["reverse_method_order"] is not True:
        raise ValueError("Second run must reverse method and condition execution order")
    dirs_a = {p.parent.name: p.parent for p in first.glob("*/DONE.json")}
    dirs_b = {p.parent.name: p.parent for p in second.glob("*/DONE.json")}
    if dirs_a.keys() != dirs_b.keys() or len(dirs_a) != 18:
        raise ValueError("Condition sets differ")
    differences = {m: 0.0 for m in METHODS}
    for cid in sorted(dirs_a):
        rows = []
        for directory in (dirs_a[cid], dirs_b[cid]):
            records = [json.loads(s) for s in (directory / "results.jsonl").read_text().splitlines()]
            if len(records) != 6 or {r["method"] for r in records} != set(METHODS):
                raise ValueError("Wrong or duplicate methods")
            if any(r["status"] != "ok" for r in records):
                raise ValueError("Failed record")
            rows.append({r["method"]: r for r in records})
        for method in METHODS:
            for key in DATA_KEYS:
                if rows[0][method][key] != rows[1][method][key]:
                    raise ValueError(f"{cid}/{method}: {key} differs")
            delta = compare_predictions(
                json.loads((dirs_a[cid] / f"{method}.json").read_text()),
                json.loads((dirs_b[cid] / f"{method}.json").read_text()))
            differences[method] = max(differences[method], delta)
    return {"status": "passed", "conditions": 18, "records_per_run": 108,
            "tolerance": 1e-4, "max_probability_difference_by_method": differences,
            "identity": a["identity"],
            "first_complete_sha256": file_sha256(first / "COMPLETE.json"),
            "second_complete_sha256": file_sha256(second / "COMPLETE.json")}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", type=Path, required=True)
    p.add_argument("--second", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = check(a.first, a.second)
    write_json(a.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "identity"}, indent=2))
