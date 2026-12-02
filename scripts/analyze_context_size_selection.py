#!/usr/bin/env python3
"""Controlled Diabetes context-size and selection analysis (validation only).

Separates the effect of context size (128 vs 256 rows) from how rows are chosen
(TabDPT's native FAISS nearest neighbours vs random rows), with full context
(all 460 training rows) as reference. Reads completed batches under RESULTS_ROOT:

    val_diabetes_tacc_v1                            full context (main validation batch)
    ablation_diabetes_val_k128_all18                FAISS-128, M1 and M3
    ablation_diabetes_val_k128_m4_optionB           FAISS-128, M4
    ablation_diabetes_val_faiss256_v1               FAISS-256
    ablation_diabetes_val_random{128,256}_seed{0,1,2}_v1   random rows, three seeds

Checks first, then summarises:
- every batch is complete, all methods succeeded, records are validation only,
  and all methods in a condition share one context;
- all batches use the same conditions, masks, queries, split, preprocessing and
  checkpoint;
- the random 128-row contexts are prefixes of the random 256-row contexts.

Prints mean ROC-AUC, ROC-AUC change versus M1 and accuracy per setting and
method, then size effects (256 - 128) and selection effects (FAISS - random),
and writes RESULTS_ROOT/ablation_diabetes_context_selection_comparison.csv.

Usage: python scripts/analyze_context_size_selection.py RESULTS_ROOT
"""

import csv
import json
import sys
from pathlib import Path
from statistics import mean

if len(sys.argv) != 2:
    sys.exit("Usage: python scripts/analyze_context_size_selection.py RESULTS_ROOT")

root = Path(sys.argv[1])

labels = ["M1", "M3"] + [
    f"M4_{strategy}_f{fraction}"
    for strategy in ("importance", "random")
    for fraction in ("0.25", "0.5", "0.75")
]


def load(name, required=labels):
    directory = root / name

    if not (directory / "BATCH_COMPLETE.json").is_file():
        sys.exit(f"Incomplete batch: {directory}")

    result = {}

    for file in sorted(directory.glob("*/results.jsonl")):
        cid = file.parent.name

        records = [
            json.loads(line)
            for line in file.read_text().splitlines()
            if line.strip()
        ]

        by_label = {r["run_label"]: r for r in records}

        if len(by_label) != len(records):
            sys.exit(f"Duplicate results: {cid}")

        if not set(required).issubset(by_label):
            sys.exit(f"Missing methods: {directory}/{cid}")

        selected = {k: by_label[k] for k in required}

        for r in selected.values():
            if r.get("status") != "ok":
                sys.exit(f"Failed result: {directory}/{cid}")

            if r.get("query_split") != "val":
                sys.exit(f"Not validation data: {directory}/{cid}")

        hashes = {
            r["context_ids_hash"]
            for r in selected.values()
        }

        if len(hashes) != 1:
            sys.exit(f"Different contexts within: {directory}/{cid}")

        result[cid] = selected

    if len(result) != 18:
        sys.exit(f"Expected 18 conditions: {directory}")

    return result


full = load("val_diabetes_tacc_v1")

faiss128_ref = load(
    "ablation_diabetes_val_k128_all18",
    ["M1", "M3"],
)

faiss128_m4 = load(
    "ablation_diabetes_val_k128_m4_optionB",
    labels[2:],
)

faiss128 = {}

for cid in full:
    a = faiss128_ref[cid]
    b = faiss128_m4[cid]

    if a["M1"]["context_ids_hash"] != \
       next(iter(b.values()))["context_ids_hash"]:
        sys.exit(f"FAISS-128 context mismatch: {cid}")

    faiss128[cid] = {**a, **b}

faiss256 = load("ablation_diabetes_val_faiss256_v1")

random = {}

for k in (128, 256):
    for seed in (0, 1, 2):
        name = f"ablation_diabetes_val_random{k}_seed{seed}_v1"
        random[k, seed] = load(name)

all_batches = [
    full,
    faiss128,
    faiss256,
    *random.values(),
]

# Confirm matching conditions and validation inputs.
for batch in all_batches:
    if set(batch) != set(full):
        sys.exit("Different validation condition IDs")

    for cid in full:
        reference = full[cid]["M1"]
        candidate = batch[cid]["M1"]

        for field in (
            "mask_hash",
            "query_ids_hash",
            "split_hash",
            "preprocessing_hash",
            "checkpoint",
            "n_queries",
        ):
            if reference.get(field) is None \
               or reference[field] != candidate.get(field):
                sys.exit(f"Mismatch: {cid} / {field}")

print("VERIFIED: Same validation inputs across all batches.")

# Check random-context nesting, using saved row positions.
for seed in (0, 1, 2):
    for cid in full:

        def positions(k):
            folder = root / (
                f"ablation_diabetes_val_random{k}_seed{seed}_v1"
            )
            path = folder / cid / "contexts/primary.json"
            return json.loads(path.read_text())["positions"]

        small = positions(128)
        large = positions(256)

        if len(small) != len(large):
            sys.exit(f"Query count differs: {cid}")

        if any(a != b[:128] for a, b in zip(small, large)):
            sys.exit(f"Random context nesting failed: {cid}")

print("VERIFIED: Random-128 rows are nested in random-256.")

settings = [
    ("Full460", [full]),
    ("Random128", [random[128, s] for s in (0, 1, 2)]),
    ("FAISS128", [faiss128]),
    ("Random256", [random[256, s] for s in (0, 1, 2)]),
    ("FAISS256", [faiss256]),
]

rows = []

for setting, batches in settings:
    for label in labels:
        aucs = []
        deltas = []
        accuracies = []

        for batch in batches:
            for cid, records in batch.items():
                auc = float(records[label]["roc_auc"])
                m1_auc = float(records["M1"]["roc_auc"])

                aucs.append(auc)
                deltas.append(auc - m1_auc)
                accuracies.append(
                    float(records[label]["accuracy"])
                )

        rows.append({
            "setting": setting,
            "method": label,
            "records": len(aucs),
            "mean_auc": mean(aucs),
            "delta_auc_vs_M1": mean(deltas),
            "mean_accuracy": mean(accuracies),
        })

print("\n=== RESULTS ===")
print(
    f"{'Setting':<12} {'Method':<23}"
    f"{'AUC':>10} {'dAUC':>11} {'Accuracy':>11}"
)

for r in rows:
    print(
        f"{r['setting']:<12}"
        f"{r['method']:<23}"
        f"{r['mean_auc']:>10.5f}"
        f"{r['delta_auc_vs_M1']:>+11.5f}"
        f"{r['mean_accuracy']:>11.5f}"
    )

lookup = {
    (r["setting"], r["method"]): r["mean_auc"]
    for r in rows
}

print("\n=== CONTROLLED COMPARISONS (AUC difference) ===")

print(
    f"{'Method':<23}"
    f"{'Size Random':>13}"
    f"{'Size FAISS':>13}"
    f"{'FAISS-Rand 128':>17}"
    f"{'FAISS-Rand 256':>17}"
)

for label in labels:
    v = lambda setting: lookup[setting, label]

    print(
        f"{label:<23}"
        f"{v('Random256') - v('Random128'):>+13.5f}"
        f"{v('FAISS256') - v('FAISS128'):>+13.5f}"
        f"{v('FAISS128') - v('Random128'):>+17.5f}"
        f"{v('FAISS256') - v('Random256'):>+17.5f}"
    )

output = root / "ablation_diabetes_context_selection_comparison.csv"

with output.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved: {output}")
print("Random seeds are repeats on the same validation split.")
