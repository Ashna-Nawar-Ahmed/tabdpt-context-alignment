# TabPFN comparison across the three datasets

For the v5 numerical correction, see [query preprocessing reproducibility](tabpfn_query_reproducibility.md).
The v5 runner writes fresh output directories; original v3/v4 evidence is preserved.

## Purpose and scope

Run the six shared methods (M0, M1, M2, M3, I1, I2) on Credit-g and
QSAR-biodegradation using the existing prepared validation and test grids.
Diabetes already has the seeded-SVD comparison; preserve those results.
M4 remains a TabDPT-only partial-alignment experiment. Adding these datasets
does not make M4 a cross-model experiment.

For each dataset and split there are 18 conditions: two missingness mechanisms
(MCAR and shared-column outage), three rates (10%, 30%, 50%), and three mask
seeds (0, 1, 2). Each condition runs all six methods, producing 108 records.
The seeds vary missingness; they are not independent train/test splits.

## Categorical features

Credit-g mixes numeric and categorical columns. We reuse the project's
TabularEncoder: fit the category vocabulary using only the original training
pool, convert categories to numeric codes, and keep one column per original
feature. Pass the categorical column indices to TabPFN's public estimator
parameter. Its native preprocessing still determines how those columns are
used. We do not replace it with a new preprocessing pipeline.

This matches the external category vocabulary used by TabDPT. A category not
seen in training becomes NaN and its count is recorded. Query rows never
update the vocabulary or donate values to an imputer. The alignment mask
continues to mean original natural plus synthetic missingness; unknown-category
conversion is not added to that mask. This distinction is recorded rather
than silently redefining the treatment.

M3 hides whole original feature columns in the training context. M2 hides the
same number of randomly chosen original columns. There is no one-hot expansion
that would change this masking budget. Numeric inputs retain their values.
The raw prepared queries and repaired queries are never overwritten.

## What is held fixed

Use the existing TabPFN 8.0.0 environment and pinned **v2** checkpoint. Keep
eight estimators, temperature 0.9, float32 inference, random state 0, one
preprocessing worker, and the existing seeded-SVD correction. All training
rows in source order form the context. No settings are chosen from test scores.

The cross-model checker requires identical training/query table checksums (including
both imputed query tables) and recorded source/split/mask identities,
query targets and row IDs, context IDs and size, probability class order, and
per-query context column masks for all shared methods. It checks both validation
and test runs against existing TabDPT outputs. If the TabDPT run used a smaller
retrieved context, the check fails; do not suppress that failure.

This provides matched input interventions. The models retain their own native
preprocessing and ensemble mechanisms, so it is not an experiment isolating
architecture alone. Compare each method's change relative to M1 within each
model, alongside absolute scores. Report runtime and peak allocated GPU memory
with their saved measurement scopes.

## Automated job sequence

`scripts/tacc/tabpfn_multidata.slurm` runs one dataset per job:

1. Check the committed source, prepared grids and cached checkpoint.
2. Run the CPU unit tests, then a 12-query GPU smoke with order/batch checks.
3. Run two full-query validation pilot conditions (30%, seed 0, both mechanisms).
4. Run all 18 validation conditions and check input matching against TabDPT.
5. Repeat all validation conditions with reversed condition/method execution order.
6. Require prediction agreement within the existing absolute tolerance of 1e-4.
7. Run all 18 held-out test conditions, then check their inputs against TabDPT.

The pilot is a compatibility/timing check, not extra statistical evidence.
The repeat is a reproducibility check, not another experimental seed.
Validation scores are not used to decide which settings or methods to report.

Both dataset jobs may run in parallel. Each writes a separate directory. Do
not edit/pull/merge the submitted checkout while they are queued or running.
The job records its commit and stops between stages if the checkout changes.

## LS6 locations and submission

Submit from `$WORK/dl-projects/tabdpt-context-alignment` after committing.
The job uses `$SCRATCH/python-envs/tabpfn-v2-py312` and explicitly adds the
submitted checkout's `src` to PYTHONPATH, avoiding an older editable checkout.
No reinstall or dependency upgrade is needed.

Defaults:

- Prepared validation: `results/prepared_validation_v1` under the main checkout.
- Prepared test: `results/prepared_grid_v1` under the main checkout.
- TabDPT results: `$WORK/tabdpt_store/results/val_DATASET_tacc_v1` and
  `$WORK/tabdpt_store/results/test_DATASET_tacc_v1`.
- Cached model metadata: `$WORK/tabpfn_store/setup/model.json`.
- New results: `$WORK/tabpfn_store/results/multidata_DATASET_v5`.

Override prepared paths with TABPFN_PREPARED_VAL/TABPFN_PREPARED_TEST, or the
TabDPT result root with TABDPT_RESULTS_ROOT, only if your existing files live
elsewhere. Set TABPFN_VENV to override the environment path.

```bash
export TABPFN_EXPECTED_COMMIT="$(git rev-parse HEAD)"
mkdir -p "$WORK/tabpfn_store/results/slurm_logs"
for dataset in credit-g qsar-biodegradation; do
    sbatch -A ASC25084 -p gpu-a100-small -t 12:00:00 -N 1 -n 1 \
        -J "tabpfn-${dataset}" \
        -o "$WORK/tabpfn_store/results/slurm_logs/tabpfn-${dataset}-%j.out" \
        --export="ALL,TABPFN_DATASET=${dataset},TABPFN_PHASE=all" \
        scripts/tacc/tabpfn_multidata.slurm
done
```

Twelve hours is a requested ceiling, not a measured runtime estimate. The
pilot logs report actual full-query method times. With many distinct masks,
M2/M3 perform many separate context fits, so feature count alone cannot predict
runtime. Queue waiting is additional. For a pilot-only job use
TABPFN_PHASE=pilot; a later all-phase job with the same committed code reuses
verified completed pilot/smoke stages.

## Completion and recovery

Success requires both a Slurm COMPLETED/0:0 result and all four files below
inside each dataset's output directory:

- `validation/COMPLETE.json`
- `VALIDATION_REPEAT_PASSED.json`
- `test/COMPLETE.json`
- `TEST_INPUTS_MATCH.json`

Also retain `VALIDATION_INPUTS_MATCH.json`, the environment snapshots, logs,
per-query predictions, metrics and paired summaries. A complete test grid
has 18 conditions and 108 method records, with no failed methods.

Completed conditions are hash-verified before reuse. Partial conditions are
retained and deliberately block automatic retry. After a timeout or failure,
inspect the error first; preserve the partial directory outside that run before
resuming. Do not change tolerances, overwrite evidence, or treat an incomplete
grid as a final comparison. Code changes require a fresh output root.

Keep the existing Diabetes v3 results and provenance. The extension changes
category support and dataset selection, not its numeric model settings. For
reporting, label Diabetes by its original run identity and the new datasets by
their new run identity; do not claim all three ran under one commit.
