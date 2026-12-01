# TabPFN-v2: second-model comparison

This page describes how the same alignment experiment is run with a second
frozen tabular foundation model, TabPFN-v2, and how the reported runs were
produced. It covers `src/tabdpt_ext/tabpfn_adapter.py`,
`svd_reproducibility.py`, `query_reproducibility.py`, `scripts/run_tabpfn.py`
and the `check_tabpfn_*.py` scripts.

## 1. Purpose and scope

We ask whether matching context missingness to query missingness also helps a
second model, and how it compares with repairing the query. TabPFN-v2 receives
exactly the same prepared inputs as TabDPT: the same splits, row order,
masks, incomplete queries and I1/I2 repaired queries, for all three datasets
and both the validation and test grids (18 conditions each).

| Method | Query | Training context |
| --- | --- | --- |
| M0 | reference query (natural gaps only) | original |
| M1 | incomplete query | original |
| M2 | incomplete query | random equal-budget columns set to NaN (same rule and seed as TabDPT) |
| M3 | incomplete query | the query's missing columns set to NaN |
| I1 | median/mode repaired query | original |
| I2 | kNN repaired query | original |

M4 is a TabDPT-only experiment. Each model keeps its own native preprocessing,
so this compares two complete inference pipelines, not two architectures in
isolation. Within each model, methods are compared with that model's M1 first;
only those paired changes are compared across models.

## 2. How alignment is applied

- **Context.** All training rows, in source order, form the context for every
  method. TabPFN's `fit` supplies this labeled context and fits its native
  preprocessing; no network weights are trained.
- **Categorical features (Credit-g).** The project's `TabularEncoder` (shared
  with TabDPT) learns category codes from the training split only and keeps one
  column per original feature, so M2/M3 masks map one-to-one onto columns. The
  categorical column indices are passed to TabPFN's public
  `categorical_features_indices` parameter. A category not seen in training
  becomes NaN and is counted.
- **M2/M3.** Selected context cells (after category encoding) are set to NaN.
  TabPFN then refits its preprocessing on that masked context. Queries with the
  same mask share one fit, and outputs are restored to the original query order.
- **What M3 means here.** The pinned TabPFN-v2 NaN encoder fills missing values
  with the training column mean and can keep separate missing-value
  indicators; its constant-feature filter does not treat NaN as equal to itself.
  So a fully NaN context column is not simply deleted, unlike in TabDPT. We
  report the effect of the whole input-level intervention.

## 3. Fixed settings

| Setting | Value |
| --- | --- |
| Package | `tabpfn==8.0.0`, model selected with `ModelVersion.V2` |
| Checkpoint | Hugging Face `Prior-Labs/TabPFN-v2-clf`, revision `275f19d2add9c2c0de38f9ebaded3856599fa2e7`, file `tabpfn-v2-classifier-v2_default.ckpt`, SHA256 `cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49` |
| Inference | 8 estimators, softmax temperature 0.9, `random_state=0`, float32, `fit_mode="fit_preprocessors"`, one preprocessing worker, no tuning, no external scaling |
| Hardware | NVIDIA A100 (TACC Lonestar6); CPU is allowed only for the smoke stage |

All settings are fixed in code (`SETTINGS` in `tabpfn_adapter.py`); nothing is
chosen from validation or test scores. Every run records the package versions,
the checkpoint hash, hashes of the audited upstream source files and of our own
source files, and the Git commit.

## 4. Two reproducibility corrections

Repeated runs must give the same probabilities (within 1e-4). Two numerical
problems in the pinned package's CPU preprocessing broke this, and each was
fixed with a small, process-local wrapper. Neither wrapper edits installed
package files, changes model weights or settings, or uses predictive scores.
Each checks the package version and source before patching and restores the
original function on exit, including after errors.

1. **Seeded SVD** (`svd_reproducibility.py`). TabPFN adds SVD features through
   scikit-learn's ARPACK `TruncatedSVD`. The inner SciPy `eigsh` call receives
   no random generator, so when M2/M3 masking makes the matrix rank-deficient,
   repeated fits can differ. Before the fix, two runs of the Diabetes
   validation grid gave M3 probabilities that differed by up to 0.032. The
   wrapper passes a fresh generator seeded with 0 to that call.
2. **Row-wise query preprocessing** (`query_reproducibility.py`). On Credit-g,
   M1 probabilities for a query differed by 2.2e-4 depending on whether it was
   predicted alone or in a batch. The cause was an auxiliary "fingerprint"
   feature that TabPFN computes by hashing transformed rows: a tiny upstream
   floating-point difference changed the hash. The wrapper applies the already
   fitted preprocessing to one query row at a time; the network forward pass
   stays batched. This adds some CPU time, which is included in measured
   latency.

## 5. Stages and checks

`scripts/run_tabpfn.py --stage ...` runs one stage. Each stage verifies the
hashes of the previous stage's outputs and refuses to continue if the code,
settings, inputs or training pool changed. Completed conditions are reused only
after hash verification; a partial condition blocks the run until it is moved
aside.

1. **Smoke:** 12 validation queries (MCAR 30%, seed 0), all six methods, plus
   checks on four queries: M1 and M3 agree when nothing is masked, and
   predictions do not depend on query order or batch size (tolerance 1e-4).
2. **Pilot** (Credit-g/QSAR job only): the two 30%, seed-0 validation conditions
   on all queries, as a compatibility and timing check.
3. **Validation:** all 18 validation conditions (108 method records).
4. **Validation repeat:** the same grid in reversed condition and method order,
   in a new process. `scripts/check_tabpfn_repeat.py` requires all
   probabilities to agree within 1e-4. This is a correctness check, not an
   extra seed.
5. **Input matching** (Credit-g/QSAR): `scripts/check_tabpfn_inputs.py` checks
   that TabPFN and TabDPT used identical data, masks, targets, row IDs, context
   rows and class order.
6. **Test:** all 18 test conditions, allowed only after the repeat check passed.

Each stage directory contains `run.json`, per-condition predictions,
`results.jsonl`, `metrics.csv`, `paired.csv` (method minus M1),
`paired_summary.csv` (mask-seed averages) and `COMPLETE.json`.

## 6. Setup

```bash
module load python/3.12.11            # on TACC; elsewhere use any Python 3.12
python3 -m venv "$SCRATCH/python-envs/tabpfn-v2-py312"
source "$SCRATCH/python-envs/tabpfn-v2-py312/bin/activate"
python -m pip install 'torch==2.11.0' --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-tabpfn.txt
python -m pip install --no-deps -e .
python -m unittest discover -s tests -p 'test_tabpfn*.py' -v
TABPFN_DISABLE_TELEMETRY=1 python scripts/setup_tabpfn.py --store "$WORK/tabpfn_store"
```

`setup_tabpfn.py` downloads the pinned checkpoint, checks its SHA256 and the
package versions, and writes `$WORK/tabpfn_store/setup/model.json`, which the
jobs read to find the checkpoint. Jobs run offline afterwards.

## 7. Running on TACC

Both jobs run every stage in order and stop at the first failed check. Submit
them from a clean, committed checkout; they refuse uncommitted changes. They
read prepared inputs from
`$WORK/dl-projects/tabdpt-context-alignment/results/prepared_{validation_v1,grid_v1}`
(override with `TABDPT_PREPARED_REPO`) and write under `$WORK/tabpfn_store/results/`.

```bash
mkdir -p "$WORK/tabpfn_store/results/slurm_logs"

# Diabetes -> controls_diabetes_v3/
sbatch -A <allocation> -p gpu-a100-small -t 12:00:00 -N 1 -n 1 -J tabpfn-diabetes \
    -o "$WORK/tabpfn_store/results/slurm_logs/tabpfn-diabetes-%j.out" \
    scripts/tacc/tabpfn_repro.slurm

# Credit-g and QSAR -> multidata_<dataset>_v5/ (needs the completed TabDPT
# val/test batches for the input-matching check)
export TABPFN_EXPECTED_COMMIT="$(git rev-parse HEAD)"
for dataset in credit-g qsar-biodegradation; do
    sbatch -A <allocation> -p gpu-a100-small -t 12:00:00 -N 1 -n 1 -J "tabpfn-$dataset" \
        -o "$WORK/tabpfn_store/results/slurm_logs/tabpfn-$dataset-%j.out" \
        --export="ALL,TABPFN_DATASET=$dataset,TABPFN_PHASE=all" \
        scripts/tacc/tabpfn_multidata.slurm
done
```

For `tabpfn_multidata.slurm`: `TABPFN_PHASE=pilot` stops after the pilot;
`TABPFN_PREPARED_VAL`, `TABPFN_PREPARED_TEST`, `TABDPT_RESULTS_ROOT`,
`TABPFN_OUTPUT_ROOT` and `TABPFN_VENV` override the default paths. Twelve
hours is a requested ceiling, not a measured runtime.

## 8. Runs used in the report

The code gained the two corrections while the experiments were running, so the
three datasets were run at different commits. Each run directory records its
commit in `job_*/commit.txt`.

| Dataset | Run directory | Job script | Commit | Corrections active |
| --- | --- | --- | --- | --- |
| Diabetes | `controls_diabetes_v3` | `tabpfn_repro.slurm` | `b1da4a1` | seeded SVD |
| QSAR | `multidata_qsar-biodegradation_v4` | `tabpfn_multidata.slurm` | `0554382` | seeded SVD |
| Credit-g | `multidata_credit-g_v5` | `tabpfn_multidata.slurm` | `e1e42c0` | seeded SVD, row-wise query preprocessing |

The current code applies both corrections to every dataset. Rerunning Diabetes
or QSAR with it can therefore differ slightly from the reported runs; to repeat
a reported run exactly, check out the commit in the table. Credit-g needed the
row-wise correction because its v4 smoke stage failed the batch-size check;
QSAR passed that check without it.

Two earlier Diabetes runs are superseded and not reported as final results:
v1 (five methods, without M2) and v2 (adds M2), which stopped at its
consistency check because of the SVD problem above. The report mentions the
v1 test score only for comparison. Their job scripts are in the Git history.
