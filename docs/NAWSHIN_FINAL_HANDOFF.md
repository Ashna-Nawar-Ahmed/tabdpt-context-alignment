# Nawshin's final handoff (model side)

For Ashna, to continue the experiments on TACC without Nawshin. Written
November 28, 2026, for branch `feat/nawshin-tabdpt-adapter` (PR #5, not yet merged
into `main`).

This page gives **operational status only**. It contains no scores. Results,
predictions, metrics, M4 selection files and reproduction outputs stay on TACC,
outside Git (see [What stays out of Git](#8-what-stays-out-of-git)).

Contents:

1. [Status](#1-status)
2. [What the branch contains](#2-what-the-branch-contains)
3. [Methods as implemented](#3-methods-as-implemented)
4. [Set up your own TACC workflow](#4-set-up-your-own-tacc-workflow)
5. [Credit-g and QSAR validation, then M4 selection](#5-credit-g-and-qsar-validation-then-m4-selection)
6. [Final test runs](#6-final-test-runs)
7. [Checking and recovering jobs](#7-checking-and-recovering-jobs)
8. [What stays out of Git](#8-what-stays-out-of-git)
9. [Open decisions and known limitations](#9-open-decisions-and-known-limitations)
10. [Where to read more](#10-where-to-read-more)

## 1. Status

All TACC jobs ran on Lonestar6 (NVIDIA A100-PCIE-40GB) under Nawshin's account.
They used `tabdpt==1.1.14` and checkpoint `tabdpt1_1.safetensors` (SHA256
`4ec5d9e94e2502d21bfcf68b3a9a0b73d5520181f58f57712b1f710efedb28c7`).

| Step | Status | Slurm job | Outputs (Nawshin's `$RESULTS_ROOT`, outside Git) |
| --- | --- | --- | --- |
| Model environment and checkpoint | installed and verified | — | `$TABDPT_VENV`, `$HF_HOME` |
| Validation/test inputs and M4 rankings | prepared, 54 + 54 conditions, 3 rankings | 3616601 | `$TABDPT_STORE/prepared/` |
| Smoke test (Diabetes condition 004) | **passed** | 3617253 | `tacc_smoke/job_3617253/SMOKE_PASSED` |
| Diabetes validation batch (18 conditions) | **complete**, followed by the M4 selection step | 3617349 | `val_diabetes_tacc_v1/`, `val_diabetes_tacc_v1_m4_selection.json` |
| E1, Table 2 reproduction attempt (5 seeds) | **complete** | 3617351 | `e1_table2/seeds0-4_job3617351/` |
| Credit-g validation batch | not run | — | — |
| QSAR Biodegradation validation batch | not run | — | — |
| Final held-out test runs, any dataset | **not run** | — | — |

The smoke job 3617209 before 3617253 failed only on its input check. That check
compared raw file bytes, which differ between Windows and Linux. Commit
`18e6fc3` replaced it with a content check, and job 3617253 passed it. The
failed job's outputs remain in its own job directory; jobs never overwrite each other.

What remains:

- the Credit-g and QSAR validation batches and their M4 selection;
- the final test runs for all three datasets;
- analysis, `VALIDATION.md` entries and the report. Five E1 seeds are a partial
  reproduction attempt, not the paper's 50 (see [section 9](#9-open-decisions-and-known-limitations)).

## 2. What the branch contains

Ashna's modules (`contracts.py`, `data.py`, `missingness.py`, `imputation.py`,
`evaluation.py`, `preparation.py`, `feature_ranking.py`, `fixtures.py`) and the
preparation protocol are unchanged. Nawshin added:

| Path | Purpose |
| --- | --- |
| `src/tabdpt_ext/backbone.py` | Official TabDPT v1.1 classifier with per-query fixed contexts and context-column masks in TabDPT's native value space |
| `src/tabdpt_ext/retrieval.py` | Native TabDPT retrieval from the incomplete query; context row IDs cached and frozen |
| `src/tabdpt_ext/alignment.py` | Masks for M0–M4/I1/I2 (M4 uses Ashna's `feature_ranking.select_partial_mask`) |
| `scripts/run_model_condition.py` | One prepared condition through TabDPT: verifies input hashes, predicts every method, then scores |
| `scripts/run_condition_batch.py` | Many conditions, resumable; never overwrites or reuses partial outputs |
| `scripts/select_m4_fraction.py` | M4 fraction from validation records only (refuses test records) |
| `scripts/reproduce_table2.py` | E1: the paper's Table 2 Diabetes few-shot setting, separate from the extension |
| `scripts/check_smoke_run.py`, `scripts/compare_runs.py` | Smoke-test gate against `scripts/tacc/reference_condition004.json`; run-to-run comparison |
| `scripts/tacc/` | Slurm jobs, `submit.sh`, environment setup, system inspection |
| `tests/test_backbone.py`, `test_retrieval.py`, `test_alignment.py`, `test_condition_batch.py` | Model-side and workflow tests |
| `docs/implementation_audit.md`, `docs/tacc.md` | How TabDPT handles missing values and context; the TACC runbook |

Tests: 113. In the CPU environment 87 pass and 26 model tests skip by design. In
the model environment all run, except the real-checkpoint parity test, which
needs `TABDPT_CHECKPOINT`.

## 3. Methods as implemented

Contexts are retrieved once per condition from the **incomplete** query, and
their row IDs are frozen for M1–M4, I1 and I2. With the default context size
(2048), which is larger than every training pool here, each query uses all
training rows: TabDPT's native full-context behaviour.

| Method | Query | Context columns hidden |
| --- | --- | --- |
| M0 | reference query (no synthetic gaps) | none; separate retrieval |
| M1 | incomplete query | none |
| M2 | incomplete query | random columns, as many as the query is missing (budget control) |
| M3 | incomplete query | exactly the query's missing columns (natural ∪ synthetic) |
| M4 | incomplete query | a subset of those, by feature importance at fraction f; `random` is the equal-budget control |
| I1 | median/mode-repaired query | none |
| I2 | kNN-repaired query | none |

Hidden context cells are set to the value TabDPT itself substitutes for
missing values, after its own preprocessing, so M3 acts as feature
suppression. [The implementation audit](implementation_audit.md), sections 4–6,
gives the source references. Labels are read only after all predictions exist.

All batch runs use fp32 attention (`--no-flash`). E1 uses the upstream default
(flash attention). Never pair runs with different attention settings.

## 4. Set up your own TACC workflow

Use your own allocation and storage; nothing here assumes access to Nawshin's
account.

**4.1 Check out and inspect** (login node):

```bash
cd /work/10485/ashna25/ls6/dl-projects/tabdpt-context-alignment   # your checkout
git fetch origin
git switch feat/nawshin-tabdpt-adapter      # or main, once PR #5 is merged
git pull --ff-only
git status --short                          # must be empty: jobs refuse uncommitted changes
bash scripts/tacc/inspect_system.sh         # live partitions, limits, allocation
```

**4.2 Site settings.** Copy and edit `scripts/tacc/site.env` (ignored by Git):

```bash
cp scripts/tacc/site.env.example scripts/tacc/site.env
nano scripts/tacc/site.env
```

- `TACC_ACCOUNT`: your allocation, from the inspection report.
- `TACC_GPU_PARTITION`: one GPU is enough, so `gpu-a100-small` if the report
  lists it.
- Point the prepared roots at your existing preparation outputs:
  - `PREPARED_VAL=/work/10485/ashna25/ls6/dl-projects/tabdpt-context-alignment/results/prepared_validation_v1`
  - `PREPARED_TEST=/work/10485/ashna25/ls6/dl-projects/tabdpt-context-alignment/results/prepared_grid_v1`
  - `M4_RANKINGS=/work/10485/ashna25/ls6/dl-projects/tabdpt-context-alignment/results/m4_rankings_v1`

  Alternatively, `bash scripts/tacc/submit.sh prepare` regenerates them under
  `$TABDPT_STORE/prepared` and never overwrites existing roots.
- The paths outside Git (`TABDPT_STORE`, `HF_HOME`, `RESULTS_ROOT`) can stay at
  their defaults under `$WORK/tabdpt_store`.

**4.3 Model environment and checkpoint** (once):

```bash
bash scripts/tacc/setup_model_env.sh
```

This builds the model environment on `$SCRATCH`, downloads the pinned
checkpoint, caches the OpenML datasets and verifies the checkpoint SHA256. Your
CPU environment and `pyproject.toml` are untouched. `$SCRATCH` is purged after
10 days without access; rerunning the script recreates the environment.

**4.4 Smoke test.** Every account, and every new commit, needs one:

```bash
source scripts/tacc/site.env
module load "$TACC_PYTHON_MODULE"; source "$TABDPT_VENV/bin/activate"
python scripts/check_smoke_run.py --prepared-root "$PREPARED_VAL"   # CPU, seconds; must print PASSED
deactivate
bash scripts/tacc/submit.sh smoke --dry-run
bash scripts/tacc/submit.sh smoke
```

The validation job starts only if `$RESULTS_ROOT/tacc_smoke/job_*/SMOKE_PASSED`
names the **current** commit. Nawshin's smoke pass was at `18e6fc3` and in her
storage, so it does not count for your account or for later commits.

The smoke job checks, among other things:

- **Environment:** the pinned checkpoint and inference on the GPU.
- **Inputs:** the content of your prepared condition-004 inputs matches the
  committed reference: row IDs, values, missing positions, masks and split
  membership.
- **Outputs:** valid model outputs and the frozen shared context.

If the input check fails, it names the component that differs. Do not continue
until that is explained.

## 5. Credit-g and QSAR validation, then M4 selection

Dataset names must be exactly `credit-g` and `qsar-biodegradation`. These match
`$M4_RANKINGS/credit-g.json` and `$M4_RANKINGS/qsar-biodegradation.json`. Each
dataset has 18 validation conditions: 2 mechanisms × 3 rates × 3 mask seeds.

Submit both after your smoke test. With `--after`, each starts only if the
smoke job succeeds:

```bash
bash scripts/tacc/submit.sh validation --after <smoke_jobid> DATASET=credit-g EXPECT=18
bash scripts/tacc/submit.sh validation --after <smoke_jobid> DATASET=qsar-biodegradation EXPECT=18
```

Each job:

- runs `scripts/run_condition_batch.py` into `$RESULTS_ROOT/val_<dataset>_tacc_v1/`;
- runs every method, with M4 at fractions 0.25, 0.5 and 0.75 × {importance,
  random}, in fp32;
- writes `BATCH_COMPLETE.json` after all 18 conditions verify;
- then runs the selection once:

  ```bash
  python scripts/select_m4_fraction.py --runs $RESULTS_ROOT/val_<dataset>_tacc_v1 \
      --output $RESULTS_ROOT/val_<dataset>_tacc_v1_m4_selection.json
  ```

The selection:

- pairs each M4 setting with M1 per condition;
- averages paired ΔROC-AUC over mask seeds, then over mechanism × rate cells;
- picks the importance fraction with the largest mean (ties: lower log loss);
- reports the random control, but never selects it.

It refuses any test-split record. An existing selection file is never
recomputed, so that file freezes the dataset's M4 setting. Look at
`selected_fraction` in it before submitting the test batch.

Credit-g has categorical features and QSAR has 41 features. Neither has been run
through the model on TACC yet. Check the first completed condition under
`val_<dataset>_tacc_v1/<condition_id>/` (`summary.csv`, `results.jsonl`).
The `site.env.example` walltime (4 h) is an estimate based on Diabetes. If a job
hits its walltime, resubmit the same command: completed conditions are
re-verified and skipped (see [section 7](#7-checking-and-recovering-jobs)).

## 6. Final test runs

Run these only after the dataset's selection file exists. Do not change any
method or setting after seeing test results.

```bash
bash scripts/tacc/submit.sh test --dry-run DATASET=credit-g EXPECT=18
bash scripts/tacc/submit.sh test DATASET=credit-g EXPECT=18
bash scripts/tacc/submit.sh test DATASET=qsar-biodegradation EXPECT=18
```

Each runs the dataset's 18 **test** conditions from `PREPARED_TEST` with
`--final-test`. M4 runs only at the selected fraction, as importance plus its
random control. Output goes to `$RESULTS_ROOT/test_<dataset>_tacc_v1/`.

`run_condition_batch.py` refuses the run if any of these hold:

- the selection file is missing, or `--m4-fractions` is passed;
- the ranking hash differs from the selection's;
- the validation batch lacks `BATCH_COMPLETE.json`;
- the runner settings differ from the validation batch's (methods, strategies,
  `--device cuda --no-flash --weights <path>`).

**Diabetes.** The validation batch and its selection are in Nawshin's storage.
Its recorded runner settings include Nawshin's checkpoint path, so a Diabetes
test batch must use the same `--weights` path as that validation batch. Choose
one of:

- **Nawshin submits it** from her account: `bash scripts/tacc/submit.sh test`
  (defaults are `DATASET=diabetes` and Nawshin's validation paths).
- **You rerun Diabetes validation** in your account, then test: submit
  `validation` without `DATASET`, then `test`. This is fully independent, and
  you can compare your `selected_fraction` with Nawshin's as a cross-check.

Do not copy Nawshin's validation directory and edit its `batch.json`. The test
batch would no longer be checked against the run that actually produced the
selection.

## 7. Checking and recovering jobs

```bash
squeue -u $USER
tail -f $RESULTS_ROOT/slurm_logs/tabdpt-<job>-<jobid>.out
ls $RESULTS_ROOT/val_credit-g_tacc_v1                   # finished conditions + BATCH_COMPLETE.json
ls $RESULTS_ROOT/val_credit-g_tacc_v1/_inprogress       # interrupted conditions, if any
cat $RESULTS_ROOT/val_credit-g_tacc_v1/_logs/<condition_id>.log
```

- **Resume:** resubmit the identical command. A batch directory is locked to its
  settings and code commit; a change is refused, so use a new `VAL_RUNS=` or
  `TEST_RUNS=` directory instead.
- **Interrupted condition:** a leftover `_inprogress/<id>` blocks the next job,
  because partial outputs are never reused. Inspect it, then resubmit with
  `QUARANTINE_INCOMPLETE=1`. That moves it to `_incomplete/<id>__<time>/` and
  reruns the condition. Nothing is deleted.
- **Failed condition:** the batch continues with the others, exits nonzero and
  writes no `BATCH_COMPLETE.json`. Read `_logs/<id>.log` before resubmitting;
  a deterministic error will recur.
- **Provenance:** each job records `nvidia-smi`, modules, `pip freeze` and the
  commit under `<runs>.jobs/job_<jobid>/`.

Record job IDs and completion status in `VALIDATION.md`, not the result files.

## 8. What stays out of Git

Never commit:

- predictions, `results.jsonl`, `summary.csv` or `paired.csv`;
- M4 selection JSON;
- E1 `run.json` and seed results;
- prepared inputs, the OpenML cache, the Hugging Face cache, the checkpoint;
- Slurm logs, or anything under `$TABDPT_STORE`.

`scripts/tacc/site.env` is ignored by Git. Report numbers in the paper and in
reviewed summary tables only. Exchange result files through TACC storage or an
agreed transfer, not GitHub.

## 9. Open decisions and known limitations

- **Per-dataset vs shared M4 fraction.** The scripts implement per-dataset
  selection. A test batch accepts only a selection whose ranking hash matches
  that dataset's ranking. Applying the Diabetes fraction to all datasets would
  need a code change and a team decision, made before any test results are
  seen.
- **E1** used 5 seeds, against the paper's 50. The STUNT split and shot
  sampler, and the few-shot ensemble settings, are unpublished and filled in by
  documented choices (`DEVIATIONS` in `reproduce_table2.py`, also written to
  its `run.json`). Report it as a partial reproduction attempt. A 50-seed run is
  `bash scripts/tacc/submit.sh e1 E1_SEEDS=50`.
- **Full context.** Retrieval is effectively inactive for these dataset sizes,
  so results describe full-context inference. A smaller `--context-size` would
  be a separate experimental setting.
- **Missing categorical cells** follow upstream TabDPT: mean-imputed ordinal
  codes. The adapter supports binary classification with at most 100 features.
- **Scope expansion** (additional datasets or a second model, requested by the
  instructor) is not implemented on the model side.

## 10. Where to read more

- [TACC runbook](tacc.md): every job, gate and resume rule.
- [Implementation audit](implementation_audit.md): TabDPT version, missing
  values, retrieval, method definitions and E1 protocol.
- [Interfaces](interfaces.md), [protocol](protocol.md), [M4](m4.md) and
  [validation history](../VALIDATION.md).
