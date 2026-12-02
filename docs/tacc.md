# Running the TabDPT experiments on TACC

All GPU experiments ran on TACC Lonestar6 (one NVIDIA A100 per job). This page
is the step-by-step runbook for the TabDPT jobs in `scripts/tacc/`. The
TabPFN-v2 jobs are described in [tabpfn.md](tabpfn.md#7-running-on-tacc).

The jobs run in this order:

1. one-time setup (login node);
2. **smoke test**: one known validation condition, checked against a committed reference;
3. **validation batch** for each dataset, followed by the M4 fraction choice;
4. **test batch** for each dataset, using the frozen M4 choice;
5. **E1** (paper reproduction), which is independent and can run any time after setup;
6. **context-size and retrieval ablations** (Diabetes validation, optional).

Large files stay outside Git. The model environment lives on `$SCRATCH`; the
checkpoint, OpenML cache, prepared inputs and results live under
`$WORK/tabdpt_store` (`TABDPT_STORE`).

## 1. One-time setup

From the repository root on a login node:

```bash
bash scripts/tacc/inspect_system.sh               # saves allocations, partitions and limits
cp scripts/tacc/site.env.example scripts/tacc/site.env
nano scripts/tacc/site.env                        # TACC_ACCOUNT, TACC_GPU_PARTITION, paths
bash scripts/tacc/setup_model_env.sh
```

- `site.env` is ignored by Git. Fill the allocation and GPU partition from the
  inspection report; every job needs one GPU, so `gpu-a100-small` is enough.
- `submit.sh` checks the partition and walltime against the live system at
  every submission and refuses values the system does not allow.
- `setup_model_env.sh` creates the model environment (torch from
  `TORCH_INDEX_URL`, then `tabdpt==1.1.14` with the project's pins), downloads
  `tabdpt1_1.safetensors` at the pinned Hugging Face revision, caches the three
  OpenML datasets, and verifies package versions and the checkpoint SHA256. A
  rerun verifies existing pieces instead of replacing them.
- Jobs run with `HF_HUB_OFFLINE=1` and receive the checkpoint path explicitly,
  so compute nodes never download anything.

**Prepared inputs.** Point `PREPARED_VAL`, `PREPARED_TEST` and `M4_RANKINGS`
in `site.env` at existing outputs of `prepare_grid.py` and `feature_ranking`,
or create them with:

```bash
bash scripts/tacc/submit.sh prepare
```

This writes under `$TABDPT_STORE/prepared`, keeps any existing root, and prints
the condition-004 mask hash and the Diabetes ranking hash. They must be
`3e870ecd…` and `0c15eeef…` for the inputs to match the reported runs.

## 2. Smoke test

```bash
bash scripts/tacc/submit.sh smoke --dry-run   # shows the partition limit and sbatch line
bash scripts/tacc/submit.sh smoke
```

Log: `$RESULTS_ROOT/slurm_logs/tabdpt-smoke-<jobid>.out`;
outputs: `$RESULTS_ROOT/tacc_smoke/job_<jobid>/`.

The job runs the unit tests on the GPU (including the real-checkpoint parity
test), then runs Diabetes validation condition `004_diabetes_8e48ef3914d6`
with every method and all six M4 settings, once in fp32 (`--no-flash`) and
once with flash attention. `scripts/check_smoke_run.py` then checks both runs
against `scripts/tacc/reference_condition004.json`:

- inference ran on CUDA with the pinned checkpoint and the expected attention setting;
- the prepared inputs have the reference **content** (row IDs, column order,
  values, missing positions, labels, split membership, masks). Raw file hashes
  need not match, because line endings and zip headers differ across systems;
- every method succeeded and returned valid probabilities in a consistent
  class and query order;
- M1–M4/I1/I2 share one context retrieved from the incomplete query, equal to
  the reference row IDs, and every context-mask hash matches;
- fp32 only, when the inputs are identical: each method's ROC-AUC is within
  1e-3 of the reference.

On success the job writes `SMOKE_PASSED` with the commit. Flash-versus-fp32
differences are reported but not gated. If a check fails, read
`check_fp32.txt` first; `python scripts/check_smoke_run.py --prepared-root
"$PREPARED_VAL"` repeats the input check on a CPU.

## 3. Validation batch and M4 selection

A validation batch starts only if a `SMOKE_PASSED` exists for the **same Git
commit**. Chain it to the smoke job or submit it afterwards:

```bash
bash scripts/tacc/submit.sh validation --after <smoke_jobid>                  # Diabetes
bash scripts/tacc/submit.sh validation DATASET=credit-g EXPECT=18
bash scripts/tacc/submit.sh validation DATASET=qsar-biodegradation EXPECT=18
```

Each job runs the dataset's 18 validation conditions with M0, M1, M2, M3, I1,
I2 and M4 at fractions {0.25, 0.5, 0.75} × {importance, random}, in fp32, into
`$RESULTS_ROOT/val_<dataset>_tacc_v1/`. When all conditions verify, it writes
`BATCH_COMPLETE.json` and runs `scripts/select_m4_fraction.py`, which writes
`val_<dataset>_tacc_v1_m4_selection.json`. An existing selection file is never
recomputed, so it freezes the dataset's M4 fraction. Each dataset uses its own
ranking and its own selection (the report's choices: 0.75 for Diabetes and
QSAR, 0.25 for Credit-g).

## 4. Test batch

```bash
bash scripts/tacc/submit.sh test --dry-run
bash scripts/tacc/submit.sh test                                    # Diabetes
bash scripts/tacc/submit.sh test DATASET=credit-g EXPECT=18
bash scripts/tacc/submit.sh test DATASET=qsar-biodegradation EXPECT=18
```

Each job runs the 18 test conditions with `--final-test`. M4 runs only at the
selected fraction, with its random control. Output:
`$RESULTS_ROOT/test_<dataset>_tacc_v1/`. `run_condition_batch.py` refuses the
run if the selection file is missing, the ranking differs from the selection's,
the validation batch is incomplete, or the model settings (including the
`--weights` path) differ from the validation batch. Run a dataset's test batch
from the same account that ran its validation batch. `SELECTION=`, `VAL_RUNS=`
and `TEST_RUNS=` override the default paths.

## 5. E1: paper reproduction

```bash
bash scripts/tacc/submit.sh e1                 # seeds 0-4
bash scripts/tacc/submit.sh e1 E1_SEEDS=50     # the paper's 50 seeds
```

This runs `scripts/reproduce_table2.py` with the upstream flash-attention
default. Each job writes a new `$RESULTS_ROOT/e1_table2/seeds0-N_job<jobid>/`,
marked `COMPLETE` only when `run.json` and every seed exist. The protocol and
its deviations from the paper are in [tabdpt.md](tabdpt.md#9-paper-reproduction-e1).

## 6. Context-size and retrieval ablations

Validation-only Diabetes experiments with smaller contexts. What they measure
and the batch directory of each setting are in
[tabdpt.md](tabdpt.md#10-context-size-and-retrieval-ablations). These jobs are
submitted with `sbatch` directly; they read `site.env` like the other jobs and
need the prepared validation inputs and the Diabetes M4 ranking.

```bash
source scripts/tacc/site.env
mkdir -p "$RESULTS_ROOT/slurm_logs"
# FAISS-128, M4 at all fractions -> ablation_diabetes_val_k128_m4_optionB
sbatch -A "$TACC_ACCOUNT" -p "$TACC_GPU_PARTITION" -t "$WALLTIME_VALIDATION" -N 1 -n 1 \
    -J tabdpt-m4-k128 -o "$RESULTS_ROOT/slurm_logs/%x-%j.out" scripts/tacc/run_diabetes_m4_k128.slurm
# Random-128 and random-256 (seeds 0-2) and FAISS-256: seven array tasks
sbatch -A "$TACC_ACCOUNT" -p "$TACC_GPU_PARTITION" -t "$WALLTIME_VALIDATION" -N 1 -n 1 --array=0-6 \
    -J tabdpt-size-selection -o "$RESULTS_ROOT/slurm_logs/%x-%A_%a.out" \
    scripts/tacc/run_diabetes_size_selection.slurm
```

The FAISS-128 M1/M3 batch (`ablation_diabetes_val_k128_all18`) has no separate
job script. It is the same `run_condition_batch.py` call as in
`validation_batch.slurm`, with `--methods M1,M3`, no M4 options, and
`--context-size 128` added after `--`. Like the other batches, these jobs
resume when resubmitted and refuse uncommitted code.

When every batch has `BATCH_COMPLETE.json`, compare them (CPU, seconds):

```bash
python scripts/analyze_context_size_selection.py "$RESULTS_ROOT"
```

It prints the summary tables and writes
`$RESULTS_ROOT/ablation_diabetes_context_selection_comparison.csv`.

## 7. Resuming and recovery

Batches are resumable and never overwrite or reuse partial outputs.

```bash
squeue -u $USER
tail -f $RESULTS_ROOT/slurm_logs/tabdpt-validation-<jobid>.out
ls $RESULTS_ROOT/val_diabetes_tacc_v1                 # finished conditions + BATCH_COMPLETE.json
cat $RESULTS_ROOT/val_diabetes_tacc_v1/_logs/<condition_id>.log
```

- **Resume:** resubmit the identical command. Finished conditions are
  re-verified and skipped. A batch directory is locked to its settings and
  commit; for a change, use a new `VAL_RUNS=` or `TEST_RUNS=` directory.
- **Interrupted condition:** a leftover `_inprogress/<id>` stops the next job.
  Inspect it, then resubmit with `QUARANTINE_INCOMPLETE=1`; this moves it to
  `_incomplete/<id>__<time>/` and reruns that condition. Nothing is deleted.
- **Failed condition:** the batch continues with the other conditions, exits
  nonzero and writes no `BATCH_COMPLETE.json`. Read `_logs/<id>.log` before
  resubmitting.
- **Provenance:** each job records `nvidia-smi`, loaded modules, `pip freeze`
  and the Git commit under `<runs>.jobs/job_<jobid>/`.

## 8. Output files of one condition

`scripts/run_model_condition.py` writes, per condition:

| File | Content |
| --- | --- |
| `run.json` | checkpoint, commit, settings, preprocessing and context identities, wall time |
| `contexts/` | frozen context row IDs (`primary.json`; M0 has `m0_reference.json`) |
| `predictions/<label>.json` | per-query probabilities and context-column masks |
| `results.jsonl` | one scored record per method or M4 setting, with full provenance |
| `paired.csv` | method minus M1 for every metric (only when M1 is run) |
| `summary.csv` | metrics, latency and peak GPU memory per method or M4 setting |

The report's TabDPT tables are averages of these files over the 18 conditions
of each test batch (section 6 of [methods.md](methods.md#6-metrics-and-paired-comparison)).
