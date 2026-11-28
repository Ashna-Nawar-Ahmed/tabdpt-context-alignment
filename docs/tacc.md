# Running the model experiments on TACC

The GPU work runs on TACC (Lonestar6), not on a laptop. Jobs run in this order:

1. one-time setup (login node);
2. **smoke test**: one known validation condition, checked against the committed reference;
3. **validation batch**: the 18 validation conditions of one dataset, then the M4 choice;
4. **E1**: the paper's Table 2 reproduction (independent; can run any time after setup);
5. **test batch**: only after the dataset's M4 choice is frozen.

**Completed so far** (Nawshin's account, A100): smoke test 3617253, Diabetes
validation 3617349 and E1 with 5 seeds 3617351. Credit-g/QSAR validation and all
test batches are still to run. See the
[final handoff](NAWSHIN_FINAL_HANDOFF.md) for the continuation plan.

Two rules matter when another person, or a new commit, continues:

- **Smoke test per account and commit.** The validation job needs a
  `SMOKE_PASSED` for the current commit under your own `$RESULTS_ROOT`.
- **Same runner settings for test and validation.** A test batch must use the
  runner arguments of its validation batch, including the `--weights` path.
  So run a dataset's test in the account that ran its validation.

Everything lives in `scripts/tacc/`. Large files stay outside Git: the
environment goes on `$SCRATCH`; the checkpoint, OpenML cache, prepared inputs and
results go under `$WORK/tabdpt_store` (`TABDPT_STORE`).

## What is not hard-coded

Queue names, walltime limits, GPU type and the allocation were **not** read from
the live system when these scripts were written: logging in to LS6 needs a
password plus a TACC token. So:

- `scripts/tacc/inspect_system.sh` records them from the live system (`sinfo`,
  `scontrol show partition`, `qlimits`, `taccinfo`, `module spider`);
- you copy the values into `scripts/tacc/site.env`, which Git ignores;
- `submit.sh` checks again at every submission. It refuses a partition that
  `sinfo` does not list, and a walltime above that partition's `MaxTime`.

The LS6 user guide lists GPU queues `gpu-a100`, `gpu-a100-dev`,
`gpu-a100-small` and `gpu-h100`. Every job here needs one GPU, so
`gpu-a100-small` is the likely choice. Confirm it in the inspection report.

The walltimes in `site.env.example` are estimates from the laptop: about 25 s
per method per Diabetes condition on an RTX 4050, about 5.5 min per condition
with all methods. They are not TACC limits.

## 1. One-time setup (login node)

```bash
cd $WORK/<your-checkout>/tabdpt-context-alignment
git fetch origin && git checkout feat/nawshin-tabdpt-adapter   # until PR #5 is merged
bash scripts/tacc/inspect_system.sh                # saves $WORK/tabdpt_store/system/inspect_*.txt
cp scripts/tacc/site.env.example scripts/tacc/site.env
nano scripts/tacc/site.env                         # TACC_ACCOUNT, TACC_GPU_PARTITION, paths
bash scripts/tacc/setup_model_env.sh
```

`setup_model_env.sh` does three things:

- creates the model environment: torch from `TORCH_INDEX_URL`, then
  `tabdpt==1.1.14` with the project's numpy/pandas/scikit-learn pins; the CPU
  environment and `pyproject.toml` are untouched;
- downloads `tabdpt1_1.safetensors` at Hugging Face revision `a5ca6e0…`;
- caches the raw OpenML datasets.

It finishes by checking the package versions and the checkpoint's SHA256. On a
rerun it verifies what exists instead of replacing it.

Jobs run with `HF_HUB_OFFLINE=1` and pass the checkpoint path explicitly, so
compute nodes never download anything.

### Prepared inputs

- **Ashna** points `PREPARED_VAL`, `PREPARED_TEST` and `M4_RANKINGS` in
  `site.env` at her existing LS6 roots: `results/prepared_validation_v1`,
  `results/prepared_grid_v1`, `results/m4_rankings_v1`.
- **Anyone else** runs `bash scripts/tacc/submit.sh prepare`. It writes to
  `$TABDPT_STORE/prepared` and prints the condition-004 mask hash and the
  Diabetes ranking hash; compare them with `VALIDATION.md`. Existing roots are
  kept, never regenerated over.

### Optional: Windows prediction files

Not needed. The smoke test checks against reference hashes and ROC-AUCs
committed in `scripts/tacc/reference_condition004.json`, taken from the laptop's
fp32 run of condition 004. For an additional per-query probability comparison,
copy that run (1.8 MB) from the laptop (Git Bash), with your LS6 `$WORK` path:

```bash
ssh ls6.tacc.utexas.edu 'mkdir -p $WORK/tabdpt_store/reference && echo $WORK'
scp -r results/model_runs/smoke2_diabetes_val_mcar30_s0_all     ls6.tacc.utexas.edu:<WORK>/tabdpt_store/reference/windows_smoke2_diabetes_val_mcar30_s0_all
```

The smoke job uses it whenever `$WINDOWS_REF/run.json` exists. Submit with
`COMPARE_WINDOWS=1` to make its absence an error.

## 2. Smoke test

```bash
bash scripts/tacc/submit.sh smoke --dry-run   # shows partition MaxTime and the sbatch line
bash scripts/tacc/submit.sh smoke
```

Log: `$RESULTS_ROOT/slurm_logs/tabdpt-smoke-<jobid>.out`.
Outputs: `$RESULTS_ROOT/tacc_smoke/job_<jobid>/`.

The job:

1. verifies the environment, the checkpoint bytes and the GPU;
2. records `nvidia-smi`, modules, `pip freeze` and the git commit;
3. runs the unit tests on the GPU, with the real-checkpoint parity test;
4. runs condition `004_diabetes_8e48ef3914d6` with every method and all six M4
   settings, twice:
   - `fp32/` with `--no-flash`;
   - `flash/` with the upstream Linux default.

**Mandatory checks** (`scripts/check_smoke_run.py`, on both runs, against
`scripts/tacc/reference_condition004.json`). The job fails unless all hold:

- inference ran on CUDA, with the pinned checkpoint (SHA256) and the expected
  attention setting;
- prepared inputs are intact (also checked once before the GPU runs, in
  `check_inputs.txt`): all seven inputs (split, training features/labels, masked
  queries, masks, both imputed queries) have the reference **content**, and so do
  the source, split, mask, query and target hashes and the M4 ranking hash.
  Raw file SHA256s are not portable: the Windows preparation wrote CRLF line
  endings, and `.npz` zips record the creating OS and depend on the zlib build.
  A file whose raw SHA256 differs passes only if its row IDs and order, column
  order, feature types, every value (exact doubles), missing-value positions,
  labels, split membership, mask dtype/shape/positions and mask metadata are all
  identical to the reference. Each input is reported as `byte-identical`,
  `identical bytes after CRLF->LF`, `identical content, different
  serialization`, or `different: <components>` (a failure);
- outputs are valid: M0, M1, M2, M3, I1, I2 and all six M4 settings have status
  ok; probabilities are finite, lie in [0, 1] and sum to 1; class and query
  order are consistent;
- the context is fixed: M1–M4/I1/I2 share one context retrieved from the
  incomplete query, equal to the reference row IDs (native full context, 460
  training rows);
- context masks are right: M1/I1/I2 mask nothing, M2 masks as many cells as M3,
  M4 masks no more than M3, and every mask hash equals the reference;
- for fp32 only, and only when the imputed queries and preprocessing hash are
  also identical: |ROC-AUC − Windows fp32 ROC-AUC| ≤ 1e-3 per method.
  Otherwise, and for flash, the AUC differences are reported as warnings.

**Optional per-query check** (`scripts/compare_runs.py`, when the Windows
files are present): per method max |Δp| ≤ 1e-4, the same predicted class except
within 1e-4 of 0.5, and |ΔROC-AUC| ≤ 1e-3. The adapter matched upstream TabDPT to
about 1e-6, so 1e-4 allows for different GPUs and builds.

Flash vs fp32 is always reported without a gate: it is a different numerical
setting (bf16/fp16 autocast). On success the job writes `SMOKE_PASSED`, with the
commit and whether the Windows files were used.

If a check fails, read `check_fp32.txt` before changing anything:

- `input <name>: content differs (...)` → the TACC prepared inputs really differ
  from the laptop's in the listed components; do not proceed. Without a GPU,
  `python scripts/check_smoke_run.py --prepared-root "$PREPARED_VAL"` repeats the
  input check, and `--describe-inputs "$PREPARED_VAL"` prints every digest;
- context or mask hashes differ → a retrieval or code difference;
- only an AUC difference → a numerical difference. Record it in `VALIDATION.md`
  before relaxing any tolerance.

## 3. Validation batch and M4 selection

The batch refuses to start unless a `SMOKE_PASSED` exists for the **same git
commit**. Either chain it to the smoke job, or submit it after the smoke test
has passed:

```bash
bash scripts/tacc/submit.sh validation --after <smoke_jobid>   # starts only if smoke succeeds
# or, after the smoke test has passed:
bash scripts/tacc/submit.sh validation
```

Settings:

- 18 conditions from `PREPARED_VAL`: Diabetes × {mcar, shared_columns} ×
  {0.1, 0.3, 0.5} × mask seeds {0, 1, 2};
- methods M0, M1, M2, M3, I1, I2, plus M4 at fractions {0.25, 0.5, 0.75} ×
  strategies {importance, random};
- fp32 (`--no-flash`), the same setting as the Windows evidence;
- one directory `$RESULTS_ROOT/val_diabetes_tacc_v1`.

**Resume.** `scripts/run_condition_batch.py` runs each condition in
`_inprogress/<id>`. It moves it to `<id>/` only after the runner exits 0 and
the outputs verify. Verification checks:

- every expected run label is present, and each has status ok and a prediction
  file;
- condition, split and query count are right;
- the same code commit and inference settings as the rest of the batch.

Resubmitting the same command continues the batch. Verified conditions are
re-checked and skipped. A changed setting, or a changed commit, is refused: use a
new directory instead.

**After a crash.** A leftover `_inprogress/<id>` stops the next job, because
partial outputs are never reused. Inspect it, then resubmit with:

```bash
bash scripts/tacc/submit.sh validation QUARANTINE_INCOMPLETE=1
```

This moves it to `_incomplete/<id>__<UTC time>/` and runs that condition again.
Nothing is deleted or overwritten. Runner output for every attempt is in
`_logs/<id>.log`.

**Selection.** Once `BATCH_COMPLETE.json` exists, the job runs:

```bash
python scripts/select_m4_fraction.py --runs $RESULTS_ROOT/val_diabetes_tacc_v1 \
    --output $RESULTS_ROOT/val_diabetes_tacc_v1_m4_selection.json
```

It refuses non-validation records. It averages paired ΔROC-AUC against M1,
first over mask seeds and then over mechanism × rate cells. It picks the
importance fraction with the largest mean (ties: lower log loss) and reports
the random control at the same fraction. An existing selection file is never
recomputed. That file freezes the M4 configuration.

Credit-g and QSAR use the same script. Dataset names are exact:

```bash
bash scripts/tacc/submit.sh validation DATASET=credit-g EXPECT=18
bash scripts/tacc/submit.sh validation DATASET=qsar-biodegradation EXPECT=18
```

Each reads its own ranking `$M4_RANKINGS/<dataset>.json`, writes
`$RESULTS_ROOT/val_<dataset>_tacc_v1` and its own selection file, and needs a
smoke test at the same commit.

## 4. E1: Table 2 reproduction (independent)

```bash
bash scripts/tacc/submit.sh e1                 # seeds 0-4 (team plan)
bash scripts/tacc/submit.sh e1 E1_SEEDS=50     # the paper's 50 seeds, if time allows
```

It runs `scripts/reproduce_table2.py` unchanged:

- raw OpenML Diabetes with zeros kept (not the cleaned Pima data);
- 80/20 split per seed, train-fitted min-max scaling;
- 10 labelled rows per class;
- global top-1000 pseudo-labels, then a refit;
- the official inference defaults with upstream flash attention.

The paper target is 72.01% over 50 seeds. Each job writes a new
`$RESULTS_ROOT/e1_table2/seeds0-N_job<jobid>/`, marked `COMPLETE` only when
`run.json` and every seed exist. `run.json` lists every deviation:

- seed count;
- the unpublished STUNT split and shot sampler;
- the re-implemented self-training on the v1.1 API.

Five seeds give a partial reproduction attempt, not a full one.

## 5. Test batch (for Ashna, after the M4 choice is frozen)

```bash
bash scripts/tacc/submit.sh test --dry-run
bash scripts/tacc/submit.sh test
```

By default the job reads `$RESULTS_ROOT/val_diabetes_tacc_v1` and its
`_m4_selection.json`: the files the validation job writes. Pass
`SELECTION=/full/path VAL_RUNS=/full/path` to use others.

This runs the 18 Diabetes **test** conditions from `PREPARED_TEST` with
`--final-test`. M4 runs only at the selected fraction, with importance and its
random control. `run_condition_batch.py` refuses the run if:

- there is no selection file, or `--m4-fractions` is passed;
- the ranking hash differs from the one in the selection;
- the validation batch is not complete;
- the model settings differ from the validation batch. These are the runner
  arguments, including the `--weights` path, plus the methods, strategies and
  ranking.

Output: `$RESULTS_ROOT/test_diabetes_tacc_v1`, with the same resume and
quarantine rules as validation. For another dataset add
`DATASET=<name> EXPECT=18`, with that dataset's own validation batch and
selection.

**Open team decision:** per-dataset selection, or applying the Diabetes fraction
to all datasets. The scripts implement per-dataset selection, which needs the
credit-g and QSAR validation batches.

## Checking outputs

```bash
squeue -u $USER
tail -f $RESULTS_ROOT/slurm_logs/tabdpt-validation-<jobid>.out
ls $RESULTS_ROOT/val_diabetes_tacc_v1          # complete conditions + BATCH_COMPLETE.json
ls $RESULTS_ROOT/val_diabetes_tacc_v1/_inprogress $RESULTS_ROOT/val_diabetes_tacc_v1/_incomplete
cat $RESULTS_ROOT/val_diabetes_tacc_v1/*/summary.csv | head
```

Record job IDs and completion status in `VALIDATION.md`. Results themselves
stay out of Git: predictions, metrics, selection JSON, E1 outputs and logs.
