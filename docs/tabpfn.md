# TabPFN-v2 comparison

**Status update:** v2 stopped at its original-prediction consistency check.
Use [the v3 reproducibility repair](tabpfn_reproducibility.md) and
`scripts/tacc/tabpfn_repro.slurm` for new runs. Keep v1/v2 results as historical
outputs; do not mix them into the corrected comparison.

The original five-method experiment below is retained as v1. A supplementary
M2 random-mask control and synchronized GPU memory/timing measurements are
documented in [tabpfn_controls.md](tabpfn_controls.md). Use its job script for
the six-method v2 run; do not reuse the v1 output paths after this update.

## Question and scope

Does matching context missingness to query missingness help a second frozen
tabular foundation model, and how does it compare with repairing the query?
This is a new experiment, not a reproduction of Cai or Rehman's results.
We use Diabetes only for this second-model check; conclusions about differences
between models are therefore limited to this dataset and protocol.

The Python package version is **8.0.0**. The **model is TabPFN-v2**, selected
explicitly through `create_default_for_version(ModelVersion.V2)` and a local
checkpoint path. No network weights are trained or fine-tuned. `fit` supplies
labeled training context and estimates native preprocessing transformations.

## Fixed experiment

Reuse the original project's prepared Diabetes artifacts, including Pima zero
cleaning, the 60/20/20 split, the exact row order, and train-only imputations.
Do not regenerate splits or imputations in the TabPFN environment.
Use both MCAR and shared-column missingness, rates 0.1/0.3/0.5, and mask seeds
0/1/2: 18 validation conditions and 18 held-out test conditions.

| Method | Query | Labeled training context |
| --- | --- | --- |
| M0 | No added synthetic missingness; natural gaps remain | Original training features |
| M1 | Incomplete query | Original training features |
| M3 | Same incomplete query | Set all training values in that query's missing columns to NaN |
| I1 | Saved training-only median/mode repair | Original training features |
| I2 | Saved training-only kNN repair | Original training features |

M3 uses the **combined natural and synthetic mask**, matching the TabDPT
experiment. Queries with the same mask share a fitted context; the output is
restored to original row order. Query rows never donate training values, and
query labels are read only after every method has attempted prediction.

All methods use all 460 training rows in their original order. The existing
TabDPT context limit (2048) also exceeds this pool, so neither arm needs a
different retrieval subset on Diabetes. Different native preprocessing is
part of the model comparison, not a controlled architecture-only ablation.

Use the v2 defaults of 8 estimators and temperature 0.9; inference seed 0,
float32, one preprocessing worker, no tuning configuration, no external
scaling. M4 selection is not part of this focused second-model check. There
is no validation-based hyperparameter search: validation verifies that the
fixed comparison runs correctly before test scoring is allowed.

## Missing values: what we can and cannot claim

Source inspection of the pinned package shows that the v2 NaN encoder computes
training-column means to fill missing values and can retain separate missing
indicators (`keep_nans`). Its mean helper returns zero for an entirely missing
column. The preprocessing pipeline also removes constant features, but its
equality test does not treat NaN as equal to itself. Consequently, setting a
whole context column to NaN must not be described as simply deleting a column.
We keep the public estimator's native preprocessing and check finite output
with the actual checkpoint. M3 refits preprocessing on each masked context;
the experiment measures the effect of this whole input-level intervention.

Audited upstream files and their hashes are recorded in every run:
`classifier.py`, `inference_config.py`,
`architectures/encoders/steps/nan_handling_encoder_step.py`, and
`preprocessing/steps/remove_constant_features_step.py`.
The shared result field `model_code_commit` contains the explicit package
release ID `pypi:tabpfn==8.0.0`, not an upstream Git commit.

## Environment and checkpoint

Use a separate checkout/environment so installing dependencies does not alter
active TabDPT jobs. On LS6, with a new environment activated:

```bash
python -m pip install 'torch==2.11.0' --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-tabpfn.txt
python -m pip install --no-deps -e .
python -m pip check
export TABPFN_DISABLE_TELEMETRY=1
export HF_HUB_OFFLINE=0
python scripts/setup_tabpfn.py --store "$WORK/tabpfn_store"
```

Repository: `Prior-Labs/TabPFN-v2-clf`.
Revision: `275f19d2add9c2c0de38f9ebaded3856599fa2e7`.
File: `tabpfn-v2-classifier-v2_default.ckpt`.
SHA256: `cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49`.
No checkpoint, dataset, or machine-specific setup JSON belongs in Git.

## Run on LS6

The job script uses `$SCRATCH/python-envs/tabpfn-v2-py312` and
`$WORK/tabpfn_store`. Set `TABPFN_VENV` to override the environment path.
Prepared inputs are read from `$WORK/dl-projects/tabdpt-context-alignment/results`;
set `TABDPT_PREPARED_REPO` to override that repository path.
Commit the code before model jobs and keep this checkout unchanged through
smoke, validation, and test. No merge into main is needed to run the branch.

```bash
python -m unittest discover -s tests -p 'test_tabpfn.py' -v
mkdir -p "$WORK/tabpfn_store/results/slurm_logs"
sbatch -A ASC25084 -p gpu-a100-small -t 01:00:00 -N 1 -n 1 \
  -J tabpfn-smoke -o "$WORK/tabpfn_store/results/slurm_logs/tabpfn-smoke-%j.out" \
  --export=ALL,TABPFN_STAGE=smoke scripts/tacc/tabpfn_job.slurm
```

The smoke runs 12 queries from validation MCAR 30%, seed 0, across all five
methods. It also verifies zero-alignment parity, query-order invariance, and
batch-versus-single-query agreement on four validation queries with probability
tolerance 1e-4. It checks correctness, not a required accuracy score.

Only after smoke passes, submit validation with the same command, changing
the job name/log prefix to `tabpfn-validation`, time to `04:00:00`, and export
to `TABPFN_STAGE=validation`. Only after validation passes, do the same for
`tabpfn-test` and `TABPFN_STAGE=test`. Full validation/test each produce 90
method-condition records. We examine validation for implementation failures,
not to cherry-pick which methods or missingness settings reach the test set.

Each stage checks the previous stage's completion file, artifact hashes, code,
package versions, model settings, and training-pool identity. Jobs run offline.
CPU is allowed only for development smoke checks, and CPU completion cannot
authorize a CUDA comparison because the runtime identities differ.

## Results and interruptions

Outputs live in `$WORK/tabpfn_store/results/{stage}_diabetes_v1/`:
`run.json`, per-condition predictions, `results.jsonl`, `metrics.csv`,
`paired.csv`, `paired_summary.csv`, and `COMPLETE.json` after full success.
Per-job dependency snapshots are in `job_JOBID/`.

Successful conditions are hash-verified and skipped on resubmission. A failed
or interrupted condition is retained and blocks overwrite. Inspect its log;
if retrying unchanged code, move that one partial condition outside the run
directory before resubmitting. Never delete completed results to hide errors.
An OS file lock prevents two jobs from writing the same stage simultaneously.

Primary metric is ROC-AUC; also report balanced accuracy, log loss, accuracy.
Compare M3/I1/I2 against M1 **within each model first**, using the same query
IDs, split and missingness masks. Across models, compare those paired changes;
do not concatenate model records into a single within-model pairing operation.
M0 is a reference, excluded from paired deltas. Summaries average mask seeds
within each mechanism/rate and use sample SD; three masks on one fixed split
do not support broad population significance claims.

Keep native missingness behavior, inference settings, and the use of only
Diabetes explicit in the final report. Preserve the project's AI-use disclosure.

## Development verification, November 28, 2026

The combined offline suite ran 127 tests: 101 passed and 26 TabDPT dependency
tests were skipped. The 14 new TabPFN tests all passed. A separate real-checkpoint
CPU check used 40 synthetic training rows, eight features and four queries.
All five method paths returned valid probabilities. Zero-alignment and query
reordering differences were zero; largest batch/single-query difference was
3.58e-7, below the predetermined 1e-4 tolerance. These synthetic checks are
software validation, not project dataset results. Native preprocessing emitted
all-NaN-column warnings for M3 but produced finite, normalized predictions.
The LS6 GPU smoke and full real-data comparisons remain pending.

## Sources

- https://pypi.org/project/tabpfn/8.0.0/
- https://huggingface.co/Prior-Labs/TabPFN-v2-clf
- https://doi.org/10.1038/s41586-024-08328-6
