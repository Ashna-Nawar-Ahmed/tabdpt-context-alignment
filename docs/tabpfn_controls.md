# Supplementary TabPFN random-mask control

**Status update:** v2 stopped at its original-prediction consistency check.
Use [the v3 reproducibility repair](tabpfn_reproducibility.md) and
`scripts/tacc/tabpfn_repro.slurm` for new runs. Keep v1/v2 results as historical
outputs; do not mix them into the corrected comparison.

## Why this was added

The original completed experiment compares no alignment (M1), exact alignment
(M3), and two query repairs (I1/I2), with M0 as a reference. This tests whether
alignment helps the second model. The proposal's primary TabDPT comparison also
contains M2: hide the same number of context columns, chosen randomly from all
features. Adding M2 to TabPFN distinguishes targeted matching from arbitrary
context masking. This strengthens the second-model comparison; the professor
did not explicitly require a full TabPFN M0–M4 replication.

This supplement was specified after the original test results were available.
It must be described as a supplementary control, not a prospectively untouched
confirmation. The original results stay unchanged. No masks, splits, inference
settings, temperatures, seeds, or imputation parameters are selected using test
scores. Retain M2 whether it helps or hurts.

## What changes

- Reuse `alignment.random_equal_budget_mask`, the exact TabDPT M2 rule, seed 0.
  Each query's random mask has the same number of columns as its saved combined
  natural-plus-synthetic mask. Observed query columns may be selected. The query
  itself stays unchanged, including its observed values; only context is masked.
- Group identical context masks and call the same native TabPFN fit/predict path
  used by M3. No frozen network weights are trained. All 460 training rows and
  labels remain the same.
- Run all six methods: M0, M1, M2, M3, I1, I2. Repeating existing methods checks
  that the additional instrumentation and method order have not changed them.
- Measure synchronized time around context copying, estimator construction,
  fitting native preprocessing, and prediction. Record peak PyTorch-allocated
  GPU bytes per method, including any resident cached model allocations. This
  is not total device memory and does not include earlier query imputation.
- Preserve the same 18 validation and 18 test conditions. Each full stage has
  108 method records. The smoke uses 12 validation queries and also checks
  query ordering, batching, and zero-alignment behavior.

Different native preprocessing is retained across model families. TabDPT masks
in its standardized feature space, while TabPFN marks raw context values as NaN
and refits its native preprocessing. The comparison tests an input-level policy
across two pipelines, not identical internal transformations or architecture alone.

## Running

Use the existing TabPFN environment and a clean committed checkout. The single
`scripts/tacc/tabpfn_controls.slurm` job runs smoke, validation, and test in that
order, with stage-completion and identity checks. After validation and test,
`scripts/check_tabpfn_controls.py` checks all original-method predictions against
the corresponding v1 output, with the existing 1e-4 probability tolerance. It
also verifies unchanged data identities and equal M2/M3 budgets. A mismatch
stops the job for investigation; there is no performance-improvement gate.

New output: `$WORK/tabpfn_store/results/controls_diabetes_v2/`, containing
`smoke/`, `validation/`, `test/`, `validation_parity.json`, `test_parity.json`,
and per-job environment snapshots. Original `*_diabetes_v1` folders are read-only.
The old `tabpfn_job.slurm` uses v1 paths: do not use it with this updated code.
Completed v2 conditions may be resumed with the same code. Interrupted partial
conditions are retained and block overwrite, as in the original runner.

Do not merge or change code while this job is running. The new source is fully
identified by the Git commit and source hashes. No changes to TabDPT code or its
completed results are necessary. Do not add raw results/checkpoints to Git.

## Interpretation

Report M3−M1 and M3−M2 on the same Diabetes conditions within each model. Then
compare those changes across models only after verifying Nawshin's Diabetes
split, masks, targets, context IDs, and class order against these artifacts.
Model/checkpoint/preprocessing hashes are expected to differ between models.
Do not pair different datasets or compare raw runtimes as a model-speed ranking.
Three masks of one fixed split are not three independent datasets.

## Local checks completed on November 29, 2026

- 20 focused unit tests passed, including the complete smoke/validation/test
  stage chain, failure retention, mask budget and query-order checks, and GPU
  measurement boundaries using mocked CUDA calls.
- A separate real pinned-v2 checkpoint CPU check on synthetic data passed M2
  equal-budget and prediction-parity checks. Largest batch/single-query
  difference: 5.96e-8; M2's difference was zero; tolerance: 1e-4.
- Native all-NaN-column warnings occurred, but predictions were finite and
  normalized. These are implementation checks, not new Diabetes results.
- GPU smoke, full supplemental inference, and real memory measurements still
  need to run on LS6. The job performs those checks before marking completion.
