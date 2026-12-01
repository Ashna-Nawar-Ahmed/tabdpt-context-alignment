# TabPFN reproducibility repair (v3)

## What the uploaded v2 results show

The job numbered 3623398 produced a successful six-method smoke run and all
18 validation conditions (108 method records). Their completion hashes verify.
The archive has no completed test stage and no validation-parity success file.
Re-running the original-versus-supplement checker fails at M3. Across the full
validation grid, M0, M1, I1 and I2 match v1 predictions exactly. M3 differs above
the unchanged 1e-4 probability tolerance in 13 of 18 conditions; its largest
probability difference is 0.0320029557. Dataset, training, and runtime identities
match. These are not new validated test findings.

## Diagnosis and narrow repair

The pinned TabPFN package's CPU preprocessing adds SVD-derived features using
sklearn's ARPACK TruncatedSVD. sklearn 1.8.0 seeds its initial vector, but the
inspected SciPy svds path calls eigsh without forwarding an RNG. When masked
columns leave a rank-deficient matrix, additional random solver vectors can
therefore vary between repeated fits. The estimator's random_state=0 is not
sufficient to control that path.

Local tests reproduced variability even when simply repeating M3, without M2.
A rank-deficient SVD test varied despite the seeded initial vector. Supplying a
fresh fixed RNG to the inner eigsh call made that regression case repeat exactly.
A separate real-checkpoint test with only one or two observed query features
also repeated exactly after the repair, including after an intervening M2 fit.
The fresh GPU validation repeat will check this on the actual project inputs.

`src/tabdpt_ext/svd_reproducibility.py` temporarily supplies rng seeded with 0 to
that inner call, scoped around serial estimator fit/predict. The original
function is restored on exit, including after exceptions. No installed package
files are edited. The hook fails if the required rng argument is absent or if
upstream starts supplying its own RNG; such a change needs another audit.

The repair keeps the existing SVD algorithm and component count, the checkpoint,
ensemble size, temperature, masks, splits and methods. It applies identically to
all six methods. It does not tune anything against validation or test accuracy.
No dependency upgrade, additional checkpoint, or administrator access is needed.
The shim is serial-only; retain n_preprocessing_jobs=1 and do not concurrently
call the adapter from multiple threads. Source hashes and the Git commit record
the change; settings include the explicit SVD RNG policy.

Useful source references are the pinned TabPFN
`preprocessing/steps/add_svd_features_step.py`, sklearn 1.8.0
`decomposition/_truncated_svd.py`, and the installed SciPy
`sparse/linalg/_eigen/_svds.py`. SciPy documents the eigsh RNG argument at
https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.eigsh.html.
The later TabPFN release note about a truncated-SVD randomness fix concerns
another implementation path; do not claim that merely upgrading the package
would resolve this particular CPU path without testing it.

## Fresh experiment and gates

Submit `scripts/tacc/tabpfn_repro.slurm`, which writes only to
`$WORK/tabpfn_store/results/controls_diabetes_v3/`:

1. Run the 27 focused tests and GPU smoke.
2. Run the complete six-method validation grid (18 conditions, 108 records).
3. Run the same validation grid again, reversing condition and method execution
   order, in a separate Python process and output directory.
4. Hash-check both completed runs and compare every original query's
   probabilities for all methods, using the existing 1e-4 tolerance. Data and
   model identities and masks must match. The comparison does not require any
   method to have higher accuracy. A self-comparison is rejected.
5. Only if the repeat check succeeds, run all six methods on the test grid.

The reverse-order execution is only a correctness check; do not count it as
another statistical seed or average it with the primary validation records.
`VALIDATION_REPEAT_PASSED.json` records the maximum probability difference by
method and binds the two completion files. The test output has its own
`COMPLETE.json`. A missing marker or failed Slurm exit is not success.

The old v1/v2 comparison cannot serve as the new numerical gate because it
contains the uncontrolled SVD randomness being repaired. This does not relax
the probability tolerance: the gate now tests independent corrected runs.
Retain the originals and document why the corrected experiment supersedes them.

## Report implications

Do not finalize the previous TabPFN AUC numbers as the definitive comparison
while this rerun is pending. Once v3 completes and is verified, use its entire
six-method test grid consistently. Do not select whichever run gives a nicer
result. Add a short reproducibility note about the SVD RNG repair and disclose
that it was discovered during the supplemental control check. The TabDPT
results and Nawshin's TabDPT work are unaffected by this change.

## Checks already completed locally

- 27 focused tests passed, including the rank-deficient SVD regression,
  restoration of the hook after exceptions, unchanged global NumPy RNG state,
  full validation repeat with reversed execution order, and artifact tampering.
- With the real pinned TabPFN-v2 checkpoint on synthetic CPU inputs: repeated M3
  max difference = 0; M3 after M2 max difference = 0. The largest order/batch
  smoke difference across M1/M2/M3 was 1.79e-7, below 1e-4.
- Native all-NaN-column warnings remained, but probabilities were finite and
  normalized. These checks are not project-data GPU experiment results.
- LS6 GPU smoke, full validation repeat, and corrected test are pending.
