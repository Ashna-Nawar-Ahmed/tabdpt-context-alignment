# Validation performed, November 23, 2026

Executed in this ChatGPT coding workspace, not Palomino or TACC:

- 35 offline unit tests: data policies, deterministic/disjoint splits, mocked
  OpenML response and version guard, missingness, mixed-type imputation, leakage
  guards, metrics, strict pairing, aggregation and shared integration fixture.
- Offline smoke with three mask seeds and M1/I1/I2 using dummy probabilities:
  nine records, six paired comparisons; masks, JSONL, CSV summaries and plot written.
- Editable package installation succeeded in an isolated virtual environment with
  existing dependencies (`--no-deps --no-build-isolation`). This checks packaging,
  not downloading a fresh environment from a package registry.
- Every Python source file parsed successfully.

Runtime: Python 3.12.14, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0,
SciPy 1.17.0, joblib 1.5.3, threadpoolctl 3.6.0, matplotlib 3.10.8.
Direct runtime dependencies are pinned in pyproject.toml. Transitive dependencies
and Python are recorded here; this is not a complete cross-platform lockfile.

A real OpenML Diabetes preparation attempt did not finish within a 30-second
time limit in this workspace. Therefore real OpenML download/preparation remains
UNVERIFIED. The loader was tested against a mocked OpenML response; neither that
test nor this timeout is evidence of a successful real-data run. Run
`python scripts/prepare_data.py --dataset diabetes` on Palomino to verify it.

No TabDPT installation, paper-compatible checkpoint audit, GPU inference, model
alignment tests, Table 2 reproduction or project results have been run. The CI
workflow is supplied but has not run on GitHub. The team's remote repository has
not been created or modified.

## Subsequent LS6 validation — November 23, 2026

This update supersedes the earlier pending real-data validation status.

- Installed successfully in a user-owned Python 3.12.11 virtual environment on LS6.
- All 35 unit tests passed.
- Offline smoke passed: 9 mock records and 6 paired comparisons.
- Real OpenML Diabetes preparation completed successfully.
- Split sizes: 460 training, 154 validation, 154 test rows.
- Invalid zeros converted: plas=5, pres=35, skin=227, insu=374, mass=11.
- Requested synthetic MCAR rate: 30%; realized observed-cell rate: 29.1397%.
- No fully erased query required a retained observation.
- Median/mode and kNN both returned zero remaining missing query values.
- Both imputers recorded the same training-feature hash.
- Environment snapshot and execution log are retained under results/setup on LS6.
- No TabDPT inference, Table 2 reproduction, or alignment comparison has run.
