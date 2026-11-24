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

## Three-dataset validation — November 23, 2026

All three datasets completed preparation and both imputation baselines on LS6
with split seed 42, mask seed 0, and requested missingness rate 0.3.

| Dataset | Train/val/test | MCAR realized rate | Shared columns | Shared realized cell rate |
|---|---|---|---|---|
| Diabetes | 460/154/154 | 29.1397% | 2/8: pres, insu | 19.6115% |
| Credit-g | 600/200/200 | 29.9500% | 6/20 | 30.0000% |
| QSAR Biodegradation | 633/211/211 | 30.1815% | 12/41 | 29.2683% |

Median/mode and kNN returned zero remaining missing values in all six runs.
No MCAR row rescue or shared-column rejection was needed in these runs.
Within each dataset, source and training-feature hashes matched across mechanisms.

The shared-column rate selects a rounded count of whole columns. Natural missing
values are excluded from synthetic masking, explaining Diabetes's lower realized
observed-cell rate. Requested rates are not equal realized corruption budgets.

These are data-pipeline checks, not model-performance results. Other rates and
seeds, TabDPT inference, and paper reproduction remain to be evaluated.

## Full preparation-grid validation on LS6

- All 44 unit tests passed.
- Prepared all 54 real-data conditions successfully; zero failures.
- Datasets: diabetes, credit-g, qsar-biodegradation.
- Mechanisms: mcar and shared_columns.
- Requested missingness rates: 0.1, 0.3, 0.5.
- Mask seeds: 0, 1, 2; split seed: 42.
- Query split: test.
- Median/mode and kNN imputers fitted using training features only.
- All successful conditions include masked queries, repaired queries,
  separate missingness masks, and provenance manifests.
- Both imputers returned zero remaining missing query values.
- Outputs: results/prepared_grid_v1/
- Execution log: results/setup/preparation-grid.log
- No TabDPT inference or predictive-performance comparison has run.

## M4 ranking and subset-selection validation on LS6

- All 52 unit tests passed.
- Training-only auxiliary feature rankings were generated for all three datasets.
- Each dataset's training split was divided internally: 80% for fitting the
  auxiliary preprocessing/random forest and 20% for permutation importance.
- Project validation and test rows were not used for ranking estimation.
- Auxiliary ROC-AUC: diabetes=0.8740, credit-g=0.7946,
  qsar-biodegradation=0.9197, as rounded in the execution log.
- No weak-ranking warning was triggered.
- Tests cover reproducibility, training-only partition membership, known-signal
  ranking, subset restrictions, masking budgets, endpoints, and random-control
  stability across query ordering and batching.
- Ranking artifacts: results/m4_rankings_v1/
- Execution log: results/setup/m4-ranking.log
- These auxiliary scores are not TabDPT results.
- M4 alignment-strength selection and predictive comparisons remain pending.

## Validation-input preparation on LS6

- Prepared all 54 validation conditions successfully; zero failures.
- Used configs/preparation_validation.json with query_split="val".
- Dataset, missingness-rate, mechanism and seed grid matches the test preparation.
- Outputs: results/prepared_validation_v1/
- Execution log: results/setup/preparation-validation.log
- Existing test preparations and M4 rankings were not overwritten.
- No TabDPT validation predictions or M4 strength selection have run.
