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

## Model-side validation (Nawshin) — November 26, 2026

Executed on a Windows 11 laptop (NVIDIA RTX 4050 Laptop GPU, 6 GB), branch
`feat/nawshin-tabdpt-adapter`. Not TACC: the TACC connectors were unavailable in
this session. Details and source references: `docs/implementation_audit.md`.

**Model and environments**
- `tabdpt==1.1.14` (byte-identical to upstream tag v1.1.14, commit `ba2b6eb`),
  checkpoint `Layer6/TabDPT@a5ca6e0:tabdpt1_1.safetensors`, SHA256
  `4ec5d9e94e2502d21bfcf68b3a9a0b73d5520181f58f57712b1f710efedb28c7`
  (76.9M parameters, 16 layers).
- Model env: Python 3.12.9, torch 2.11.0+cu128 (CUDA 12.8), faiss-cpu 1.12.0,
  plus the unchanged project pins (numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0).
- Windows needs `use_flash=False` (fp32 attention; no flash kernel) and
  `compile=False` (no Triton).
- Official classification example: accuracy 0.99158 on sklearn digits.

**Tests:** 90 total = the 52 existing tests (unchanged) + 38 new ones.
- Model env, CPU: 90/90 passed, including the opt-in real-checkpoint parity test.
- Model env, GPU (`TABDPT_TEST_DEVICE=cuda`): 90/90 passed.
- CPU-only project env: 64 passed, 26 model tests skipped by design.

**Native parity on real data** (Diabetes validation condition
`004_diabetes_8e48ef3914d6`, all 154 queries, real checkpoint, GPU fp32,
8 ensemble members): the adapter given upstream's own contexts versus upstream
`ensemble_predict_proba` gives max |Δp| = 7.2e-7 with full-training context
(default context 2048 > 460 training rows) and 5.5e-8 with native kNN
retrieval (k=128). Argmax agreement was 100% in both cases.

**Locally regenerated inputs.** These are not Ashna's LS6 artifacts.
- `configs/preparation_validation.json` → `results/prepared_validation_local_v1`:
  54/54 ok.
- `python -m tabdpt_ext.feature_ranking` → `results/m4_rankings_local_v1`:
  auxiliary AUCs 0.8740 / 0.7946 / 0.9197, identical to the LS6 log.
- Hashes to compare against LS6, for diabetes condition 004:
  - source_sha256 `ed6b7fa2…270f727a`
  - split_hash `c431adf7…b81ae567`
  - mask_hash `3e870ecd…b06ee8c`
  - train_X sha256 `9c977290…0a7683`
  - ranking_hash `0c15eeef…62a89`

**Real TabDPT validation results** (Diabetes, MCAR, mask seed 0, all 154
validation queries, full-training context, 8 ensemble members, frozen
identical context IDs for every paired method, ~25 s and 1.24 GB peak GPU
memory per method). Positive class: `tested_positive`.

| Method | ROC-AUC, rate 0.1 (`001`) | ROC-AUC, rate 0.3 (`004`) | Log loss, rate 0.3 |
| --- | --- | --- | --- |
| M1 | 0.8607 | 0.7920 | 0.5186 |
| M2 | 0.8531 | 0.7554 | 0.5453 |
| M3 | 0.8641 | 0.8080 | 0.4993 |
| M4 importance f=0.25 / 0.5 / 0.75 | 0.8600 / 0.8644 / 0.8637 | 0.7891 / 0.7876 / 0.7930 | 0.5217 / 0.5268 / 0.5185 |
| M4 random f=0.25 / 0.5 / 0.75 | 0.8604 / 0.8644 / 0.8637 | 0.8037 / 0.8011 / 0.8044 | 0.5025 / 0.5095 / 0.5050 |
| I1 | 0.8626 | 0.7817 | 0.5390 |
| I2 | 0.8752 | 0.7898 | 0.5253 |

These are two conditions on one mask seed: descriptive smoke evidence, not
conclusions.
- **M4 fraction is not selected.** A batch over all 18 Diabetes validation
  conditions was stopped by the session after condition 001 because the
  machine ran low on RAM. Its partial condition-002 output is labelled
  INCOMPLETE and must not be used.
- **Paper reproduction is not executed.** `scripts/reproduce_table2.py` is
  written and compile-checked only.
- No test-split model results exist.

## TACC execution status (Nawshin) — November 28, 2026

Operational status only; scores and result files stay on TACC, outside Git.
Lonestar6, NVIDIA A100-PCIE-40GB, `tabdpt==1.1.14`, checkpoint SHA256
`4ec5d9e9…db28c7`, branch `feat/nawshin-tabdpt-adapter`.

| Step | Job | Status |
| --- | --- | --- |
| Validation/test inputs and M4 rankings regenerated on TACC | 3616601 | complete: 54 + 54 conditions, 3 rankings; condition-004 mask hash and Diabetes ranking hash match the values above |
| Smoke test, first attempt | 3617209 | failed its input check only: raw SHA256s of Windows (CRLF) and Linux files differ |
| Smoke test, content-based input check (commit `18e6fc3`) | 3617253 | passed |
| Diabetes validation batch, 18 conditions, with M4 selection | 3617349 | complete |
| E1, 5 seeds | 3617351 | complete |

This supersedes the November 26 notes above: the M4 fraction has been selected
for Diabetes on TACC validation records, and E1 has been executed (5 seeds,
partial reproduction attempt). Not yet run: Credit-g and QSAR validation, and
every final test batch. Next steps: `docs/NAWSHIN_FINAL_HANDOFF.md`.
