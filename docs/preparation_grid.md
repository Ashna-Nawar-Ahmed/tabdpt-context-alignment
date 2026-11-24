# Preparing the extension grid

This adds a CPU-only artifact preparation runner to Ashna's existing pipeline.
It does not run TabDPT, reproduce Table 2, choose an alignment method, or measure
prediction performance. The original interfaces and single-dataset audit remain
unchanged. No additional packages are required.

## Configuration and run

`configs/preparation_grid.json` defines 54 conditions: 3 datasets × 2 mechanisms
× 3 requested rates (0.1/0.3/0.5) × 3 mask seeds (0/1/2). Split seed 42 and k=5
are fixed. Each dataset loads once; each imputer fits once on training features.
Diabetes uses `pima_clean`; the other datasets use `as_provided`. OpenML IDs are
37, 31 and 1494 through the existing loader. Returned versions and source hashes
are recorded in each dataset's split manifest.

From the repository root, with the existing environment active:

```bash
python -m unittest discover -s tests -v
python scripts/prepare_grid.py --dry-run
python -u scripts/prepare_grid.py --output results/prepared_grid_v1
```

On LS6, run tests and preparation inside a CPU allocation (not the login node).
The new runner does not need a GPU. Existing source and cached OpenML files can
stay in the project's current locations; it defaults to `data/openml` for cache.
The runner is serial; limiting BLAS/OpenMP threads to 1 is appropriate.

The default query split is **test**. Preparing these inputs does not evaluate
models. Choose M4 strength, feature-ranking choices, or any other hyperparameters
on validation data only, before inspecting test performance. For a validation
grid, copy the config, set `query_split` to `val`, and use a separate output root.
The validation grid has its own masks and row IDs. Do not treat mask seeds as
independent data splits or replace the paper's E1 protocol with this grid.

## Saved artifacts

All paths in a condition manifest are relative to the output root.

| Artifact | Purpose |
| --- | --- |
| `config.json`, `run.json` | Configuration, package versions, code commit/dirty state, source file hashes |
| `index.json`, `summary.csv` | Every planned condition and its pending/ok/failed status |
| `datasets/<name>/split_manifest.json` | Exact train/val/test IDs, feature schema, preprocessing policy and provenance |
| `datasets/<name>/train_X.json`, `train_y.json` | Training context pool and its labels |
| `conditions/<id>/query_masked.json` | Incomplete queries in original units/categories |
| `conditions/<id>/query_median_mode.json`, `query_knn.json` | I1/I2 repaired queries, fitted from training features only |
| `conditions/<id>/masks.npz` | Separate natural, synthetic and combined masks, plus ordered IDs/columns |
| `conditions/<id>/manifest.json` | Input paths and SHA256 hashes, mask metadata and imputer provenance |
| `evaluation/<name>/query_reference_X.json`, `query_y.json` | Before-synthetic features and held-out labels, for separate reference runs/scoring |

Feature JSON preserves column order, string categories, source row IDs, and
floating-point values, with JSON null representing missing values. Use
`tabdpt_ext.preparation.load_frame(path)` to reconstruct a feature DataFrame.
Load masks using `numpy.load(path, allow_pickle=False)`; the keys are `natural`,
`synthetic`, `combined`, and `metadata` (a JSON string).

## Adapter integration

1. Select only index entries with `status == "ok"`. Resolve their manifest paths
   against the output root and verify artifact hashes before consuming them.
2. Retrieve context IDs using `train_X` and **query_masked only**. Freeze those
   IDs across the compared methods, including I1/I2. Imputed values must not
   influence context retrieval in the paired comparison.
3. For alignment use the saved **combined** mask, even after query imputation.
   Apply M1/M2/M3/M4 to the same retrieved context pool as specified in the shared
   protocol. Do not rerun missingness generation in the adapter.
4. Use `query_median_mode` for I1 or `query_knn` for I2. Training features remain
   naturally incomplete; model-specific encoding and NaN handling belong to the
   adapter. These query imputations do not pre-impute the context pool.
5. Keep `evaluation_only` inputs out of retrieval, imputation, scaling and
   prediction. Held-out labels are only for scoring. Reference query features
   may be used for a separately identified M0 run, never to help an incomplete
   query. M0 means no synthetic missingness; natural missingness can remain.

The file organization reduces accidental leakage but is not an access-control
mechanism. The adapter must still respect these boundaries. The runner does not
compute retrieval IDs or change the existing evaluation-record contract; the
adapter must provide context hashes, model/checkpoint provenance and predictions.

The kNN definition is the existing mixed-type, train-pool baseline: shared-field
RMS distance with train-standardized numeric differences and categorical 0/1
mismatches, deterministic donor ties, and train median/mode fallback when no
usable donors exist. This is not sklearn's numeric-only KNNImputer or missForest.
Zero remaining missing values confirms filling, not imputation accuracy.

## Rates, interruption and failures

Requested cell rates and realized rates can differ. Constrained MCAR preserves
at least one observed feature per query; it is not strictly independent MCAR
after that safeguard. Shared-column outages round the requested number of
columns half-up and can skip a column that would erase a query. Natural missing
cells are never counted as new synthetic removals. The summary records realized
observed-cell rates and shared-column fractions separately. Selected columns and
safeguard counts remain in the manifest.

The output directory must be new or empty. Nothing is silently overwritten or
resumed. A dataset failure marks all its conditions failed; a condition failure
is recorded and later conditions still run. The CLI exits nonzero if any
condition fails. The index and CSV are updated after each condition. If a job is
interrupted, unfinished conditions remain pending; the index is authoritative.
Partially written files belonging to failed/pending conditions must not be used.
Use a fresh output root for a retry after fixing the cause.

Keep result caches and datasets out of Git. Commit the runner, config, tests and
documentation; record LS6 execution results in `VALIDATION.md` only after running
them. Offline tests use synthetic fixtures and do not establish real-data grid
completion. The earlier six real-data audits remain separate evidence.
