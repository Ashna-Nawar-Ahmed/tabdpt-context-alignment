# Shared interface v0.1

Prepared from the team's handoff at Ashna's request. The shared repository now
contains the validated data components and preparation runner. Model integration
and joint acceptance of the adapter contract still need confirmation. Start with
[the integration handoff](NAWSHIN_HANDOFF.md), then review this exact contract
together before writing adapter glue.

## Ownership

| Owner | Files |
|---|---|
| Shared initial commit | contracts.py, fixtures.py, configs/base.yaml, pyproject.toml, .gitignore, README.md |
| Ashna | data.py, missingness.py, imputation.py, evaluation.py, scripts/prepare_data.py, scripts/smoke_data_pipeline.py, tests/test_data.py, tests/test_missingness.py, tests/test_imputation.py, tests/test_evaluation.py |
| Nawshin, not implemented here | backbone.py, retrieval.py, alignment.py, scripts/reproduce_table2.py, docs/implementation_audit.md, tests/test_backbone.py, tests/test_alignment.py, tests/test_retrieval.py |
| Joint, not implemented here | scripts/run_experiments.py and final experiment configuration |

No empty model files or invented inference implementations are included.

## Feature and label contract

- `X` is a pandas DataFrame. Index = stable original row IDs; columns = original
  ordered feature names. Numeric columns are float64, missing = NaN. Categorical
  values are strings in object columns, missing = NaN. No artificial category code.
- `feature_types` is an ordered dictionary mapping every column to `numeric` or
  `categorical`. Preserved before any model-specific encoding.
- `y` is a Series indexed identically to `X`. DatasetBundle.classes is the two
  sorted training label strings. `classes[1]` is the evaluation positive class.
  Dataset reports must record which clinical/semantic label this corresponds to.
- Mask arrays are boolean `[rows, features]`; True means missing. Alignment uses
  **combined natural + synthetic missingness from the query BEFORE imputation**.
  `observed_mask` in generate_missingness is the opposite: True means observed.
- Rows, columns and features MUST NOT be reordered without moving every associated
  label, mask, prediction and ID identically. A pandas index is not a model feature.
- M0 means no added synthetic missingness; natural missingness remains in cleaned
  Pima. Do not call M0 fully observed or guaranteed best-performing.

## Implemented functions

```python
raw = load_raw_dataset("diabetes")  # E1 handoff; no zero cleaning or split
bundle = load_dataset("diabetes", 42, "pima_clean")  # extension only
masks = generate_missingness(bundle.test.X, ~bundle.test.natural_missing_mask,
                            mechanism="mcar", rate=.3, seed=0)
imputer = TrainPoolImputer("knn", n_neighbors=5).fit(bundle.train.X, bundle.feature_types)
query_repaired = imputer.transform(masks.X_masked)
```

`DatasetBundle` contains train/val/test DataSplit objects, feature_types, classes,
and metadata. DataSplit contains X, y, natural_missing_mask and row_ids property.
MissingnessResult contains X_masked, natural_missing_mask, synthetic_mask,
combined_missing_mask, metadata. Imputation returns a DataFrame, retaining row IDs,
columns, observed query values, and original units. It does not alter context rows.

## Adapter boundary for Nawshin

The following are proposed signatures, NOT installed TabDPT methods:

```python
context_indices = retrieve_context(X_train, X_query_masked, context_size)
# Integer positions into bundle.train.X: [n_queries, context_size].
# Must use only query values available in X_query_masked.

probabilities = predict_with_context(
    X_train, y_train, X_query, context_indices,
    method, missing_mask, config,
)
# Float array [n_queries, 2]. Adapter exposes explicit probability_classes.
```

1. Retrieve ONCE from the incomplete query, using training-fitted transforms.
2. Cache integer positions plus original IDs:
   `context_row_ids = bundle.train.row_ids[context_indices]`.
3. M1–M4 and paired I1/I2 reuse these IDs. I1/I2 repair only query features; their
   contexts are unchanged. Never rerun retrieval silently after imputation.
4. Pass only incomplete/repaired queries to inference. Held-out labels and saved
   clean query values belong exclusively to evaluation/diagnostics.
5. Model-specific scaling/encoding and unknown-category policy belong to the
   shared adapter and must be fitted on TRAIN only. Imputation's internal distance
   scaling is separate and returns original units. Do not standardize twice.
6. Prefer mask operations before model encoding. If encoding changes the feature
   count, supply an explicit original-feature-to-encoded-column map for M2–M4.
7. Verify M2 budget per query equals count of combined missing columns; M3 exactly
   masks those columns; M4 masks a subset only. Original context NaNs stay missing.
8. Record model NaN handling and post-mask preprocessing audit before interpreting M3.

The integration fixture has 12 training rows, 4 queries and 6 numeric fields. One
query has F2/F4/F6 synthetically missing, a different query has one natural missing
cell, and one training cell is naturally missing. Its fixed context positions are
MOCK fixtures for contract tests, not a retrieval algorithm.

## Result contract

`classification_metrics` requires both canonical `classes` and adapter
`probability_classes`, and rearranges columns explicitly. It rejects logits,
nonfinite probabilities and unknown labels. One-class subsets get null ROC-AUC
and binary balanced accuracy, with a reason; log loss and accuracy remain valid.

Use `make_result_record` and inspect evaluation.PAIR_KEYS for required provenance.
Record data/version/hash, protocol, split IDs hash, mask seed/hash/mechanism/rate,
ordered query/target/class hashes, per-query context IDs hash, context size,
checkpoint and code commits, preprocessing hash and inference-settings hash.
For preprocessing hash, include training schema, fitted transforms, raw source
hash, split hash and categorical policy. Include inference randomness seeds and
ensemble settings in inference_config_hash. Method-specific configuration can be
extra metadata; compare different configurations in separate paired_deltas calls.

`paired_deltas` requires identical condition coverage and contexts for each method,
rejects duplicates, excludes M0, retains failures. Deltas are method minus M1;
positive is better for AUC/accuracy, negative is better for log loss.
`aggregate_seeds` aggregates mask seeds ONLY, reports sample SD and valid/failure
counts, and never conflates split seeds. Realized mask rates can vary across seeds;
the requested rate is the grouping key. Identical mask seeds are repeated missingness
trials, not independently resampled datasets.

## Merge procedure

1. The shared repo and initial interfaces already exist; start from current main.
2. Each person uses a separate clone; never share one mutable checkout on Palomino.
3. Ashna: branch `feat/data-imputation`; Nawshin: `feat/tabdpt-inference`.
4. Ashna adds her owned modules/tests from this starter. Do not replace shared
   files over another branch; review their differences first.
5. Run CPU tests and offline smoke before merging. Then run one real Pima inference
   smoke test with Nawshin's adapter. Native parity and alignment tests remain hers.
6. Keep larger scope choice open until that merge, as agreed in the handoff.
