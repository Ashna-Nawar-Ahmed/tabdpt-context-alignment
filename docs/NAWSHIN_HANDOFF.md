# Nawshin's integration handoff

> **Historical.** This is Ashna's handoff to Nawshin from before the model side
> existed. The adapter, retrieval, M0–M4 and the TACC workflow are now
> implemented. For the current state and next steps, see
> [Nawshin's final handoff](NAWSHIN_FINAL_HANDOFF.md).

## What you receive

Ashna's package supplies the data, missing-value simulation, query imputation,
evaluation utilities and prepared-input format. It does not supply a TabDPT
implementation or pretend that the paper has been reproduced. You can consume
its Python functions directly or its saved JSON/NPZ files. Both routes describe
the same pre-encoding features and masks.

Start from current `main` in your own clone and use your own model branch. The
README gives installation instructions. Run the offline tests first; no GPU or
OpenML access is needed for the tests. Do not use Ashna's mutable checkout or
virtual environment as a shared development directory.

## Two ways to obtain inputs

**Regenerate:** run `scripts/prepare_grid.py` using the committed config in your
environment. This requires OpenML access once and CPU time, not Ashna's account.
**Reuse:** obtain the whole `results/prepared_grid_v1` directory from Ashna by an
agreed file transfer. Preserve its relative layout, including `evaluation/`.
No particular transfer service, shared directory or access permission is assumed.

Input features, labels, model checkpoints and large outputs are deliberately not
in Git. Code, config, schema, tests and instructions are in Git. Compare recorded
source, split and mask hashes when independently regenerating inputs. Consult
`run.json` for package versions and code/source identity; do not assume that a
similar filename proves two experimental conditions are identical.

## Load one successful condition

This example uses existing functions and saved files. It loads only inference
inputs, verifies their hashes, and checks alignment of rows and masks. Run from
the repository root after preparing or obtaining the output directory. It does
not retrieve contexts or invoke a model.

```python
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tabdpt_ext.preparation import load_frame

root = Path("results/prepared_grid_v1")
index = json.loads((root / "index.json").read_text())
entry = next(r for r in index["conditions"] if r["status"] == "ok")
manifest = json.loads((root / entry["manifest"]).read_text())
inputs = manifest["inference_inputs"]

def checked_path(key):
    item = inputs[key]
    path = root / item["path"]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != item["sha256"]:
        raise ValueError(f"Artifact hash mismatch: {key}")
    return path

X_train = load_frame(checked_path("train_X"))
label_data = json.loads(checked_path("train_y").read_text())
y_train = pd.Series(label_data["labels"], index=label_data["row_ids"])
X_query = load_frame(checked_path("query_masked"))
X_query_i1 = load_frame(checked_path("query_median_mode"))
X_query_i2 = load_frame(checked_path("query_knn"))
split = json.loads(checked_path("split_manifest").read_text())
feature_types = {c: split["feature_types"][c] for c in X_train.columns}
classes = tuple(manifest["classes"])

with np.load(checked_path("masks"), allow_pickle=False) as saved:
    natural_mask = saved["natural"].copy()
    synthetic_mask = saved["synthetic"].copy()
    alignment_mask = saved["combined"].copy()
    mask_metadata = json.loads(saved["metadata"].item())

assert X_train.index.tolist() == y_train.index.tolist()
assert not set(X_train.index) & set(X_query.index)
assert X_query.columns.tolist() == X_train.columns.tolist()
assert mask_metadata["row_ids"] == X_query.index.tolist()
assert mask_metadata["columns"] == X_query.columns.tolist()
assert np.array_equal(natural_mask | synthetic_mask, alignment_mask)
assert np.array_equal(alignment_mask, X_query.isna().to_numpy())
for repaired in (X_query_i1, X_query_i2):
    assert repaired.index.equals(X_query.index)
    assert repaired.columns.equals(X_query.columns)
    assert not repaired.isna().any().any()

print(entry["condition_id"], X_train.shape, X_query.shape, classes)
```

Numeric features are floats; categorical features are strings; missing values
are NaN. Features retain original units. Row IDs are identifiers, not features.
Masks have shape `[number of queries, number of original features]`; True means
missing. Changing encoding or column count requires an explicit map from each
original feature to its encoded columns before applying context masks.

## Connect your adapter

These are boundaries to implement, not methods supplied by the official model:

- Retrieval: training features + incomplete query features → training-row
  positions for each query. Save both positions and original training-row IDs.
- Prediction: training features/labels + query features + fixed context positions
  + method + original combined missingness mask → `[number of queries, 2]`
  probabilities with explicit probability-column class names.

See `docs/interfaces.md` for proposed signatures. Adjust glue together if the
official API differs; do not change data semantics to conceal an API mismatch.
If official retrieval cannot be reproduced under missingness without a change,
document the actual policy and its effect rather than calling it unchanged.

For a query missing glucose and insulin:

| Method | Query input | Context feature treatment |
| --- | --- | --- |
| M0 | Before synthetic hiding | Original; separate reference retrieval allowed |
| M1 | Incomplete | Original |
| M2 | Same incomplete query | Random columns, matching that query's missing-column count |
| M3 | Same incomplete query | Hide glucose and insulin in every retrieved context row |
| M4 | Same incomplete query | Hide only a selected subset of missing columns |
| I1 | Median/mode repaired query | Original context |
| I2 | kNN repaired query | Original context |

Retrieve **once from the incomplete query** and freeze context IDs for M1–M4 and
paired I1/I2. Never let repaired values influence retrieval in that comparison.
Context labels never change. Natural context NaNs remain missing. Alignment uses
the saved combined mask even when I1/I2 have filled the query. M0 is a separate
reference and is excluded by the strict paired-delta helper.

The model's native mean/NaN treatment is not yet verified by this package. Audit
the pinned original model code, including scaling, categorical handling,
retrieval and preprocessing order. M3 may effectively suppress features; that is
an interpretation to test and report, not an established new model architecture.

## Labels and evaluation

Do not pass `evaluation_only` artifacts into prediction, imputation, retrieval,
feature encoding or scaling. The reference features may be used in the separate
M0 run; held-out labels are for scoring. Feature rankings may use training labels
under an explicitly documented method; validation scores may choose M4 settings.
Neither process may use final test labels for selection.

After predicting, score using `classification_metrics(y_true, probabilities,
classes=classes, probability_classes=adapter_class_order)`. Probabilities must
follow query order, be finite, lie in [0, 1], and sum to one. Return probabilities,
not logits or hard predicted labels. The helper reorders columns explicitly.
Record the semantic meaning of `classes[1]`, which is the AUC positive class.

For persistent results, use `make_result_record` and the real metadata required
by `evaluation.PAIR_KEYS`: data/source identity, split/mask identity, ordered
query/target/class identity, context IDs, model/checkpoint and code versions,
preprocessing and inference settings. The preparation manifest does not supply
model fields, measured runtime or GPU memory. Do not replace these with mock
values in real experiments. The mock smoke script is an API illustration only.

Save records with `write_results`, compare matched methods using `paired_deltas`,
then summarize mask seeds using `aggregate_seeds`. Positive AUC/accuracy deltas
are better; negative log-loss deltas are better. Missing results and failed runs
must remain visible. Multiple M4 settings require separately identified batches
for paired evaluation so that records do not collide as duplicate method runs.

## First integration milestone

Before a full grid, jointly run a small **validation** condition through the
actual adapter. Do not use final test performance to debug method selection.
Create a copy of the grid config with `query_split: "val"`, one dataset, one
mechanism/rate/seed, and a fresh output directory. Keep the original test config.

Check: row and feature order; finite probabilities and class order; preserved
observed query values; training-only fitted transforms; identical context IDs
across paired methods; correct M2/M3/M4 column masks. Check native parity using
queries with no natural or synthetic missingness. Zero synthetic rate alone is
not enough on cleaned Pima. Credit-g also needs explicit categorical handling.

Start with M1/M3/I1/I2, add M2, then broaden after correctness and timing are
understood. Ashna can own extension execution, scoring and analysis once the
adapter works; confirm that revised ownership together.

## Remaining work and decisions

- Nawshin: pinned model environment/checkpoint, code audit, paper reproduction,
  retrieval, adapter, M0–M4 implementation and model-side tests/timing.
- Ashna: M4 feature-ranking input, validation protocol, extension execution and
  analysis after integration, and preparation-side support for expanded datasets.
- Joint: model/preprocessing compatibility, exact adapter interface, scope
  expansion, conclusions and report/presentation integration.

The original three datasets are not themselves an expansion beyond the proposal.
The professor requested additional datasets or a second foundation model.
Choose an achievable route after the first end-to-end run. A new method, dataset
or package must have a clear purpose; do not add complexity just to increase code.
