# Experimental protocol

This page defines the data, missingness, methods and metrics used by the
extension experiments. The TabDPT- and TabPFN-specific details are in
[tabdpt.md](tabdpt.md) and [tabpfn.md](tabpfn.md).

## 1. The question

A pretrained tabular model predicts a query row from labeled training rows
(the *context*). When the query is missing some features but the context rows
have them, the model sees information in the context that the query cannot
provide. We ask whether hiding those same features in the context (*alignment*)
improves predictions, and how this compares with filling the query's gaps
(*imputation*). The pretrained model is never trained or fine-tuned; only its
inference inputs change.

## 2. Datasets and splits

| Dataset | OpenML ID | Rows | Features | Train | Val | Test | Feature types |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Diabetes (Pima) | 37 | 768 | 8 | 460 | 154 | 154 | numeric |
| Credit-g | 31 | 1000 | 20 | 600 | 200 | 200 | mixed |
| QSAR biodegradation | 1494 | 1055 | 41 | 633 | 211 | 211 | numeric |

- Data are downloaded by fixed OpenML data ID (`src/tabdpt_ext/data.py`). The
  returned OpenML version and a content hash are recorded.
- Each dataset is split once into stratified 60/20/20 train/validation/test
  sets with split seed 42. Row order and stable source row IDs
  (`openml:<id>:<row>`) are preserved, so we can check that rows never cross splits.
- The training split is the only source of context rows, imputation donors and
  fitted statistics. Validation is used to choose the M4 fraction. Test is used
  once, for the final comparison.
- **Diabetes zeros.** In the extension, a zero in glucose, blood pressure, skin
  thickness, insulin or BMI is treated as a missing measurement (5, 35, 227,
  374 and 11 cells). A zero pregnancy count stays valid. This is the
  `pima_clean` policy. The paper reproduction (E1) does **not** use it; it uses
  the raw values (see [tabdpt.md](tabdpt.md#9-paper-reproduction-e1)).

## 3. Simulated query missingness

`src/tabdpt_ext/missingness.py` hides observed query values and keeps three
boolean masks (True = missing):

- `natural`: values already missing in the data;
- `synthetic`: values we hid;
- `combined`: their union. Alignment uses this mask, taken before any imputation.

Two mechanisms are used:

- **Constrained MCAR (random cells).** Each observed cell is hidden with
  probability equal to the rate. If this would hide every observed value in a
  query, one value is kept at random, so no query becomes empty.
- **Shared-column outage.** The same `floor(rate * d + 0.5)` columns are hidden
  for every query in the condition, as if one measurement source failed. A
  column that would empty some query is skipped.

Because of rounding, the safeguards and natural missingness, the realized rate
can differ from the requested rate (for example, a 30% outage on Diabetes's
eight features hides two columns). Realized rates, selected columns and
safeguard counts are saved with every condition.

**Grid.** 2 mechanisms × 3 rates (10%, 30%, 50%) × 3 mask seeds (0, 1, 2) =
18 conditions per dataset and split. The validation and test grids are
prepared separately (`configs/preparation_validation.json`,
`configs/preparation_grid.json`), giving 54 conditions each. Mask seeds vary
the missingness on one fixed split; they are not independent data samples.

## 4. Methods

For every condition, context rows are retrieved **once** from the incomplete
query. Their row IDs are then frozen for M1–M4, I1 and I2, so differences come
from the treatment and not from different reference examples. With the default
context size (2048), which exceeds every training split here, each query uses
all training rows. Validation-only ablations on Diabetes use smaller contexts
([tabdpt.md](tabdpt.md#10-context-size-and-retrieval-ablations)).

| Method | Query given to the model | Context columns hidden |
| --- | --- | --- |
| M0 | reference query: natural gaps only, no synthetic gaps | none (separate retrieval) |
| M1 | incomplete query | none (model's native missing-value handling) |
| M2 | incomplete query | as many random columns as the query is missing, chosen from all features |
| M3 | incomplete query | exactly the query's missing columns (`combined` mask) |
| M4 | incomplete query | a fraction of the query's missing columns (see section 5) |
| I1 | query repaired by training median/mode | none |
| I2 | query repaired by training kNN | none |

- **M0** is a reference, not an upper bound: natural gaps remain.
- **M2** is the equal-budget control. It removes the same amount of context
  information as M3, but without matching it to the query; the chosen columns
  may be observed in the query. The draw is seeded per row ID (seed 0), so it
  does not depend on query order or batching.
- **M3** is exact alignment. In TabDPT, a context column hidden in every row
  carries no information, so M3 acts as per-query feature suppression rather
  than value reconstruction ([tabdpt.md](tabdpt.md#6-what-the-adapter-does)).
  TabPFN-v2 receives the hidden cells as NaN and applies its own missing-value
  encoding, so there M3 is not exactly column deletion
  ([tabpfn.md](tabpfn.md#2-how-alignment-is-applied)).
- **I1** fills numeric gaps with the training median and categorical gaps with
  the training mode (ties broken alphabetically).
- **I2** is a mixed-type kNN repair written for this project (not sklearn's
  `KNNImputer` or missForest). The distance between the query and a training
  row uses only features observed in both: numeric differences are divided by
  the training standard deviation, categorical mismatches count 1, and the
  root mean square is taken. For each missing field, up to k = 5 nearest
  training rows that have that field are averaged (numeric) or voted (mode,
  categorical). All fields use distances from the original incomplete query.
  If no donor exists, I1's value is used.

Imputers fit on training features only, never see labels, and return values
in original units. Query rows never donate values to each other.

## 5. M4: partial alignment

M4 hides only some of the query's missing columns in the context. It tests
whether keeping more context information helps.

- **Number hidden:** `b = floor(f * |U| + 0.5)`, where `|U|` is the number of
  missing columns of the query and `f` the fraction (0.25, 0.5 or 0.75). For
  small `|U|`, different fractions can give the same mask.
- **Which columns (M4-I, importance):** the least important missing columns are
  hidden first, so the most useful ones stay in the context. Ties keep the
  original feature order.
- **Control (M4-R, random):** the same number of missing columns, chosen at
  random with a per-row seed.
- **Feature ranking** (`python -m tabdpt_ext.feature_ranking`): uses only the
  training split. A stratified 80% part fits a random forest (100 trees, max
  depth 6, min leaf 3, seed 42) after median/mode filling and one-hot encoding;
  the remaining 20% measures permutation importance (5 repeats, ROC-AUC) per
  original column. This ranking comes from an auxiliary model; it is not
  TabDPT's own importance.
- **Choosing f** (`scripts/select_m4_fraction.py`): uses validation runs only.
  For each fraction, the ROC-AUC change of M4-I versus M1 is averaged over the
  three mask seeds, then over the six mechanism × rate cells. The fraction with
  the largest mean is chosen (ties: lower log loss). M4-R is reported but never
  selected. The script refuses test records, and the test run reads the frozen
  choice from the selection file.

## 6. Metrics and paired comparison

- **ROC-AUC** is the primary metric. Accuracy, balanced accuracy and log loss
  are reported as complements.
- Class predictions use argmax with no threshold tuning. The probability column
  order is explicit and checked.
- Labels are read only after all methods have predicted.
- **Paired change:** for metric g, method m and condition c,
  `Δ = g(m, c) − g(M1, c)`. Positive is better except for log loss.
  `evaluation.paired_deltas` refuses to pair records whose data, masks,
  contexts, checkpoint or inference settings differ.
- **Summaries:** average the three mask seeds within each mechanism × rate
  cell, then weight the six cells equally. "Wins" count conditions where the
  method's ROC-AUC exceeds M1's. These are descriptive statistics on fixed test
  rows, not significance tests.

## 7. Leakage rules

- Retrieval sees only training features and the incomplete query; never
  labels, hidden values or repaired values.
- Imputers, rankings and scalers are fitted on the training split only.
- Held-out labels and the pre-masking query values are stored separately under
  `evaluation/` and are read only for scoring (and for M0's reference query).
- M4 settings are chosen on validation; each test condition runs once with
  frozen settings.

## 8. Prepared input files

`scripts/prepare_grid.py` writes one output root per split. Every path in a
manifest is relative to that root, and every file is hashed.

| File | Content |
| --- | --- |
| `config.json`, `run.json` | Settings, package versions, code commit, source hashes |
| `index.json`, `summary.csv` | Every condition with status `ok`, `failed` or `pending`, and realized rates |
| `datasets/<name>/split_manifest.json` | Train/val/test row IDs, feature schema, preprocessing policy |
| `datasets/<name>/train_X.json`, `train_y.json` | Training context pool and labels |
| `conditions/<id>/query_masked.json` | Incomplete queries (original units and categories) |
| `conditions/<id>/query_median_mode.json`, `query_knn.json` | I1 and I2 repaired queries |
| `conditions/<id>/masks.npz` | `natural`, `synthetic`, `combined` masks and metadata |
| `conditions/<id>/manifest.json` | File hashes, mask metadata, imputer provenance |
| `evaluation/<name>/query_reference_X.json`, `query_y.json` | Pre-masking queries (M0) and held-out labels (scoring only) |

Use only conditions whose status is `ok`. Feature files are read with
`tabdpt_ext.preparation.load_frame(path)` and masks with
`numpy.load(path, allow_pickle=False)`. Output roots must be new or empty;
nothing is overwritten.

## 9. Data conventions in the code

- Features are a pandas DataFrame indexed by source row ID, with columns in
  the original order. Numeric columns are float with NaN for missing;
  categorical columns hold strings with NaN for missing.
- `feature_types` maps every column to `numeric` or `categorical`.
- Labels are a Series with the same index. `classes` holds the two sorted
  training labels, and `classes[1]` is the positive class for ROC-AUC.
- Mask arrays are boolean `[rows, features]`, with True meaning missing.
- Rows and columns are never reordered without moving every label, mask,
  prediction and ID with them.
