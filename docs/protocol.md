# Data and evaluation protocol

## E1 and extension are separate

`load_raw_dataset("diabetes")` preserves all numerical values, including zeros.
It normalizes feature representation, names and IDs only. It does NOT reproduce
the paper's split, few-shot sampling, preprocessing, pseudo-labeling or checkpoint.
Nawshin owns those steps. `prepare_dataset(..., preprocessing_policy="paper_raw")`
raises an error to prevent accidentally running E1 with the extension split.

For E2–E4, `pima_clean` converts zero to NaN in precisely Glucose/plas,
BloodPressure/pres, SkinThickness/skin, Insulin/insu, BMI/mass. Pregnancies/preg
zero remains valid; every other column is unchanged. Unknown or ambiguous column
aliases fail loudly. Existing NaNs remain. The audit counts conversions per column.
Natural masks for the extension include original NaNs AND these zero-coded values.

OpenML data IDs are fixed: Diabetes 37, Credit-g 31, QSAR Biodegradation 1494.
The returned OpenML version is recorded and can be checked with expected_version.
Raw feature+target content is hashed; retain and compare manifests across machines.
No sklearn toy `load_diabetes` is used (that is a different regression dataset).

Extension defaults are stratified 60/20/20 train/validation/test, split seed 42.
These fractions are IMPLEMENTATION DEFAULTS, not claimed requirements from the
proposal or paper. Labels are used only for stratified allocation and scoring;
no labels enter masking or imputation. Splits preserve original row order. All
fitted statistics come from training features. M4 selection will use validation,
never test, and is not implemented in this starter.

## Synthetic missingness

MCAR starts with Bernoulli(rate) draws over observed values. If all a row's
observations are selected, randomly keep one. This makes the final generator
constrained MCAR; the modification and realized rate are recorded.

Shared outage chooses `floor(rate*d + 0.5)` columns, capped implicitly by the
nonempty-query condition. One call is one group of queries. Candidate columns
come from a seeded permutation. Skip columns that erase any row's last observed
feature; continue until the target count or candidates are exhausted. A skipped
column stays visible to the WHOLE group. This preserves shared-column semantics,
but can bias selection toward columns compatible with natural missingness. Record
selected columns, skipped count and realized observed-cell rate. Do not claim
an exact 10% column rate on an eight-feature dataset: one column is 12.5%.

Reject naturally all-missing queries rather than inventing observations or dropping
them silently. Synthetic masks never select already missing cells. Rate zero adds
no synthetic missingness but keeps natural missingness; M1/M3 need not coincide
at zero synthetic rate when natural query missingness remains. Native parity
requires a fixture with no missing query features at all.

Persist masks with save_missingness (.npz; no pickle), including ordered IDs,
columns and natural/synthetic/combined masks. Regeneration requires the same input
order, seed, algorithm and NumPy version. Row order must be preserved on replay.

## I1 and I2

I1: numeric median and categorical mode from training only; lexical tie-break.
I2: per-query distances to training donors using only mutually observed features:
numeric squared difference divided by training population variance, categorical
0/1 mismatch, average across shared features and take square root. No shared
feature gives infinite distance. For each missing field, select up to k=5 closest
donors with that field observed. Uniform numeric mean or categorical mode; stable
distance ties use the pinned training order. Missing features are all repaired
from the ORIGINAL incomplete query, never sequentially using newly imputed values.

If no finite donors exist, use training median/mode. Constant numeric fields use
scale 1. Entirely missing training columns raise an explicit error (no donor or
population statistic exists), rather than being silently dropped or filled with
an invented zero. Document/exclude such a dataset only through an explicit later
decision. Unknown observed categories remain strings, count as a mismatch against
other categories, and require the model adapter's train-fitted unknown handling.

The implementation is a mixed-type kNN baseline, NOT sklearn KNNImputer, missForest
or the exact repair implementation of a related paper. Query rows never donate,
query statistics never affect fit, and no labels or hidden original query values
are accepted by the imputer API. This API cannot stop a caller passing full data
as X_train: integration must pass bundle.train.X only. ID-overlap checks add a guard.

## Evaluation

Binary ROC-AUC is primary; accuracy, balanced accuracy and log loss support it.
Full probability column ordering is explicit. No threshold tuning: argmax,
with exact ties choosing classes[0]. Single-class subsets have undefined AUC and
binary balanced accuracy, recorded as JSON null. Failures and valid counts remain
visible. Mean and sample SD of paired seed differences are descriptive statistics.
Do not treat a null as zero or convert a failure into a successful result.

GPU memory and latency remain null unless measured by the actual adapter. No
GPU work, real TabDPT predictions, E1 reproduction or benefit from alignment is
claimed by passing this starter's tests.
