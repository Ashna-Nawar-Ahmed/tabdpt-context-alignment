# Credit-g query-preprocessing reproducibility correction

## Evidence

Credit-g's original v4 smoke (commit 055438208ae233635a6ad1f2c8bee37201c4da36,
job 3628131) stopped before validation because M1 batch-versus-single-query
probabilities differed by 0.0002197027, exceeding the fixed 1e-4 tolerance.

Diagnostic job 3628343 used only the first four validation queries. Repeated
batch predictions, reversed query order, and repeated fits agreed. Batch versus
single-query differences remained on CPU, with a different CUDA attention
backend, and with float64 model inference.

The native preprocessing traces identify a changed auxiliary fingerprint for
query openml:31:8 in the third ensemble member (zero-based member 2):
0.8568826883836481 in the batch versus 0.7378617196293896 alone. The rounded
feature-row bytes entering the fingerprint step also differed. All other
observed query/member fingerprints matched. The same change occurred in all
four diagnostic modes. This localizes a real preprocessing inconsistency; the
traces do not identify which earlier floating-point transform first diverged.

TabPFN constructs fingerprints by hashing transformed floating-point rows.
Such a hash can turn a small upstream numerical difference into a different
auxiliary feature. Higher precision in the network cannot restore an already
changed preprocessing feature.

## Correction

`query_reproducibility.py` temporarily wraps the pinned package's ensemble
member `transform_X_test` method. It applies the existing fitted CPU pipeline
to one query at a time, then concatenates its outputs. The network forward pass
remains batched. The wrapper does not alter training preprocessing, refit on
queries, remove fingerprints, change rounding, change weights, alter category
vocabularies, modify missingness masks, or relax tolerances.

The same policy applies to every shared method M0/M1/M2/M3/I1/I2. The existing
training-side SVD RNG correction remains enabled. Model inference stays
float32 with eight estimators, temperature 0.9, random state 0, and serial
preprocessing. A version and native-method source guard rejects unaudited
upstream changes. Installed package files are never edited. The hook is
process-local and restored on exceptions; concurrent preprocessing threads
are not supported.

Single-row query preprocessing defines a canonical execution shape. It can
add CPU preprocessing time, which is included in measured method latency.
It does not turn every query into a separate network forward pass or add
extra context fits beyond the method's existing grouping.

## Run and provenance

The repaired runner identifies itself as `multidata_v5_rowwise_query`, and
SETTINGS records `tabpfn8_native_query_preprocessing_single_row_v1`.
The batch script defaults to a new `multidata_DATASET_v5` output directory.
Never reuse the failed v4 folder or its partial smoke outputs as completed work.

Use an isolated detached worktree while an original job still uses main.
Credit-g must pass the original smoke tolerance, the full validation grid,
reversed-order validation repeat, and matching-input checks before held-out
scores are accepted. No hyperparameter is selected using predictive scores.

The older Diabetes v3 and QSAR v4 outputs retain their own execution policies
and commit provenance. This correction does not retroactively change or
revalidate those results. State the numerical-policy difference in the final
reproducibility notes; do not claim all datasets ran under one implementation.
A uniform-policy replication would require additional runs or explicit
comparison under that policy. Within Credit-g, all methods use the same repaired
policy and the same prepared inputs as the TabDPT comparison.

## Validation of the implementation

Unit tests exercise single-row equivalence, query order, no input mutation,
source guarding, restoration after failure, and use of the context around
adapter fit/predict. A real-checkpoint mixed-data CPU smoke is also recorded
with the delivered addon. These development checks do not replace the actual
Credit-g A100 smoke and validation gates.
