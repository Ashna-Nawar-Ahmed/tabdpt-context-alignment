# TabDPT implementation audit (model side)

Audited by Nawshin's workstream on 2026-11-26. All statements refer to the
installed wheel `tabdpt==1.1.14`, which is byte-identical (ignoring CRLF) to tag
`v1.1.14` of <https://github.com/layer6ai-labs/TabDPT-inference>, commit
`ba2b6ebeafc5bdc542d6083a3d940dca8c07eb64`. Line numbers are from that tag.
Nothing upstream was modified; our code imports it.

## 1. Which version is paper-compatible

| Release | Weights | Default context policy | Notes |
| --- | --- | --- | --- |
| 1.0.0 (Apr 2025) | v1.0 (torch checkpoint) | FAISS retrieval, default context 128 | superseded by 1.1 |
| **1.1.x (Apr 2025 – May 2026)** | `tabdpt1_1.safetensors` | **FAISS kNN retrieval, context 2048** | NeurIPS 2025 era; 1.1.14 is the last 1.1 patch |
| 1.2.0 (Jun 2026) "Turbo" | `tabdpt1_2.safetensors` | `context_reduction="subsample"`, all rows by default | different defaults/API |
| 1.3.x (Sep 2026 –) | `tabdpt1_3.safetensors` | as 1.2 | architecture/recipe tweaks |

Upstream versioning: "minor version = model version, patch = library changes"
(README). The NeurIPS paper (arXiv:2410.18164v3, Sec. 4.2/4.3) describes a
78M-parameter, 16-layer model with retrieval, context 2048 and 8 ensemble
members. `tabdpt1_1.safetensors` has 76,866,827 parameters, 16 layers, width 768,
8 heads, 100 max features, 10 max classes, matching that description. The paper
text does not name a release, so "v1.1 = NeurIPS model" is an inference from
dates, architecture and the retrieval default; v1.2+ changed both weights and
default context policy and is therefore not used.

**Pinned:** `tabdpt==1.1.14`; checkpoint `Layer6/TabDPT` revision
`a5ca6e01c0fa09ec68c73e958e5199d1932abb3a`, file `tabdpt1_1.safetensors`,
SHA256 `4ec5d9e94e2502d21bfcf68b3a9a0b73d5520181f58f57712b1f710efedb28c7`
(equals the Hugging Face LFS hash). `TabDPTBackbone.metadata["checkpoint"]`
records repo, revision, file and SHA256 for every run.

## 2. Environments used

| Environment | Python | Key packages | Purpose |
| --- | --- | --- | --- |
| `envs/cpu` (outside the repo) | 3.12.9 | project pins: numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0 | Ashna's CPU pipeline, preparation, CPU tests |
| `envs/tabdpt` (outside the repo) | 3.12.9 | tabdpt 1.1.14, torch 2.11.0+cu128 (CUDA 12.8), faiss-cpu 1.12.0, safetensors 0.8.0, huggingface_hub 1.33.0, scipy 1.18.1 + the same numpy/pandas/scikit-learn pins | model inference and model tests |

tabdpt's ranges (`numpy<3`, `scikit-learn<2`) accept the project pins, so the
model environment installs them unchanged; `pyproject.toml` was not modified.
Hardware for local runs: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB), Windows 11.

**Windows-specific deviations (local runs only):**
- `use_flash=True` (upstream default on CUDA) forces
  `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` under bf16 autocast
  (`utils.py:flash_context`, line 18). Windows PyTorch wheels ship no flash
  kernel ("No available kernel"), so local runs use `use_flash=False`: fp32
  attention via the default SDPA backend. Same weights and maths, different
  precision; record `use_flash`/`precision` (they are part of
  `inference_config_hash`). Linux/TACC runs can use the upstream default.
- `compile=True` needs Triton (absent on Windows). We default `compile=False`;
  torch.compile does not change the computation.
- Loading a second checkpoint onto a nearly full 6 GB GPU in the same process
  once failed inside `safe_open(..., device="cuda")` ("invalid python storage").
  Freeing the first model (`del`, `torch.cuda.empty_cache()`) avoids it; the
  scripts load one model per process.

The official classification example (`examples/cls_example.py` from upstream
main; API-compatible with 1.1.14) ran successfully on sklearn digits with
`compile=False, use_flash=False` on the local GPU, as an installation check.

## 3. Initialisation parameters (TabDPTClassifier, 1.1.14)

`estimator.py:33` — `inf_batch_size` (512 CUDA / 16 CPU), `normalizer="standard"`,
`missing_indicators=False`, `clip_sigma=4.0`, `feature_reduction="pca"`,
`faiss_metric="l2"`, `device`, `use_flash=True`, `compile=True`,
`model_weight_path`, `verbose`. Prediction (`classifier.py:157`,
`ensemble_predict_proba`): `n_ensembles=8`, `temperature=0.8`,
`context_size=2048`, `permute_classes=True`, `seed`.

Our `BackboneConfig` keeps all upstream defaults except `compile=False` and
`inf_batch_size=64` (batching does not change results), and requires
`missing_indicators=False` (upstream default).

## 4. Preprocessing and missing values

Order of operations (all fitted on training rows only, in `fit`, `estimator.py:152`):

1. (optional, off by default) missing-indicator columns.
2. `SimpleImputer(strategy="mean")` fit on training features (`estimator.py:165`).
   **Every NaN — numeric training cells and query cells alike — is replaced by
   the training column mean.**
3. `StandardScaler` (`estimator.py:168`). A mean-imputed cell therefore becomes
   exactly 0 in this space ("normalized mean").
4. PCA only if features > 100 (`estimator.py:177`); never triggered here
   (8 / 20 / 41 features). The adapter refuses column masks if it would be.

At prediction, `_prepare_prediction` (`estimator.py:202`) applies the same fitted
imputer/scaler to queries (lines 208–210). Inside the model (`model.py:46`),
features are re-normalised per forward pass using **only the context rows**
(`eval_pos`): `clip_outliers` → `normalize_data` → `clip_outliers`
(`model.py:56–58`, `utils.py:48,59`, NaN-aware mean/std with ddof=1), then
`nan_to_num(nan=0)` (`model.py:63`). In the default pipeline no NaN reaches the
model, because step 2 already filled them; `nan_to_num` is a fallback.

Consequences:
- A missing query value is the training mean before the model. With the full
  training pool as context it stays at the context mean; with a retrieved kNN
  context it is re-standardised against the neighbours' mean and so is generally
  not 0 inside the model.
- Natural context missingness is mean-filled once in `fit` and never revisited.
- **Categorical features:** TabDPT accepts only float arrays and has no
  categorical path. Upstream's own dataset loader (`tabdpt_datasets/openml.py`,
  line 137) uses sklearn `OrdinalEncoder` (sorted categories). Our
  `TabularEncoder` does the same, fitted on training rows, one column per
  original feature (so masks map 1:1). A missing categorical cell is NaN and is
  therefore mean-imputed **as an ordinal code** (a fractional code), which is
  TabDPT's native behaviour, not a category. Unseen query categories become NaN
  (same path) and are counted in the retrieval metadata.

## 5. Retrieval and how context enters the Transformer

`classifier.py:73` (`predict_proba`):
- If `context_size >= n_train` (line 93): **no retrieval**. All training rows,
  in training order, form one shared context sequence `[1, n_train + batch, F]`.
  With the default 2048 this applies to all three extension datasets
  (460 / 600 / 633 training rows).
- Otherwise (line 116): for each query batch, `_get_faiss_knn_indices`
  (`estimator.py:193`) runs exact `faiss.IndexFlatL2` (`utils.py:92`) built
  lazily on the imputed+scaled training features. Queries are searched in the
  same space, so **missing query cells are searched as the training mean**
  (0 after scaling) over all features. Retrieval uses features only, never
  labels; the index is rebuilt only by `fit`. The neighbours (sorted by
  distance) become a per-query context `[batch, k, F]`, the query is appended
  as one more row, and both are zero-padded to 100 features (`pad_x`).
- In the model, context rows get `encoder(x) / rms + y_encoder(y)`; queries get
  no label embedding. Attention keys/values come from context rows only
  (`model.py:127`), so queries do not attend to each other, and there are no
  positional embeddings: context order does not matter up to floating point.
- Ensembling (`classifier.py:157`): for each of `n_ensembles` seeds from
  `np.random.SeedSequence(seed)`, a random feature permutation (line 88) and a
  random class-label permutation are applied; logits are un-permuted, averaged,
  divided by the temperature and softmaxed. Retrieval does not depend on the
  ensemble seed, so all members share the same context rows.

**Can arbitrary fixed context indices be passed?** Not through the public API:
`predict_proba` always computes its own indices (or uses all rows).
**Is normalisation/retrieval recomputed after context values change?** The
estimator-level imputer/scaler and FAISS index are fitted once in `fit` and are
not recomputed; the model-internal context normalisation is recomputed on every
forward pass from whatever context rows it receives.

## 6. What the adapter does (`src/tabdpt_ext/`)

- `backbone.TabDPTBackbone` builds the official `TabDPTClassifier` and calls its
  `fit`. `predict_proba_fixed` repeats the retrieval branch of
  `predict_proba`/`ensemble_predict_proba` line for line (`_member`, `_ensemble`)
  but takes per-query training positions as input. It calls the internal
  `_prepare_prediction` and `model` exactly as upstream does; nothing is
  re-implemented inside the network.
- **Parity:** with no mask and upstream's own indices, outputs match upstream:
  kNN branch max |Δp| ≤ 1e-6 in tests and 5.5e-8 on the real Diabetes
  validation condition (154 queries, k=128, real checkpoint, GPU fp32); full
  context branch 7.2e-7 (the adapter gives each query its own copy of all rows
  instead of one shared sequence, so equality is numerical, not bitwise);
  argmax agreement 100%. Tests: `tests/test_backbone.py::NativeParityTests`.
- `retrieval.retrieve_context` returns upstream's policy: all rows when
  `context_size >= n_train` (`native_full_training_context`), else upstream's
  FAISS search on the incomplete query (`native_faiss_l2_knn_mean_imputed_query`).
  It accepts only training features (inside the fitted backbone) and query
  features; no labels, no hidden values and no repaired values. **This is exact
  native retrieval, not an alternative policy.** Positions and row IDs are
  cached (`save_context`/`load_context`) and frozen for M1–M4/I1/I2.
- **Masking stage.** A context-column mask (query i, feature j) replaces feature
  j of every context row of query i, in model space after upstream's imputer and
  scaler, by `scaler.transform(imputer.statistics_)` — the value a missing
  training cell already has (0 for the standard scaler). So a masked context
  cell is treated exactly as TabDPT treats a naturally missing training cell.
  Raw values are never set to zero, the imputer/scaler are not refitted
  (preprocessing is identical across methods; `preprocessing_hash` is shared),
  and labels, row IDs and unmasked cells are untouched
  (`test_masked_context_uses_native_missing_representation`).
- **M3 is feature suppression.** When a column is constant across the whole
  context, `clip_outliers` (cutoff 4·std = 0) clips the query's value to the
  context mean and `normalize_data` maps it to 0; the network then sees 0 for
  that feature in context and query, the same as an unused padded feature. The
  query's own value in that column has no effect
  (`test_fully_masked_context_column_suppresses_the_feature`). M2 does the same
  to random columns, which can include observed query features. M3/M4 should be
  reported as per-query feature removal, not as a new architecture. Passing NaN
  into the model instead (the `nan_to_num` path) would give the same result for
  whole-column masks.

## 7. Method definitions as implemented

| Method | Query input | Context rows | Context columns treated as missing |
| --- | --- | --- | --- |
| M0 | `query_reference_X` (natural NaN kept) | separate retrieval from the reference query | none |
| M1 | `query_masked` | retrieved from `query_masked` | none |
| M2 | `query_masked` | same as M1 | random columns from all features, count = query's missing count (seeded per row ID) |
| M3 | `query_masked` | same as M1 | exactly the query's combined missing columns |
| M4 | `query_masked` | same as M1 | `feature_ranking.select_partial_mask` subset (importance or random control) |
| I1 | `query_median_mode` | same as M1 | none |
| I2 | `query_knn` | same as M1 | none |

The alignment mask is the saved `combined` mask (natural ∪ synthetic, before
imputation). With the default context size every method uses all training rows,
so contexts are trivially identical; with `--context-size` below the pool size,
they are the kNN neighbours of the incomplete query.

## 8. Known limitations

- Local GPU numbers use fp32 attention; Linux runs with flash/bf16 will differ
  slightly. Do not mix them inside one paired comparison (the inference hash
  differs, so `paired_deltas` refuses to pair them).
- The default context size makes retrieval inactive for our datasets; results
  then describe full-context inference. A smaller `--context-size` exercises
  native retrieval and is a separate experimental setting.
- Categorical missing cells are mean-imputed ordinal codes (upstream behaviour).
- Only binary classification with ≤ 100 features is supported by the adapter.

## 9. Paper reproduction (E1) protocol — `scripts/reproduce_table2.py`

Target (published reference, not our result): TabDPT (semi) on Diabetes,
**72.01%** accuracy over 50 seeds, from Table 2 (arXiv:2410.18164v3, Sec. 4.6).
In the same published table, STUNT's reported 72.82% on Diabetes is higher.
The paper says it "adopt[s] the protocol from STUNT with the
10-shot set-up where only 10 labeled rows are provided for each class in each
training table, the rest are masked". Pseudo-labelling: "take the top-1000
points where predicted probability is highest and use them and their predicted
labels – along with the original 10 shots – as context". The STUNT paper
(Nam et al., ICLR 2023) specifies an 80/20 train/test split and min-max scaling
for non-income datasets. Its public repository contains no Diabetes split,
preprocessing or shot-index code. (Its Table 2 caption also says 20 seeds,
which conflicts with the 100 seeds stated elsewhere in that paper.)

Implemented:
- raw OpenML 37 via `load_raw_dataset` (zeros kept, no Pima cleaning);
- non-stratified 80/20 split with `random_state=seed`;
- min-max scaling fitted on train;
- 10 shots per class with the official `few_shot_example.py` sampler;
- upstream `TabDPTSelfTrainingClassifier` algorithm (global top-1000;
  re-implemented because that class targets the v1.3 API);
- official default inference settings;
- the 10-shot-only baseline reported alongside;
- 5 seeds by default (`--seeds 50` for the paper count).

Every unpublished choice is listed in the script's `DEVIATIONS`, which are
also written to `run.json`. Any result is therefore a **partial reproduction
attempt**, not an exact replication.

**Status:** executed on TACC Lonestar6 (A100) with 5 seeds, job 3617351, via
`scripts/tacc/reproduce_table2.slurm`. Outputs stay outside Git. The run is a
partial reproduction attempt (5 of the paper's 50 seeds, plus the deviations above).
