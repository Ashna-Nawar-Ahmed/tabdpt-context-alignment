# TabDPT context alignment — Ashna's starter

Data, synthetic missingness, train-only imputation and evaluation for the approved
Track 2 course project. Read **docs/interfaces.md first** with Nawshin. The model
adapter, retrieval, alignment and paper reproduction are intentionally not
implemented here. All offline smoke predictions are explicitly dummy outputs.

## 1. Setup on Palomino (CPU only)

Log into Zeus and then Palomino using your existing SSH setup. In the extracted
`tabdpt-context-alignment` folder, check your Python first:

```bash
python3 --version
```

Use an available Python 3.11+ interpreter. The code was tested with Python 3.12.14.
If `python3` is older, use your department's supported Python/module environment;
do not replace system Python. When `python3` points to a suitable interpreter:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python scripts/smoke_data_pipeline.py
```

Tests and the smoke script are offline and need no CUDA, torch or GPU. Package
installation needs access to the package index. No TACC queue settings are assumed.
Follow department CPU usage rules; the tests are small. GPU access is for later
model integration, not this setup.

## 2. First real-data audit

```bash
python scripts/prepare_data.py --dataset diabetes
```

This downloads fixed OpenML ID 37, applies `pima_clean`, makes the seeded extension
splits, creates 30% constrained MCAR, and checks I1/I2. It saves split membership,
source/version hashes, zero counts and masks under results/data_audit. It does not
run TabDPT. Repeat with `--dataset credit-g` or `--dataset qsar-biodegradation`
after the first audit succeeds. No need for a parameter sweep yet.

To demand a specific returned OpenML version, add `--expected-version VERSION`
using the version in the first reviewed manifest. Dataset IDs already identify
specific OpenML uploads; this guard detects mismatched metadata.

## 3. Use from Python

```python
from tabdpt_ext.data import load_dataset
from tabdpt_ext.missingness import generate_missingness
from tabdpt_ext.imputation import TrainPoolImputer

data = load_dataset("diabetes", split_seed=42, preprocessing_policy="pima_clean")
missing = generate_missingness(data.test.X, ~data.test.natural_missing_mask,
                              mechanism="mcar", rate=0.3, seed=0)
i1 = TrainPoolImputer("median_mode").fit(data.train.X, data.feature_types)
i2 = TrainPoolImputer("knn", n_neighbors=5).fit(data.train.X, data.feature_types)
query_i1 = i1.transform(missing.X_masked)
query_i2 = i2.transform(missing.X_masked)
```

For E1, use `load_raw_dataset("diabetes")` and Nawshin's paper-faithful workflow.
The extension split must not replace the original paper's few-shot protocol.

## 4. Share and integrate

Use a separate clone per person. Commit agreed shared interfaces once on main,
then develop on `feat/data-imputation` and `feat/tabdpt-inference`. Review file
ownership and adapter shapes in docs/interfaces.md. This starter has no Git remote
or `.git` history; do not overwrite an existing checkout wholesale.

For model integration, freeze retrieved context IDs from incomplete queries and
reuse them for M1–M4 and paired I1/I2. The model receives X features only, never
test labels or hidden clean values. Evaluation requires explicit class ordering.

The CPU dependency pins must be reconciled with the paper-compatible TabDPT
environment before integration. Run this test suite again after changing pins.

## 5. Artifacts and plotting

- `save_split_manifest` writes schema, versions, split IDs and preprocessing audit.
- `save_missingness` writes separate masks and ordered IDs to non-pickled NPZ.
- `write_results` writes strict JSONL with provenance and failure records.
- `paired_deltas` checks paired identity; `aggregate_seeds` reports mean/SD/counts.
- Optional plot: `python -m pip install -e '.[plots]'`, then
  `python scripts/smoke_data_pipeline.py --plot` (a MOCK plot only).

Do not commit data, checkpoints, caches or large results. They are ignored.
`configs/base.yaml` documents defaults; it is not yet a run_experiments config
parser. The final report and source zip still require the team's real experiments.

## Validation and limitations

See VALIDATION.md for exactly what ran. No E1 score, model inference, GPU timings,
or alignment improvements have been measured by this starter.

AI assistance: ChatGPT/Codex helped draft and test this starter code and document
implementation decisions. Both authors should review and understand the code;
include actual AI usage in the final report's required disclosure.
