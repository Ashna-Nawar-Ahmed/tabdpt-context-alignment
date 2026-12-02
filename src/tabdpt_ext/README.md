# src/tabdpt_ext/

The project's Python package, installed with `pip install -e .`. Modules are
listed in the order data flows through them. The design is explained in
[docs/methods.md](../../docs/methods.md); model details are in
[docs/tabdpt.md](../../docs/tabdpt.md) and [docs/tabpfn.md](../../docs/tabpfn.md).

| Module | Purpose | Needs |
| --- | --- | --- |
| `contracts.py` | Shared data structures and validation | CPU env |
| `data.py` | OpenML loading by ID, Diabetes zero policy, stratified splits | CPU env |
| `missingness.py` | Synthetic query masks (natural, synthetic, combined) | CPU env |
| `imputation.py` | I1 median/mode and I2 mixed-type kNN repair, fitted on training rows | CPU env |
| `preparation.py` | Build, hash and load the prepared input grids | CPU env |
| `feature_ranking.py` | M4 permutation-importance ranking and partial-mask selection | CPU env |
| `evaluation.py` | Metrics, paired differences against M1, mask-seed summaries | CPU env |
| `backbone.py` | TabDPT v1.1 adapter: fixed per-query contexts, native-value context masks | TabDPT env |
| `retrieval.py` | TabDPT's native context retrieval from the incomplete query; random-row control for the ablation | TabDPT env |
| `alignment.py` | Context-column masks for M0–M4, I1, I2 and fixed-context prediction | TabDPT env |
| `tabpfn_adapter.py` | TabPFN-v2 comparison (M0–M3, I1, I2) | TabPFN env |
| `svd_reproducibility.py` | Seeds TabPFN's inner SVD solver (reproducibility fix 1) | TabPFN env |
| `query_reproducibility.py` | Row-wise TabPFN query preprocessing (reproducibility fix 2) | TabPFN env |
| `fixtures.py` | Small synthetic dataset for tests | CPU env |

Conventions used throughout: features are DataFrames indexed by source row ID
with columns in their original order; masks are boolean `[rows, features]`
with True meaning missing; `classes[1]` is the positive class for ROC-AUC.
