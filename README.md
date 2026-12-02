# Query-Conditioned Context Alignment for Robust Tabular Foundation Models

Ashna Nawar Ahmed and Nawshin Tabassum Tanny, Texas State University.
Deep learning course project, Track 2 (replicate a published result, then extend it).

**Question.** A tabular foundation model such as TabDPT predicts a test row
(the *query*) from labeled training rows (the *context*). When the query is
missing some features but the context rows are not, does hiding the same
features in the context help the model? We compare this *context alignment*
with leaving the context unchanged, with random context masking, and with
filling the query's gaps by imputation. The pretrained models stay frozen;
only their inputs change.

**What the code does.**

1. **Replication (E1):** reruns TabDPT's published semi-supervised Diabetes
   result (paper Table 2) with the official model and checkpoint.
2. **Extension:** on three OpenML datasets, hides query values at three rates
   with two mechanisms, then compares seven methods (M0–M4, I1, I2) with
   TabDPT on matched inputs.
3. **Second model:** repeats the shared methods with TabPFN-v2 on the same inputs.
4. **Context ablations:** repeats M1, M3 and M4 on Diabetes validation with
   smaller contexts: the 128 nearest training rows, and a controlled comparison
   of context size (128 vs. 256 rows) and selection (nearest vs. random rows).

**Main result** (held-out ROC-AUC, mean of 18 conditions per dataset; report Table 5):

| Model | Dataset | M1 (context unchanged) | M3 (exact alignment) | M3 − M1 |
| --- | --- | --- | --- | --- |
| TabDPT | Diabetes | 0.7977 | 0.7993 | +0.0017 |
| TabDPT | Credit-g | 0.7527 | 0.7575 | +0.0049 |
| TabDPT | QSAR biodegradation | 0.9111 | 0.9393 | +0.0282 |
| TabPFN-v2 | Diabetes | 0.7912 | 0.7955 | +0.0043 |
| TabPFN-v2 | Credit-g | 0.7348 | 0.7320 | −0.0028 |
| TabPFN-v2 | QSAR biodegradation | 0.9196 | 0.9431 | +0.0235 |

Differences are computed from unrounded values. Alignment helps most on QSAR,
but it is not always better than imputation (on Diabetes, median/mode
imputation reaches 0.8008 with TabDPT). The five-seed E1 reproduction reaches
70.26 ± 3.36% accuracy against the published 72.01% (50 seeds).

## Repository layout

```
README.md                 this file
pyproject.toml            package definition and pinned CPU dependencies
requirements-tabpfn.txt   extra pins for the TabPFN-v2 environment
configs/                  preparation grids for the test and validation splits
src/tabdpt_ext/           library code: data, missingness, imputation, models, metrics
scripts/                  command-line entry points (prepare, run, select, check)
scripts/tacc/             Slurm jobs and helpers for TACC Lonestar6
tests/                    unit tests (run offline, no downloads)
docs/                     methods.md, tabdpt.md, tabpfn.md, tacc.md
```

The `configs/`, `src/tabdpt_ext/`, `scripts/`, `scripts/tacc/` and `tests/` folders
each have a short README. The `docs/` pages explain the design:

- [docs/methods.md](docs/methods.md): datasets, splits, missingness, the seven
  methods, M4 ranking, metrics and leakage rules;
- [docs/tabdpt.md](docs/tabdpt.md): how TabDPT handles missing values and
  context, how our adapter masks context columns, the E1 protocol and the
  context-size and retrieval ablations;
- [docs/tabpfn.md](docs/tabpfn.md): the TabPFN-v2 comparison, its two
  reproducibility corrections, and the runs used in the report;
- [docs/tacc.md](docs/tacc.md): step-by-step cluster runbook for the TabDPT jobs.

## Data and model checkpoints

Nothing large is stored in this repository. Everything is downloaded on first use.

| Item | Source | Notes |
| --- | --- | --- |
| Diabetes (Pima) | [OpenML data ID 37](https://www.openml.org/d/37) | downloaded by `sklearn.fetch_openml` into `data/openml/` |
| Credit-g | [OpenML data ID 31](https://www.openml.org/d/31) | same |
| QSAR biodegradation | [OpenML data ID 1494](https://www.openml.org/d/1494) | same |
| TabDPT v1.1 checkpoint | [Hugging Face `Layer6/TabDPT`](https://huggingface.co/Layer6/TabDPT), file `tabdpt1_1.safetensors`, revision `a5ca6e01c0fa09ec68c73e958e5199d1932abb3a` | about 300 MB; SHA256 `4ec5d9e9…db28c7`; downloaded automatically, or pass `--weights PATH` |
| TabPFN-v2 checkpoint | [Hugging Face `Prior-Labs/TabPFN-v2-clf`](https://huggingface.co/Prior-Labs/TabPFN-v2-clf), file `tabpfn-v2-classifier-v2_default.ckpt`, revision `275f19d2add9c2c0de38f9ebaded3856599fa2e7` | downloaded and hash-checked by `scripts/setup_tabpfn.py` |

Generated files (prepared inputs, predictions, metrics, logs) go to `results/`
or another directory outside Git; `.gitignore` excludes `data/`, `results/` and
checkpoint files.

## Setup

The project uses three Python environments because the two models need
different packages. Python 3.12 was used for all runs.

**1. CPU environment** (data preparation, imputation, feature ranking, tests):

```bash
git clone https://github.com/Ashna-Nawar-Ahmed/tabdpt-context-alignment.git
cd tabdpt-context-alignment
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install -e .             # numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0
```

**2. TabDPT environment** (GPU recommended; keep it separate from the CPU one):

```bash
python3 -m venv .venv-tabdpt
source .venv-tabdpt/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128   # pick the wheel for your CUDA
python -m pip install "tabdpt==1.1.14" "numpy==2.3.5" "pandas==2.2.3" "scikit-learn==1.8.0"
python -m pip install --no-deps -e .
```

**3. TabPFN-v2 environment:**

```bash
python3 -m venv .venv-tabpfn
source .venv-tabpfn/bin/activate
python -m pip install 'torch==2.11.0' --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-tabpfn.txt
python -m pip install --no-deps -e .
TABPFN_DISABLE_TELEMETRY=1 python scripts/setup_tabpfn.py --store tabpfn_store
```

On TACC, `scripts/tacc/setup_model_env.sh` builds the TabDPT environment and
downloads the checkpoint ([docs/tacc.md](docs/tacc.md)); the TabPFN steps are
in [docs/tabpfn.md](docs/tabpfn.md#6-setup).

## Quick check (CPU only, a few minutes)

```bash
python -m unittest discover -s tests -v
python scripts/smoke_data_pipeline.py
```

In the CPU environment, 132 of 158 tests run and pass; the 26 TabDPT model tests
are skipped because `torch`/`tabdpt` are not installed. In the TabDPT
environment the model tests also run, using a tiny random-weight model, so no
download is needed (set `TABDPT_CHECKPOINT=/path/to/tabdpt1_1.safetensors` to
add the real-checkpoint parity test). `smoke_data_pipeline.py` checks the data
plumbing with fake predictions; its numbers are not results. The same two
commands run in GitHub Actions on every push.

## Reproducing the experiments

Run all commands from the repository root. Model runs refuse to write into a
non-empty output directory, and test-split runs require an explicit
`--final-test` flag, so a test score cannot be produced by accident. Use a Git
clone rather than a ZIP copy: the runners record the commit, and the TabPFN
runner refuses to start without one.

### Step 1. Prepare inputs (CPU environment)

```bash
python scripts/prepare_grid.py --dry-run                                   # prints the 54 planned conditions
python -u scripts/prepare_grid.py --output results/prepared_grid_v1        # test split
python -u scripts/prepare_grid.py --config configs/preparation_validation.json \
    --output results/prepared_validation_v1                                # validation split
python -m tabdpt_ext.feature_ranking --output results/m4_rankings_v1       # M4 feature rankings
```

Each grid has 3 datasets × 2 mechanisms × 3 rates × 3 mask seeds = 54
conditions. The outputs hold the incomplete queries, both imputed versions,
the masks and hashed manifests (see [docs/methods.md](docs/methods.md#8-prepared-input-files)).

### Step 2. TabDPT extension (TabDPT environment)

One condition, all methods except M4, first 40 queries (a quick check):

```bash
python scripts/run_model_condition.py --prepared results/prepared_validation_v1 \
    --condition 004_diabetes_8e48ef3914d6 --methods M0,M1,M2,M3,I1,I2 \
    --max-queries 40 --no-flash --output results/model_runs/demo
```

Full experiment for one dataset (repeat with `credit-g` and `qsar-biodegradation`):

```bash
# validation: 18 conditions, M4 at three fractions
python scripts/run_condition_batch.py --prepared results/prepared_validation_v1 \
    --datasets diabetes --split val --expect 18 --runs results/model_runs/val_diabetes \
    --m4-ranking results/m4_rankings_v1/diabetes.json \
    --m4-fractions 0.25,0.5,0.75 --m4-strategies importance,random -- --no-flash

# choose the M4 fraction from validation records only
python scripts/select_m4_fraction.py --runs results/model_runs/val_diabetes \
    --output results/model_runs/val_diabetes_m4_selection.json

# held-out test: 18 conditions, M4 fixed by the selection file
python scripts/run_condition_batch.py --prepared results/prepared_grid_v1 \
    --datasets diabetes --split test --expect 18 --runs results/model_runs/test_diabetes \
    --final-test --selection results/model_runs/val_diabetes_m4_selection.json \
    --reference-batch results/model_runs/val_diabetes \
    --m4-ranking results/m4_rankings_v1/diabetes.json -- --no-flash
```

Arguments after `--` go to `run_model_condition.py` (for example `--weights PATH`
or `--device cuda`). Batches are resumable with `--resume`. On TACC the same
steps run through `scripts/tacc/submit.sh` ([docs/tacc.md](docs/tacc.md)).

### Step 3. Paper reproduction, E1 (TabDPT environment)

```bash
python scripts/reproduce_table2.py --output results/e1_table2/seeds0-4 --device cuda
```

E1 uses raw OpenML Diabetes, the paper's 10-shot self-training protocol and its
own 80/20 splits; it does not use the extension's data. Its deviations from the
paper are listed in the script and in [docs/tabdpt.md](docs/tabdpt.md#9-paper-reproduction-e1).

### Step 4. Context-size and retrieval ablations (TabDPT environment)

Diabetes validation only, with M1, M3 and M4. Each setting is one batch with a
smaller context; for example, the 256 nearest rows (TabDPT's own retrieval) and
128 random rows (seed 0):

```bash
M4="--m4-ranking results/m4_rankings_v1/diabetes.json --m4-fractions 0.25,0.5,0.75 --m4-strategies importance,random"
python scripts/run_condition_batch.py --prepared results/prepared_validation_v1 --datasets diabetes \
    --split val --expect 18 --methods M1,M3,M4 $M4 --runs results/model_runs/ablation_diabetes_val_faiss256_v1 \
    -- --context-size 256 --no-flash
python scripts/run_condition_batch.py --prepared results/prepared_validation_v1 --datasets diabetes \
    --split val --expect 18 --methods M1,M3,M4 $M4 --runs results/model_runs/ablation_diabetes_val_random128_seed0_v1 \
    -- --context-size 128 --context-selection random --context-seed 0 --no-flash
```

Random selection draws k training rows for each query, seeded by the context
seed and the query ID. It is reproducible, and for the same seed the 128-row
context is part of the 256-row context.
`scripts/analyze_context_size_selection.py RESULTS_ROOT` then compares full
context, FAISS-128/256 and random-128/256 (three seeds) and separates the
effect of size from the effect of selection. It expects the batch directory
names used on TACC, listed with the job commands in
[docs/tabdpt.md](docs/tabdpt.md#10-context-size-and-retrieval-ablations) and
[docs/tacc.md](docs/tacc.md#6-context-size-and-retrieval-ablations).

### Step 5. TabPFN-v2 comparison (TabPFN environment, CUDA)

```bash
CKPT=$(python -c "import json; print(json.load(open('tabpfn_store/setup/model.json'))['checkpoint_path'])")
python scripts/run_tabpfn.py --dataset diabetes --stage smoke --prepared results/prepared_validation_v1 \
    --checkpoint "$CKPT" --output results/tabpfn/diabetes/smoke
```

Later stages (validation, reversed-order validation repeat, test) take
`--prerequisite` pointing at the previous stage's `COMPLETE.json`. The job
scripts `scripts/tacc/tabpfn_repro.slurm` (Diabetes) and
`scripts/tacc/tabpfn_multidata.slurm` (Credit-g, QSAR) run the whole chain with
all checks; see [docs/tabpfn.md](docs/tabpfn.md).

## Where each reported result comes from

| Report item | Produced by | Output used |
| --- | --- | --- |
| Table 3 (E1) | `reproduce_table2.py` | `run.json`, `per_seed.jsonl` |
| Table 4 (M4 validation choice) | validation batch + `select_m4_fraction.py` | `*_m4_selection.json` |
| Tables 5–7, Figures 1–2: TabDPT values | test batch (`run_condition_batch.py --final-test`) | per-condition `summary.csv`, `paired.csv` |
| Tables 5–7, Figures 1–2: TabPFN-v2 values | `run_tabpfn.py --stage test` | `metrics.csv`, `paired.csv`, `paired_summary.csv` |
| Table 8 (full vs. FAISS-128 context) | validation batches with `--context-size 128` (M1/M3 and M4) | per-condition `summary.csv`, `results.jsonl` |
| Table 9 (inference cost) | the test runs above | `latency_seconds`, `peak_gpu_memory_bytes` in `results.jsonl` |
| Controlled context size vs. selection (supplementary) | random-128/256 and FAISS-256 batches + `analyze_context_size_selection.py` | `ablation_diabetes_context_selection_comparison.csv` |

The report's tables and figures were assembled from these files. Result files
are not committed. All reported runs used TACC Lonestar6 with NVIDIA A100 GPUs.
The TabPFN-v2 datasets were run at different commits as two numerical
corrections were added; [docs/tabpfn.md](docs/tabpfn.md#8-runs-used-in-the-report)
lists the commit of each run.

## Code map

| Module (`src/tabdpt_ext/`) | Purpose |
| --- | --- |
| `contracts.py` | Data structures and input validation shared by all modules |
| `data.py` | OpenML loading by fixed ID, Diabetes zero policy, stratified 60/20/20 splits |
| `missingness.py` | Synthetic query masks (constrained MCAR, shared-column outage) |
| `imputation.py` | Training-only median/mode (I1) and mixed-type kNN (I2) repair |
| `preparation.py` | Builds and saves the 54-condition input grids with hashes |
| `feature_ranking.py` | Training-only permutation importance and M4 column selection |
| `backbone.py` | Adapter around the official TabDPT v1.1 classifier: fixed per-query contexts and native-value context masks |
| `retrieval.py` | TabDPT's own context retrieval from the incomplete query; frozen row IDs |
| `alignment.py` | Context-column masks for M0–M4, I1, I2 |
| `evaluation.py` | Metrics, explicit class order, paired differences, seed summaries |
| `tabpfn_adapter.py` | TabPFN-v2 comparison through its public fit/predict interface |
| `svd_reproducibility.py`, `query_reproducibility.py` | The two TabPFN reproducibility corrections |
| `fixtures.py` | Small synthetic example used by tests |

The scripts are listed in [scripts/README.md](scripts/README.md).

## References

- J. Ma et al. "TabDPT: Scaling Tabular Foundation Models on Real Data." NeurIPS 2025.
  Code: <https://github.com/layer6ai-labs/TabDPT-inference>.
- N. Hollmann et al. "Accurate predictions on small data with a tabular foundation model."
  Nature, 2025. Package: <https://pypi.org/project/tabpfn/>.

ChatGPT and Claude assisted with code, tests, debugging and documentation. The
authors reviewed the code and all experimental results.
