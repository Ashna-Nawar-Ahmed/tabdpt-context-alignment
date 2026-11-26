# TabDPT context alignment

**Question:** When a query is missing measurements, does hiding those same
measurements in its labeled reference examples help TabDPT predict more reliably?
We also compare filling the query's gaps using training examples.

This is Ashna Nawar Ahmed and Nawshin Tabassum Tanny's approved Track 2 course
project. TabDPT is pretrained; our extension changes inference inputs rather
than training or fine-tuning the backbone.

## Start here

- **For Nawshin:** [Integration handoff](docs/NAWSHIN_HANDOFF.md), then the
  [exact interfaces](docs/interfaces.md).
- **For ChatGPT or Claude:** [Assistant brief](docs/AI_HANDOFF.md). Supply the
  repository files as well, not just a private GitHub URL.
- **To explain the code:** [Methods in plain language](docs/METHODS_EXPLAINED.md).
- **For decisions:** [Protocol](docs/protocol.md) and
  [preparation-grid guide](docs/preparation_grid.md).
- **For evidence:** [Preparation milestone](docs/PREPARATION_MILESTONE.md) and
  [validation history](VALIDATION.md).

## What is actually working?

At the November 23, 2026 preparation milestone, Ashna ran **44 passing tests**
and prepared **54 real-data conditions on LS6**, with zero failures.
These are prepared inputs, not completed model comparisons.

| Implemented and tested | Still needs model-side work or experimental evidence |
| --- | --- |
| Three dataset loaders, deterministic splits and Diabetes zero policy | Paper-compatible TabDPT/checkpoint integration |
| Reproducible missingness masks | Audit of actual TabDPT missing-value handling |
| Training-only median/mode and kNN query repair | Retrieval and M0–M4 context treatment |
| Metrics, paired comparisons and seed summaries | Real prediction scores, timing and memory |
| Saved input grid with hashes and manifests | Paper reproduction, M4 ranking/validation and scope expansion |

This status describes the delivered data package, not another person's unmerged
branch. Update it when model evidence exists.

**Model-side update (Nawshin, November 26, 2026, branch `feat/nawshin-tabdpt-adapter`):**
the pinned TabDPT v1.1 adapter, native-parity tests, retrieval, M0–M4/I1/I2 and a
condition runner exist and are tested (90 tests). Two real Diabetes validation
conditions have been scored; the paper reproduction and the M4 fraction choice
are still pending. See [VALIDATION.md](VALIDATION.md) and the
[implementation audit](docs/implementation_audit.md). The initial `docs/decisions.md`
records historical startup decisions.

## Set up from a fresh clone

Use your own clone and environment. You need repository access, Git, Python 3.12
(tested on LS6 with 3.12.11), and internet for installation and initial downloads.
Python 3.11+ is declared in the package; other environments still need verification.
CPU preparation needs no GPU, CUDA or PyTorch.

```bash
git clone git@github.com:Ashna-Nawar-Ahmed/tabdpt-context-alignment.git
cd tabdpt-context-alignment
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python scripts/smoke_data_pipeline.py
```

The smoke script uses **fake predictions and example contexts**. Its 9 mock
records and 6 paired comparisons test the plumbing, not model quality.

### LS6

Keep your environment under **your own** scratch directory and source under work.
Use an allocated compute node for tests/processing, following TACC usage rules.
With your checkout as the working directory:

```bash
module load python/3.12.11
python3 -m venv "$SCRATCH/python-envs/tabdpt-data-py312"
source "$SCRATCH/python-envs/tabdpt-data-py312/bin/activate"
python -m pip install -e .
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
```

Create the environment once; subsequently only load the module and activate it.
Ashna's existing environment does not need recreating. Use your own approved
allocation; access to Ashna's allocation is not assumed. No administrator commands
or Palomino access are needed for this package.

CPU dependency pins are in `pyproject.toml`. Compatibility with the original
TabDPT environment has not been established. Inspect the official model
dependencies before combining environments. JSON/NPZ artifacts can be transferred
between environments; rerun tests and record versions after dependency changes.

## Prepare the inputs

For an initial independent audit:

```bash
python scripts/prepare_data.py --dataset diabetes
```

For the full grid:

```bash
python scripts/prepare_grid.py --dry-run
python -u scripts/prepare_grid.py --output results/prepared_grid_v1
```

The executable config is `configs/preparation_grid.json`:

- Diabetes (OpenML 37), Credit-g (31), QSAR Biodegradation (1494).
- Random-cell missingness (`mcar`) and shared-column outages (`shared_columns`).
- Requested rates 10%, 30%, 50%; mask seeds 0, 1, 2.
- Split seed 42; stratified 60/20/20 train/validation/test; kNN k=5.

The 3 × 2 × 3 × 3 = **54 input conditions** each include incomplete queries and
median/mode and kNN repaired versions. The default query split is test.
Preparing test inputs does not select a method. M4 tuning must use a separately
prepared validation grid before final scoring.

The output root must be new or empty. Failures are recorded, later conditions
continue, and the command exits nonzero if any fail. Use only conditions marked
`ok` in `index.json`. See `summary.csv` for a readable overview.

**Ashna has already run the full grid. Do not rerun it for this documentation.**
Nawshin can regenerate it or obtain the existing output directory through an
agreed file transfer. Compare source, split and mask hashes across machines.

## Run TabDPT on a prepared condition

The model side uses the official, unmodified `tabdpt==1.1.14` (the NeurIPS 2025
retrieval model; checkpoint `tabdpt1_1.safetensors`, SHA256 `4ec5d9e9…db28c7`).
See [the implementation audit](docs/implementation_audit.md) for what TabDPT does
with missing values, how contexts enter the model and why M3 acts as feature
suppression.

### Model environment (separate from the CPU environment)

TabDPT needs PyTorch, so it gets its own environment. It accepts the project's
numpy/pandas/scikit-learn pins, so `pyproject.toml` is unchanged.

```bash
python3.12 -m venv "$SCRATCH/python-envs/tabdpt-model-py312"     # any location outside the repo
source "$SCRATCH/python-envs/tabdpt-model-py312/bin/activate"
pip install torch --index-url https://download.pytorch.org/whl/cu128   # match your CUDA driver
pip install "tabdpt==1.1.14" "numpy==2.3.5" "pandas==2.2.3" "scikit-learn==1.8.0"
pip install --no-deps -e .
python -m unittest discover -s tests -v      # model tests run here; they skip in the CPU env
```

The checkpoint (~300 MB) downloads from Hugging Face on first use; set `HF_HOME`
to a scratch directory, or pass `--weights /path/to/tabdpt1_1.safetensors`.
Real-checkpoint parity tests run when `TABDPT_CHECKPOINT` points at that file.
On Windows add `--no-flash` (no flash-attention kernel); on Linux GPUs keep the
upstream default. Do not mix flash and non-flash runs in one paired comparison.

### One complete example

Validation condition Diabetes / MCAR / 30% / mask seed 0, all methods, M4 at
three fractions with its equal-budget random control:

```bash
python scripts/run_model_condition.py \
  --prepared results/prepared_validation_v1 \
  --condition 004_diabetes_8e48ef3914d6 \
  --methods M0,M1,M2,M3,M4,I1,I2 \
  --m4-ranking results/m4_rankings_v1/diabetes.json \
  --m4-fractions 0.25,0.5,0.75 --m4-strategies importance,random \
  --output results/model_runs/diabetes_val_mcar30_s0
```

It verifies every input hash and the handoff's row/mask/repair checks, fits
TabDPT on the training rows, retrieves contexts once from the incomplete
queries (cached in `contexts/primary.json`; M0 gets its own reference
retrieval), predicts each method with those frozen contexts, reads the held-out
labels only afterwards, and writes `results.jsonl` (`make_result_record`),
`paired.csv` (`paired_deltas`, one batch per M4 setting), `summary.csv`,
per-method `predictions/` and `run.json` (checkpoint, commits, settings,
timing, GPU memory). Failed methods stay as failed records and the exit code is
nonzero. Add `--max-queries 40` for a quick smoke test. A test-split condition
is refused unless `--final-test` is given: choose M4 settings on validation first.

Condition IDs come from `index.json` of the prepared root; IDs include a hash of
the condition, so `004_diabetes_8e48ef3914d6` is the same condition wherever the
committed validation config is prepared. `--context-size` defaults to 2048,
which exceeds every training pool here, so TabDPT uses all training rows as
context (its native behaviour); a smaller value enables native kNN retrieval.

After running several validation conditions into one directory, choose the M4
fraction from validation predictions only:

```bash
python scripts/select_m4_fraction.py --runs results/model_runs/val_diabetes_v1 \
  --output results/model_runs/val_diabetes_v1_m4_selection.json
```

The paper reproduction (E1) is separate:
`python scripts/reproduce_table2.py --output results/e1_table2/seeds0-4`.

### On TACC

Long GPU runs (validation batch, E1, final test runs) go through Slurm scripts
in `scripts/tacc/`; [docs/tacc.md](docs/tacc.md) is the runbook. The order is
setup → smoke test against committed reference hashes → validation batch and M4 selection
→ test batch. E1 is independent. `scripts/run_condition_batch.py` runs many
conditions resumably and never overwrites or reuses partial outputs;
`scripts/compare_runs.py` compares two runs of one condition.

## Code map

All modules below are under `src/tabdpt_ext/`.

| File | Purpose |
| --- | --- |
| `contracts.py` | Shared data structures and validation |
| `data.py` | Loading, Diabetes policy and deterministic splits |
| `missingness.py` | Artificial gaps and separate masks |
| `imputation.py` | Training-only median/mode and mixed-type kNN |
| `evaluation.py` | Metrics, paired differences and seed summaries |
| `preparation.py` | Grid execution and safe feature serialization |
| `fixtures.py` | Small synthetic example for integration tests |
| `backbone.py` | Official TabDPT v1.1 classifier with fixed per-query contexts and native-value context masks |
| `retrieval.py` | Native TabDPT context retrieval from incomplete queries; cached, frozen positions |
| `alignment.py` | M0–M4/I1/I2 context-column masks (M4 via `feature_ranking.select_partial_mask`) |

`scripts/prepare_grid.py` runs preparation; `scripts/run_model_condition.py` runs
one prepared condition through TabDPT; `scripts/select_m4_fraction.py` chooses the
M4 fraction from validation runs; `scripts/reproduce_table2.py` is the separate
paper reproduction. `tests/` contains the tests (model tests skip without the
model environment). `configs/base.yaml` is a declarative reference, not an
experiment-runner parser.

## Keep the comparison fair

Retrieve context rows using the **incomplete query**, then freeze those row IDs
across M1–M4 and paired I1/I2. I1/I2 change query values; alignment changes context
values. The saved alignment mask is **natural plus synthetic missingness before
imputation**. Held-out labels and hidden true values must not enter prediction,
retrieval, scaling or imputation.

The paper reproduction is separate: target the reported 72.01% Diabetes accuracy
using the author's verified protocol. Do not substitute our cleaned Diabetes
data or 60/20/20 extension split.

## GitHub, submission and AI use

Commit code, configs, tests, documentation and small reviewed evidence tables.
Keep data caches, prepared features, checkpoints and large outputs out of Git;
they can be recreated using these instructions. A collaborator invitation does
not give an AI assistant private-repository access: use an authorized repository
integration or upload a source ZIP.

Final submission requires report and source in one ZIP, excluding datasets and
checkpoints. The report is 6–8 pages excluding the specified supplementary
sections. The presentation is **10–15 minutes**, with both authors presenting
and answering questions.

ChatGPT/Codex assisted with this data package, tests and documentation. Both
authors must understand the implementation and record actual AI use in the
report. Passing tests demonstrates the checked behavior, not scientific benefit
or a guarantee that every integration decision is correct.
