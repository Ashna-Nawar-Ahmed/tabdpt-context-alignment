# TabDPT context alignment

**Question:** When a query is missing measurements, does hiding those same
measurements in its labeled reference examples help TabDPT predict more reliably?
We also compare filling the query's gaps using training examples.

This is Ashna Nawar Ahmed and Nawshin Tabassum Tanny's approved Track 2 course
project. TabDPT is pretrained; our extension changes inference inputs rather
than training or fine-tuning the backbone.

## Start here

- **TabPFN on Credit-g and QSAR:** [Three-dataset comparison](docs/tabpfn_multidata.md),
  including categorical handling, matched-input checks and LS6 commands.

- **To continue the experiments:** [Nawshin's final handoff](docs/NAWSHIN_FINAL_HANDOFF.md):
  status, Credit-g/QSAR validation, M4 selection and final test runs.
- **To run jobs on TACC:** [TACC runbook](docs/tacc.md).
- **To understand the model side:** [Implementation audit](docs/implementation_audit.md).
- **To explain the code:** [Methods in plain language](docs/METHODS_EXPLAINED.md).
- **For decisions:** [Protocol](docs/protocol.md), [preparation-grid guide](docs/preparation_grid.md),
  [M4 ranking](docs/m4.md) and [interfaces](docs/interfaces.md).
- **For evidence:** [Preparation milestone](docs/PREPARATION_MILESTONE.md) and
  [validation history](VALIDATION.md).
- **History:** [Ashna's integration handoff to Nawshin](docs/NAWSHIN_HANDOFF.md) and the
  [assistant brief](docs/AI_HANDOFF.md) describe the state before the model side existed.

## Historical checkpoint (November 28, 2026)

This table records the earlier handoff checkpoint, not current experiment
completion. Later runs and the TabPFN extension are documented separately.
Scores and generated result files are not committed.

| Component | Status |
| --- | --- |
| Data loading, splits, Diabetes zero policy, missingness, median/mode and kNN repair, metrics (Ashna) | implemented and tested |
| Preparation grids: 54 test and 54 validation conditions, M4 rankings (Ashna) | prepared on LS6; regenerated on TACC by job 3616601 |
| TabDPT v1.1 adapter, native retrieval, M0–M4/I1/I2, condition and batch runners (Nawshin) | implemented and tested, branch `feat/nawshin-tabdpt-adapter` (PR #5) |
| TACC smoke test, A100 | passed (job 3617253) |
| Diabetes validation batch, 18 conditions, and its M4 selection step | complete (job 3617349) |
| E1 paper reproduction attempt, 5 seeds | complete (job 3617351) |
| Credit-g and QSAR validation batches | not run |
| Final held-out test runs | not run, for any dataset |

The tests cover the checked behaviour, not scientific benefit. Next steps are in
the [final handoff](docs/NAWSHIN_FINAL_HANDOFF.md).

## Methods

Contexts are retrieved once per condition from the **incomplete** query. Their
row IDs are then frozen for every paired method, so differences come from
the treatment rather than from different reference examples.

| Method | Query given to TabDPT | Context columns hidden |
| --- | --- | --- |
| M0 | reference query (natural gaps only) | none; separate retrieval |
| M1 | incomplete query | none |
| M2 | incomplete query | random columns, same count as the query's gaps (budget control) |
| M3 | incomplete query | exactly the query's missing columns |
| M4 | incomplete query | a fraction of those, ranked by feature importance; `random` is the equal-budget control |
| I1 | median/mode-repaired query | none |
| I2 | kNN-repaired query | none |

A hidden context cell gets the value TabDPT itself uses for a missing training
cell, after its own preprocessing. M3 therefore acts as per-query feature
suppression ([audit](docs/implementation_audit.md), sections 4–7). The saved
alignment mask is natural plus synthetic missingness before imputation.

## Installation

You need Git, Python 3.12 (tested with 3.12.9 on Windows and 3.12.11 on LS6),
and internet access for the first downloads. Keep two environments.

**CPU environment** (data preparation and CPU tests; no GPU, CUDA or PyTorch):

```bash
git clone git@github.com:Ashna-Nawar-Ahmed/tabdpt-context-alignment.git
cd tabdpt-context-alignment
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The dependency pins (numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0) are in
`pyproject.toml`.

**Model environment** (TabDPT inference). It accepts the same pins, so
`pyproject.toml` stays unchanged:

```bash
python3.12 -m venv "$SCRATCH/python-envs/tabdpt-model-py312"     # any location outside the repo
source "$SCRATCH/python-envs/tabdpt-model-py312/bin/activate"
pip install torch --index-url https://download.pytorch.org/whl/cu128   # match your CUDA driver
pip install "tabdpt==1.1.14" "numpy==2.3.5" "pandas==2.2.3" "scikit-learn==1.8.0"
pip install --no-deps -e .
```

The model is the official, unmodified `tabdpt==1.1.14`, with checkpoint
`tabdpt1_1.safetensors` (Hugging Face `Layer6/TabDPT` revision `a5ca6e0…`,
SHA256 `4ec5d9e9…db28c7`, about 300 MB). It downloads on first use; set
`HF_HOME` outside the repository, or pass `--weights /path/to/tabdpt1_1.safetensors`.
On TACC, `scripts/tacc/setup_model_env.sh` does all of this and verifies the
checkpoint.

## Testing

```bash
python -m unittest discover -s tests -v
```

- **CPU environment:** 113 tests; 87 pass and the 26 model tests skip by design.
- **Model environment:** all run. Set `TABDPT_TEST_DEVICE=cuda` to test on a GPU.
  The real-checkpoint parity test also needs `TABDPT_CHECKPOINT=/path/to/tabdpt1_1.safetensors`.
- `python scripts/smoke_data_pipeline.py` checks the data plumbing with fake
  predictions. It says nothing about model quality.

## Prepare the inputs

```bash
python scripts/prepare_grid.py --dry-run
python -u scripts/prepare_grid.py --output results/prepared_grid_v1                 # test split
python -u scripts/prepare_grid.py --config configs/preparation_validation.json \
    --output results/prepared_validation_v1                                         # validation split
python -m tabdpt_ext.feature_ranking --output results/m4_rankings_v1                # M4 rankings
```

The grid covers:

- Diabetes (OpenML 37), Credit-g (31) and QSAR Biodegradation (1494);
- random-cell (`mcar`) and shared-column (`shared_columns`) missingness at 10%,
  30% and 50%;
- mask seeds 0, 1 and 2;
- split seed 42, a stratified 60/20/20 split, and kNN k=5.

That gives 3 × 2 × 3 × 3 = **54 conditions per split**. Output roots must be new
or empty. Use only conditions marked `ok` in `index.json`. Ashna's LS6 roots
already exist; do not regenerate over them. Details:
[preparation grid](docs/preparation_grid.md), [M4](docs/m4.md).

## Inference

**One condition.** This example runs every method on Diabetes validation
condition 004, with M4 at three fractions and its random control:

```bash
python scripts/run_model_condition.py \
  --prepared results/prepared_validation_v1 \
  --condition 004_diabetes_8e48ef3914d6 \
  --methods M0,M1,M2,M3,M4,I1,I2 \
  --m4-ranking results/m4_rankings_v1/diabetes.json \
  --m4-fractions 0.25,0.5,0.75 --m4-strategies importance,random \
  --output results/model_runs/diabetes_val_mcar30_s0
```

The runner:

1. verifies every input hash and the row/mask/repair invariants;
2. fits TabDPT on the training rows;
3. retrieves contexts once from the incomplete queries (`contexts/primary.json`;
   M0 gets its own retrieval);
4. predicts every method with those frozen contexts;
5. reads held-out labels only afterwards.

It writes `results.jsonl`, `paired.csv`, `summary.csv`, `predictions/` and
`run.json` (checkpoint, commit, settings, timing, GPU memory). A failed method is
kept as a failed record and the exit code is nonzero.

Options:

- `--max-queries 40` gives a quick check.
- On Windows add `--no-flash`, since there is no flash-attention kernel. All
  batch runs use `--no-flash`; never pair runs with different attention settings.
- A test-split condition is refused without `--final-test`.

**Many conditions, then the M4 choice** (validation only):

```bash
python scripts/run_condition_batch.py --prepared results/prepared_validation_v1 \
  --datasets diabetes --split val --expect 18 --runs results/model_runs/val_diabetes_v1 \
  --m4-ranking results/m4_rankings_v1/diabetes.json \
  --m4-fractions 0.25,0.5,0.75 --m4-strategies importance,random -- --no-flash
python scripts/select_m4_fraction.py --runs results/model_runs/val_diabetes_v1 \
  --output results/model_runs/val_diabetes_v1_m4_selection.json
```

The batch is resumable and never overwrites or reuses partial outputs. The
selection refuses test records. Final test batches take the M4 fraction from the
selection file (`--final-test --selection ... --reference-batch ...`).

**E1, the paper reproduction**, is separate from the extension. It uses raw
OpenML Diabetes, the paper's 10-shot self-training protocol and its own split:

```bash
python scripts/reproduce_table2.py --output results/e1_table2/seeds0-4 --device cuda
```

## TACC workflow

GPU work runs on Lonestar6 through `scripts/tacc/`; [docs/tacc.md](docs/tacc.md)
is the runbook. In order:

1. setup: `inspect_system.sh`, then `site.env` (ignored by Git), then
   `setup_model_env.sh`;
2. `submit.sh smoke`: condition 004 checked against
   `scripts/tacc/reference_condition004.json`;
3. `submit.sh validation DATASET=<name>`, then the M4 selection;
4. `submit.sh test DATASET=<name>`, after the selection is frozen.

`submit.sh e1` is independent of these steps. Every job:

- refuses uncommitted code;
- checks the partition and walltime against the live system;
- records `nvidia-smi`, modules and `pip freeze`;
- never overwrites a completed result.

## Code map

All modules are under `src/tabdpt_ext/`.

| File | Owner | Purpose |
| --- | --- | --- |
| `contracts.py` | shared | Data structures and validation |
| `data.py` | Ashna | Loading, Diabetes policy and deterministic splits |
| `missingness.py` | Ashna | Artificial gaps and separate masks |
| `imputation.py` | Ashna | Training-only median/mode and mixed-type kNN |
| `evaluation.py` | Ashna | Metrics, paired differences and seed summaries |
| `preparation.py` | Ashna | Grid execution and safe feature serialization |
| `feature_ranking.py` | Ashna | M4 importance ranking and partial-mask selection |
| `fixtures.py` | shared | Small synthetic example for tests |
| `backbone.py` | Nawshin | Official TabDPT v1.1 classifier with fixed per-query contexts and native-value context masks |
| `retrieval.py` | Nawshin | Native retrieval from incomplete queries; cached, frozen positions |
| `alignment.py` | Nawshin | M0–M4/I1/I2 context-column masks |

| Script | Purpose |
| --- | --- |
| `scripts/prepare_data.py`, `prepare_grid.py`, `smoke_data_pipeline.py` | Data preparation and plumbing check |
| `scripts/run_model_condition.py` | One prepared condition through TabDPT |
| `scripts/run_condition_batch.py` | Resumable batch over conditions; test-split guards |
| `scripts/select_m4_fraction.py` | M4 fraction from validation records only |
| `scripts/reproduce_table2.py` | E1 paper reproduction attempt |
| `scripts/check_smoke_run.py`, `compare_runs.py` | Smoke gate and run-to-run comparison |
| `scripts/tacc/` | Slurm jobs, submission, setup and inspection |

`configs/base.yaml` is a declarative reference, not a runner config.

## Keep the comparison fair

- Retrieve context rows with the **incomplete query**, then freeze those row IDs
  across M1–M4 and I1/I2.
- I1/I2 change query values; alignment changes context values.
- Held-out labels and hidden true values must not enter prediction, retrieval,
  scaling or imputation.
- Choose M4 settings on validation only. Run each test condition once, with
  frozen settings.
- E1 targets the paper's published 72.01% Diabetes accuracy (a reference, not our
  result) under its own protocol. Do not
  substitute our cleaned data or 60/20/20 split.

## GitHub, submission and AI use

Commit code, configs, tests, documentation and small reviewed evidence tables.
Never commit any of these; they live outside Git or can be recreated:

- predictions, metrics files or M4 selection JSON;
- reproduction outputs;
- prepared features, data caches or checkpoints;
- TACC results or logs.

A collaborator invitation does not give an AI assistant access to the private
repository: use an authorized integration or upload a source ZIP.

The final submission is the report and source in one ZIP, without datasets or
checkpoints. The report is 6–8 pages, excluding the specified supplementary
sections. The presentation is **10–15 minutes**, with both authors presenting
and answering questions.

ChatGPT/Codex assisted with the data package, and Claude Code with the model
side and TACC workflow, including tests and documentation. Both authors must
understand the implementation and record actual AI use in the report.
