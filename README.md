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
branch. Update it when model evidence exists. The initial `docs/decisions.md`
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

`scripts/prepare_grid.py` runs preparation. `tests/` contains the tests.
`configs/base.yaml` is a declarative reference, not an experiment-runner parser.
Proposed model modules are listed in the handoff, not supplied by this package.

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
