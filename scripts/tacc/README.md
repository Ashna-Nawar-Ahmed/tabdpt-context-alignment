# scripts/tacc/

Slurm jobs and helpers used to run the experiments on TACC Lonestar6. The full
runbook is [docs/tacc.md](../../docs/tacc.md) (TabDPT) and
[docs/tabpfn.md](../../docs/tabpfn.md#7-running-on-tacc) (TabPFN-v2).

**TabDPT jobs** are submitted with `bash scripts/tacc/submit.sh <job>`, which
reads `site.env` and checks the partition and walltime first. The two ablation
jobs are submitted with `sbatch` ([docs/tacc.md](../../docs/tacc.md#6-context-size-and-retrieval-ablations)).

| File | Purpose |
| --- | --- |
| `site.env.example` | Template for `site.env` (allocation, partition, paths); `site.env` is not committed |
| `common.sh` | Shared helpers: pinned checkpoint, environment checks, provenance records |
| `inspect_system.sh` | Record allocations, partitions and limits from the live system |
| `setup_model_env.sh` | Build the TabDPT environment, download the checkpoint, cache OpenML data |
| `submit.sh` | Submit `prepare`, `smoke`, `validation`, `test` or `e1` |
| `prepare_inputs.slurm` | Build the validation/test grids and M4 rankings |
| `smoke_condition.slurm` | Smoke test on one condition, checked against `reference_condition004.json` |
| `reference_condition004.json` | Reference hashes and ROC-AUCs for the smoke test |
| `validation_batch.slurm` | 18 validation conditions, then the M4 selection |
| `test_batch.slurm` | 18 test conditions with the frozen M4 selection |
| `reproduce_table2.slurm` | E1 paper reproduction |
| `run_diabetes_m4_k128.slurm` | Ablation: M4 with the 128 nearest rows (Diabetes validation); submit with `sbatch` |
| `run_diabetes_size_selection.slurm` | Ablation: random-128/256 (seeds 0–2) and FAISS-256 as array tasks 0–6; submit with `sbatch --array=0-6` |

**TabPFN-v2 jobs** are submitted directly with `sbatch` and run every stage in order.

| File | Purpose |
| --- | --- |
| `tabpfn_repro.slurm` | Diabetes: smoke, validation, reversed-order repeat, test |
| `tabpfn_multidata.slurm` | Credit-g or QSAR (`TABPFN_DATASET`): adds a pilot stage and input matching against TabDPT |

All jobs refuse uncommitted code and never overwrite completed results.
