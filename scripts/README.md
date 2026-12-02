# scripts/

Command-line entry points. Run them from the repository root; each prints its
options with `--help`. Cluster job files are in [tacc/](tacc/README.md).

**Data preparation** (CPU environment)

| Script | Purpose |
| --- | --- |
| `prepare_grid.py` | Build the 54-condition input grid for one split (`--config`, `--output`) |
| `prepare_data.py` | Download one dataset and audit its split and one mask (single-dataset check) |
| `smoke_data_pipeline.py` | Offline plumbing check with fake predictions; not a result |

The M4 feature rankings are built with `python -m tabdpt_ext.feature_ranking --output DIR`.

**TabDPT** (TabDPT environment)

| Script | Purpose |
| --- | --- |
| `run_model_condition.py` | Run one prepared condition through TabDPT for the chosen methods and score it; `--context-size` and `--context-selection native\|random` set the context |
| `run_condition_batch.py` | Run many conditions, resumably; validation and `--final-test` modes |
| `select_m4_fraction.py` | Choose the M4 fraction from validation runs only |
| `reproduce_table2.py` | E1: the paper's Table 2 Diabetes few-shot reproduction |
| `check_smoke_run.py` | Gate for the TACC smoke test against `tacc/reference_condition004.json` |
| `compare_runs.py` | Per-query comparison of two runs of the same condition |
| `analyze_context_size_selection.py` | Compare the context-size and retrieval ablation batches (Diabetes validation) |

**TabPFN-v2** (TabPFN environment)

| Script | Purpose |
| --- | --- |
| `setup_tabpfn.py` | Download and hash-check the pinned checkpoint; write `setup/model.json` |
| `run_tabpfn.py` | Run one stage (smoke, pilot, validation, test) of the TabPFN comparison |
| `check_tabpfn_repeat.py` | Require two validation runs (normal and reversed order) to agree within 1e-4 |
| `check_tabpfn_inputs.py` | Require TabPFN and TabDPT runs to use identical inputs, masks and contexts |
| `check_tabpfn_controls.py` | Shared prediction-comparison helpers used by the two checks above |

Typical commands are in the root [README](../README.md#reproducing-the-experiments).
