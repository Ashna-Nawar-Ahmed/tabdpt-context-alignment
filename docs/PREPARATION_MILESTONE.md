# Preparation milestone — November 23, 2026

This records the LS6 terminal output Ashna supplied. It is not an independent
rerun, an exported result file, or evidence of model performance. Full history
belongs in `VALIDATION.md`.

| Check | Observed result |
| --- | --- |
| Unit tests on LS6 | 44 passed in 3.881 seconds |
| Dry run | 54 conditions; query split test; model_run=False |
| Real-data preparation | 54 ok, 0 failed |
| Diabetes / Credit-g / QSAR Biodegradation | 18 successful conditions each |

The runner marks a condition successful after both imputers return no missing
values and input artifacts/manifest are written. This confirms filling, not
imputation accuracy. No TabDPT score, alignment benefit, paper reproduction,
inference latency or GPU-memory measurement is established by this milestone.

Commands used with the existing environment active on a compute node:

```bash
python -m unittest discover -s tests -v
python scripts/prepare_grid.py --dry-run
python -u scripts/prepare_grid.py --output results/prepared_grid_v1
```

Evidence locations in Ashna's LS6 checkout:

- Project: `/work/10485/ashna25/ls6/dl-projects/tabdpt-context-alignment`
- Log: `results/setup/preparation-grid.log`
- Summary: `results/prepared_grid_v1/summary.csv`
- Index: `results/prepared_grid_v1/index.json`
- Environment/code snapshot: `results/prepared_grid_v1/run.json`
- Detailed provenance: dataset split manifests and condition manifests.

Another user does not automatically have access to these paths. Regenerate in
your own checkout or arrange a file transfer. Reuse the existing successful grid;
use a different output root for intentional repeats. Source hashes in `run.json`
also identify uncommitted code at execution time; a later commit does not change
that historical record.

The three datasets were in the original proposal. Additional datasets or a second
foundation model remain a scope decision under the professor's feedback.
