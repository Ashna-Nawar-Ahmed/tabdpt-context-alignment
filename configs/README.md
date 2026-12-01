# configs/

Input-grid settings read by `scripts/prepare_grid.py`.

| File | Query split | Used for |
| --- | --- | --- |
| `preparation_grid.json` | test | final held-out comparison |
| `preparation_validation.json` | validation | M4 fraction choice and pipeline checks |

Both define the same grid: 3 datasets × 2 mechanisms (`mcar`, `shared_columns`)
× 3 rates (0.1, 0.3, 0.5) × 3 mask seeds (0, 1, 2) = 54 conditions, with split
seed 42 and k = 5 neighbours for kNN imputation. Model settings are fixed in
the model code and job scripts, not here.
