#!/bin/bash
# Only for someone without Ashna's LS6 prepared roots: regenerate the prepared
# validation/test inputs and M4 rankings into $TABDPT_STORE/prepared (CPU work;
# reads the OpenML cache filled by setup_model_env.sh). Existing outputs are kept.
#   bash scripts/tacc/submit.sh prepare
#SBATCH -N 1
#SBATCH -n 1
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?}/scripts/tacc/common.sh"
load_site
cd "$REPO"
require_gpu_partition
activate_env
require_clean_git
export OMP_NUM_THREADS=1

write_manifest "$TABDPT_STORE/prepared/job_${SLURM_JOB_ID}"
prepare() {  # config output
    if [ -e "$2" ]; then log "exists, kept: $2"; return; fi
    python -u scripts/prepare_grid.py --config "$1" --output "$2" --cache-dir "$OPENML_CACHE"
}
prepare configs/preparation_validation.json "$PREPARED_VAL"
prepare configs/preparation_grid.json "$PREPARED_TEST"
if [ -e "$M4_RANKINGS" ]; then log "exists, kept: $M4_RANKINGS"
else python -m tabdpt_ext.feature_ranking --output "$M4_RANKINGS"; fi
log "compare with VALIDATION.md: condition 004 mask_hash 3e870ecd..., ranking_hash 0c15eeef..."
python - "$PREPARED_VAL" "$M4_RANKINGS" <<'PY'
import json, sys
from pathlib import Path
idx = json.loads((Path(sys.argv[1]) / "index.json").read_text())
c = next(c for c in idx["conditions"] if c["condition_id"] == "004_diabetes_8e48ef3914d6")
print("004 mask_hash", c["mask_hash"])
print("diabetes ranking_hash", json.loads((Path(sys.argv[2]) / "diabetes.json").read_text())["ranking"]["ranking_hash"])
PY
