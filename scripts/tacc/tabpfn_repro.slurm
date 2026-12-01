#!/bin/bash
# TabPFN-v2 on Diabetes: smoke, validation, reversed-order validation repeat
# and repeat check, then test. Writes controls_diabetes_v3/ under
# $WORK/tabpfn_store/results. No accuracy-based acceptance criterion.
#SBATCH -N 1
#SBATCH -n 1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${WORK:?}" "${SCRATCH:?}" "${SLURM_JOB_ID:?}"
module load python/3.12.11
source "${TABPFN_VENV:-$SCRATCH/python-envs/tabpfn-v2-py312}/bin/activate"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$WORK/tabpfn_store/hf_home"
export TABPFN_MODEL_CACHE_DIR="$WORK/tabpfn_store/models"
export TABPFN_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
test -z "$(git status --porcelain)" || { echo "Commit changes before submitting"; exit 1; }
original="${TABDPT_PREPARED_REPO:-$WORK/dl-projects/tabdpt-context-alignment}"
store="$WORK/tabpfn_store"
new="$store/results/controls_diabetes_v3"
mkdir -p "$new/job_${SLURM_JOB_ID}"
python -m pip freeze > "$new/job_${SLURM_JOB_ID}/environment.txt"
git rev-parse HEAD > "$new/job_${SLURM_JOB_ID}/commit.txt"
checkpoint="$(python - "$store/setup/model.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))['checkpoint_path'])
PY
)"
python -m unittest discover -s tests -p 'test_tabpfn*.py' -v
python -u scripts/run_tabpfn.py --stage smoke \
    --prepared "$original/results/prepared_validation_v1" \
    --checkpoint "$checkpoint" --output "$new/smoke" --device cuda
python -u scripts/run_tabpfn.py --stage validation \
    --prepared "$original/results/prepared_validation_v1" \
    --checkpoint "$checkpoint" --output "$new/validation" --device cuda \
    --prerequisite "$new/smoke/COMPLETE.json"
python -u scripts/run_tabpfn.py --stage validation --reverse-method-order \
    --prepared "$original/results/prepared_validation_v1" \
    --checkpoint "$checkpoint" --output "$new/validation_repeat" --device cuda \
    --prerequisite "$new/smoke/COMPLETE.json"
python scripts/check_tabpfn_repeat.py --first "$new/validation" \
    --second "$new/validation_repeat" --output "$new/VALIDATION_REPEAT_PASSED.json"
# set -e stops here if the repeat check failed. No test is run in that case.
python -u scripts/run_tabpfn.py --stage test \
    --prepared "$original/results/prepared_grid_v1" \
    --checkpoint "$checkpoint" --output "$new/test" --device cuda \
    --prerequisite "$new/validation_repeat/COMPLETE.json"
echo "TABPFN V3 COMPLETE: $new"
