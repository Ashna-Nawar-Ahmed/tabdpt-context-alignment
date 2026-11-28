#!/bin/bash
# Submit from the isolated TabPFN checkout. Never source the TabDPT site.env.
#SBATCH -N 1
#SBATCH -n 1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${WORK:?}" "${SCRATCH:?}" "${SLURM_JOB_ID:?}"
stage="${TABPFN_STAGE:-smoke}"
case "$stage" in smoke|validation|test) ;; *) echo "Unknown stage: $stage"; exit 1;; esac
module load python/3.12.11
source "${TABPFN_VENV:-$SCRATCH/python-envs/tabpfn-v2-py312}/bin/activate"
export HF_HOME="$WORK/tabpfn_store/hf_home"
export TABPFN_MODEL_CACHE_DIR="$WORK/tabpfn_store/models"
export TABPFN_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
original="${TABDPT_PREPARED_REPO:-$WORK/dl-projects/tabdpt-context-alignment}"
store="$WORK/tabpfn_store"
prepared="$original/results/prepared_validation_v1"
out="$store/results/${stage}_diabetes_v1"
prerequisite=()
if [ "$stage" = validation ]; then
    prerequisite=(--prerequisite "$store/results/smoke_diabetes_v1/COMPLETE.json")
elif [ "$stage" = test ]; then
    prepared="$original/results/prepared_grid_v1"
    prerequisite=(--prerequisite "$store/results/validation_diabetes_v1/COMPLETE.json")
fi
checkpoint="$(python - "$store/setup/model.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))['checkpoint_path'])
PY
)"
evidence="$store/results/job_${SLURM_JOB_ID}"
mkdir -p "$evidence"
python -m pip freeze > "$evidence/environment.txt"
module list > "$evidence/modules.txt" 2>&1
git rev-parse HEAD > "$evidence/commit.txt"
hostname > "$evidence/host.txt"
# Only these tests: the TabPFN environment intentionally does not install TabDPT.
python -m unittest discover -s tests -p 'test_tabpfn.py' -v > "$evidence/tests.log" 2>&1
tail -n 5 "$evidence/tests.log"
python -u scripts/run_tabpfn.py --stage "$stage" --prepared "$prepared" \
    --checkpoint "$checkpoint" --output "$out" --device cuda "${prerequisite[@]}"
