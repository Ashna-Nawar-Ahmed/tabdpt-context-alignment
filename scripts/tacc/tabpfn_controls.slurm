#!/bin/bash
# Supplement: M2 and GPU memory, with all original methods retained.
# Submit from the TabPFN checkout; original *_diabetes_v1 results are read-only.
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
new="$store/results/controls_diabetes_v2"
mkdir -p "$new/job_${SLURM_JOB_ID}"
python -m pip freeze > "$new/job_${SLURM_JOB_ID}/environment.txt"
git rev-parse HEAD > "$new/job_${SLURM_JOB_ID}/commit.txt"
checkpoint="$(python - "$store/setup/model.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))['checkpoint_path'])
PY
)"
test -f "$store/results/validation_diabetes_v1/COMPLETE.json"
test -f "$store/results/test_diabetes_v1/COMPLETE.json"
python -m unittest discover -s tests -p 'test_tabpfn*.py' -v
for stage in smoke validation test; do
    prepared="$original/results/prepared_validation_v1"
    prerequisite=()
    if [ "$stage" = validation ]; then
        prerequisite=(--prerequisite "$new/smoke/COMPLETE.json")
    elif [ "$stage" = test ]; then
        prepared="$original/results/prepared_grid_v1"
        prerequisite=(--prerequisite "$new/validation/COMPLETE.json")
    fi
    python -u scripts/run_tabpfn.py --stage "$stage" --prepared "$prepared" \
        --checkpoint "$checkpoint" --output "$new/$stage" --device cuda "${prerequisite[@]}"
    if [ "$stage" != smoke ]; then
        python scripts/check_tabpfn_controls.py \
            --original "$store/results/${stage}_diabetes_v1" \
            --supplement "$new/$stage" --output "$new/${stage}_parity.json"
    fi
done
echo "TABPFN CONTROLS COMPLETE: $new"
