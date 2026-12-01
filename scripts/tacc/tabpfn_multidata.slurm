#!/bin/bash
# Six fixed methods on one dataset; separate output roots allow parallel jobs.
#SBATCH -N 1
#SBATCH -n 1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${WORK:?}" "${SCRATCH:?}" "${SLURM_JOB_ID:?}" "${TABPFN_DATASET:?}"
case "$TABPFN_DATASET" in credit-g|qsar-biodegradation) ;; *) echo "Use credit-g or qsar-biodegradation"; exit 2;; esac
phase="${TABPFN_PHASE:-all}"
case "$phase" in pilot|all) ;; *) echo "TABPFN_PHASE must be pilot or all"; exit 2;; esac
module load python/3.12.11
source "${TABPFN_VENV:-$SCRATCH/python-envs/tabpfn-v2-py312}/bin/activate"
# Override any older editable-install checkout without reinstalling packages.
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$WORK/tabpfn_store/hf_home"
export TABPFN_MODEL_CACHE_DIR="$WORK/tabpfn_store/models"
export TABPFN_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
commit="$(git rev-parse HEAD)"
check_code() {
    test -z "$(git status --porcelain)" || { echo "Checkout changed; stop before next stage"; exit 1; }
    test "$(git rev-parse HEAD)" = "$commit" || { echo "Commit changed; stop"; exit 1; }
    test "${TABPFN_EXPECTED_COMMIT:-$commit}" = "$commit" || { echo "Queued job commit changed; resubmit deliberately"; exit 1; }
}
check_code
prepared_repo="${TABDPT_PREPARED_REPO:-$WORK/dl-projects/tabdpt-context-alignment}"
prepared_val="${TABPFN_PREPARED_VAL:-$prepared_repo/results/prepared_validation_v1}"
prepared_test="${TABPFN_PREPARED_TEST:-$prepared_repo/results/prepared_grid_v1}"
dpt_results="${TABDPT_RESULTS_ROOT:-$WORK/tabdpt_store/results}"
if test "$phase" = all; then
    for split in val test; do
        marker="$dpt_results/${split}_${TABPFN_DATASET}_tacc_v1/BATCH_COMPLETE.json"
        test -f "$marker" || { echo "Missing completed TabDPT baseline: $marker"; exit 1; }
    done
fi
store="$WORK/tabpfn_store"
run="${TABPFN_OUTPUT_ROOT:-$store/results/multidata_${TABPFN_DATASET}_v5}"
mkdir -p "$run/job_${SLURM_JOB_ID}"
python -m pip freeze > "$run/job_${SLURM_JOB_ID}/environment.txt"
printf '%s\n' "$commit" > "$run/job_${SLURM_JOB_ID}/commit.txt"
checkpoint="$(python - "$store/setup/model.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))['checkpoint_path'])
PY
)"
# Verify both input grids before allocating time to inference.
for split in validation test; do
    prepared="$prepared_val"
    test "$split" != test || prepared="$prepared_test"
    python scripts/run_tabpfn.py --dataset "$TABPFN_DATASET" --stage "$split" \
        --prepared "$prepared" --checkpoint "$checkpoint" --output "$run/$split" --dry-run
done
python -m unittest discover -s tests -p 'test_tabpfn*.py' -v
check_code
python -u scripts/run_tabpfn.py --dataset "$TABPFN_DATASET" --stage smoke \
    --prepared "$prepared_val" --checkpoint "$checkpoint" --output "$run/smoke" --device cuda
check_code
python -u scripts/run_tabpfn.py --dataset "$TABPFN_DATASET" --stage pilot \
    --prepared "$prepared_val" --checkpoint "$checkpoint" --output "$run/pilot" --device cuda \
    --prerequisite "$run/smoke/COMPLETE.json"
if test "$phase" = pilot; then
    echo "PILOT COMPLETE: $run/pilot (two full-query validation conditions; not final results)"
    exit 0
fi
check_code
python -u scripts/run_tabpfn.py --dataset "$TABPFN_DATASET" --stage validation \
    --prepared "$prepared_val" --checkpoint "$checkpoint" --output "$run/validation" --device cuda \
    --prerequisite "$run/smoke/COMPLETE.json"
python scripts/check_tabpfn_inputs.py --tabpfn "$run/validation" \
    --tabdpt "$dpt_results/val_${TABPFN_DATASET}_tacc_v1" --output "$run/VALIDATION_INPUTS_MATCH.json"
check_code
python -u scripts/run_tabpfn.py --dataset "$TABPFN_DATASET" --stage validation --reverse-method-order \
    --prepared "$prepared_val" --checkpoint "$checkpoint" --output "$run/validation_repeat" --device cuda \
    --prerequisite "$run/smoke/COMPLETE.json"
python scripts/check_tabpfn_repeat.py --first "$run/validation" --second "$run/validation_repeat" \
    --output "$run/VALIDATION_REPEAT_PASSED.json"
check_code
python -u scripts/run_tabpfn.py --dataset "$TABPFN_DATASET" --stage test \
    --prepared "$prepared_test" --checkpoint "$checkpoint" --output "$run/test" --device cuda \
    --prerequisite "$run/validation_repeat/COMPLETE.json" --repeat-check "$run/VALIDATION_REPEAT_PASSED.json"
python scripts/check_tabpfn_inputs.py --tabpfn "$run/test" \
    --tabdpt "$dpt_results/test_${TABPFN_DATASET}_tacc_v1" --output "$run/TEST_INPUTS_MATCH.json"
echo "TABPFN MULTIDATA COMPLETE: $run"
