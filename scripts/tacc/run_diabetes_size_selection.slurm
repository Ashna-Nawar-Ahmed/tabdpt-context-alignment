#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
set -euo pipefail

source "${SLURM_SUBMIT_DIR:?}/scripts/tacc/common.sh"
load_site
cd "$REPO"

require_gpu_partition
activate_env
require_clean_git
verify_env 1

task="${SLURM_ARRAY_TASK_ID:?Submit using --array}"

if (( task < 3 )); then
    k=128
    selection=random
    seed="$task"
    suffix="random128_seed${seed}"

elif (( task < 6 )); then
    k=256
    selection=random
    seed="$((task - 3))"
    suffix="random256_seed${seed}"

elif (( task == 6 )); then
    k=256
    selection=native
    seed=0
    suffix="faiss256"

else
    die "Invalid array task: $task"
fi

runs="$RESULTS_ROOT/ablation_diabetes_val_${suffix}_v1"
ranking="$M4_RANKINGS/diabetes.json"

[ -f "$PREPARED_VAL/index.json" ] \
    || die "Missing validation inputs"

[ -f "$ranking" ] \
    || die "Missing M4 ranking"

write_manifest \
 "$RESULTS_ROOT/ablation_diabetes_size_selection.jobs/${suffix}_${SLURM_JOB_ID}"

flags=()
[ -f "$runs/batch.json" ] && flags+=(--resume)

log "Running: $suffix"

python scripts/run_condition_batch.py \
    --prepared "$PREPARED_VAL" \
    --datasets diabetes \
    --split val \
    --expect 18 \
    --runs "$runs" \
    --methods M1,M3,M4 \
    --m4-ranking "$ranking" \
    --m4-fractions 0.25,0.5,0.75 \
    --m4-strategies importance,random \
    "${flags[@]}" \
    -- \
    --context-size "$k" \
    --context-selection "$selection" \
    --context-seed "$seed" \
    --device cuda \
    --no-flash \
    --weights "$TABDPT_WEIGHTS"

[ -f "$runs/BATCH_COMPLETE.json" ] \
    || die "Batch incomplete: $suffix"

log "Finished: $suffix"
