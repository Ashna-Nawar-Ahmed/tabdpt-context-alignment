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

runs="$RESULTS_ROOT/ablation_diabetes_val_k128_m4_optionB"
ranking="$M4_RANKINGS/diabetes.json"

[ -f "$PREPARED_VAL/index.json" ] || die "Missing prepared validation data"
[ -f "$ranking" ] || die "Missing training-only M4 ranking"

write_manifest "$RESULTS_ROOT/ablation_diabetes_val_k128_m4_optionB.jobs/job_${SLURM_JOB_ID}"

flags=()
[ -f "$runs/batch.json" ] && flags+=(--resume)

python scripts/run_condition_batch.py \
  --prepared "$PREPARED_VAL" \
  --datasets diabetes \
  --split val \
  --expect 18 \
  --runs "$runs" \
  --methods M4 \
  --m4-ranking "$ranking" \
  --m4-fractions 0.25,0.5,0.75 \
  --m4-strategies importance,random \
  "${flags[@]}" \
  -- --context-size 128 --device cuda --no-flash --weights "$TABDPT_WEIGHTS"

[ -f "$runs/BATCH_COMPLETE.json" ] || die "Batch incomplete"

log "Finished: $runs"
