#!/bin/bash
# Final test-split runs, only after the M4 choice is frozen on validation.
# The M4 fraction comes from the selection file; model settings and ranking must
# match the completed validation batch (checked by run_condition_batch.py).
#   bash scripts/tacc/submit.sh test                    # Diabetes, standard validation paths
#   bash scripts/tacc/submit.sh test DATASET=credit-g
# SELECTION / VAL_RUNS / TEST_RUNS override the default paths below.
#SBATCH -N 1
#SBATCH -n 1
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?}/scripts/tacc/common.sh"
load_site
cd "$REPO"
require_gpu_partition
activate_env
require_clean_git

DATASET="${DATASET:-diabetes}"
EXPECT="${EXPECT:-18}"
VAL_RUNS="${VAL_RUNS:-$RESULTS_ROOT/val_${DATASET}_tacc_v1}"
SELECTION="${SELECTION:-${VAL_RUNS}_m4_selection.json}"
[ -f "$SELECTION" ] || die "no M4 selection at $SELECTION; run the validation batch first"
[ -f "$VAL_RUNS/BATCH_COMPLETE.json" ] || die "validation batch $VAL_RUNS is not complete"
runs="${TEST_RUNS:-$RESULTS_ROOT/test_${DATASET}_tacc_v1}"
verify_env 1
write_manifest "$runs.jobs/job_${SLURM_JOB_ID}"

flags=()
[ -f "$runs/batch.json" ] && flags+=(--resume)
[ "${QUARANTINE_INCOMPLETE:-0}" = 1 ] && flags+=(--quarantine-incomplete)
python scripts/run_condition_batch.py --prepared "$PREPARED_TEST" --datasets "$DATASET" --split test \
    --expect "$EXPECT" --runs "$runs" --final-test --selection "$SELECTION" \
    --reference-batch "$VAL_RUNS" --m4-ranking "$M4_RANKINGS/$DATASET.json" \
    --m4-strategies importance,random "${flags[@]}" \
    -- --device cuda --no-flash --weights "$TABDPT_WEIGHTS"
log "done: $runs"
