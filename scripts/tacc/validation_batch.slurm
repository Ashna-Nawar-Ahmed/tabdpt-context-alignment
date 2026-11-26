#!/bin/bash
# All validation conditions of one dataset (default Diabetes, 18) with every
# method and M4 at three fractions x {importance, random}; then the validation-only
# M4 selection. Resumable: resubmitting continues the same batch directory.
#   bash scripts/tacc/submit.sh validation [--after SMOKE_JOB_ID]
#   bash scripts/tacc/submit.sh validation QUARANTINE_INCOMPLETE=1   # after a crash, see docs/tacc.md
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
M4_FRACTIONS="${M4_FRACTIONS:-0.25,0.5,0.75}"
runs="${VAL_RUNS:-$RESULTS_ROOT/val_${DATASET}_tacc_v1}"
selection="${runs}_m4_selection.json"
commit="$(git rev-parse HEAD)"

# Gate: a smoke test with this exact commit must have passed.
grep -lx "commit=$commit" "$RESULTS_ROOT"/tacc_smoke/job_*/SMOKE_PASSED >/dev/null 2>&1 \
    || die "no SMOKE_PASSED for commit $commit under $RESULTS_ROOT/tacc_smoke; run the smoke job first"

ranking="$M4_RANKINGS/$DATASET.json"
[ -f "$ranking" ] || die "no M4 ranking $ranking"
verify_env 1
write_manifest "$runs.jobs/job_${SLURM_JOB_ID}"

flags=()
[ -f "$runs/batch.json" ] && flags+=(--resume)
[ "${QUARANTINE_INCOMPLETE:-0}" = 1 ] && flags+=(--quarantine-incomplete)
log "batch $runs ${flags[*]:-}"
python scripts/run_condition_batch.py --prepared "$PREPARED_VAL" --datasets "$DATASET" --split val \
    --expect "$EXPECT" --runs "$runs" --m4-ranking "$ranking" \
    --m4-fractions "$M4_FRACTIONS" --m4-strategies importance,random "${flags[@]}" \
    -- --device cuda --no-flash --weights "$TABDPT_WEIGHTS"

[ -f "$runs/BATCH_COMPLETE.json" ] || die "batch not complete"
if [ -e "$selection" ]; then
    log "selection already exists, not recomputed: $selection"
else
    log "M4 selection from validation records only"
    python scripts/select_m4_fraction.py --runs "$runs" --output "$selection"
fi
log "done: $runs"
