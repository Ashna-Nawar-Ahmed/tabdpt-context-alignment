#!/bin/bash
# Smoke test on one known validation condition; gate for the validation batch.
# Submit with: bash scripts/tacc/submit.sh smoke   (-A/-p/-t come from submit.sh)
#SBATCH -N 1
#SBATCH -n 1
#
# 1. verifies the environment, checkpoint bytes and GPU;
# 2. runs the unit tests on the GPU, including real-checkpoint parity with upstream;
# 3. runs condition 004 (Diabetes/val/MCAR 30%/mask seed 0) twice:
#    fp32 (--no-flash, the setting of the Windows results and of the batches) and
#    the upstream Linux default (flash attention, bf16/fp16 autocast);
# 4. gates fp32 against the Windows reference (scripts/compare_runs.py tolerances)
#    and reports flash vs fp32 without gating.
# Writes SMOKE_PASSED (with the code commit) only if every gate passed.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?}/scripts/tacc/common.sh"
load_site
cd "$REPO"
require_gpu_partition
activate_env
require_clean_git

out="$RESULTS_ROOT/tacc_smoke/job_${SLURM_JOB_ID}"
require_absent "$out"
mkdir -p "$out"
write_manifest "$out"
verify_env 1 | tee "$out/environment_check.txt"

[ -f "$PREPARED_VAL/index.json" ] || die "no prepared validation root at $PREPARED_VAL"
[ -f "$M4_RANKINGS/diabetes.json" ] || die "no M4 ranking at $M4_RANKINGS/diabetes.json"
[ -f "$WINDOWS_REF/run.json" ] || die "no Windows reference at $WINDOWS_REF (see docs/tacc.md)"

log "unit tests (GPU, real checkpoint)"
TABDPT_CHECKPOINT="$TABDPT_WEIGHTS" TABDPT_TEST_DEVICE=cuda \
    python -m unittest discover -s tests -v > "$out/unittest.log" 2>&1 \
    || { tail -40 "$out/unittest.log"; die "unit tests failed ($out/unittest.log)"; }
tail -3 "$out/unittest.log"

common=(--prepared "$PREPARED_VAL" --condition "$SMOKE_CONDITION"
        --methods M0,M1,M2,M3,M4,I1,I2 --m4-ranking "$M4_RANKINGS/diabetes.json"
        --m4-fractions 0.25,0.5,0.75 --m4-strategies importance,random
        --device cuda --weights "$TABDPT_WEIGHTS")
log "condition $SMOKE_CONDITION, fp32"
python scripts/run_model_condition.py "${common[@]}" --no-flash --output "$out/fp32" > "$out/fp32.log" 2>&1 \
    || { tail -40 "$out/fp32.log"; die "fp32 run failed"; }
log "condition $SMOKE_CONDITION, upstream default (flash)"
python scripts/run_model_condition.py "${common[@]}" --output "$out/flash" > "$out/flash.log" 2>&1 \
    || { tail -40 "$out/flash.log"; die "flash run failed"; }

log "gate: TACC fp32 vs Windows fp32"
set +e
python scripts/compare_runs.py "$out/fp32" "$WINDOWS_REF" --output "$out/compare_fp32_vs_windows.json" \
    | tee "$out/compare_fp32_vs_windows.txt"
gate=${PIPESTATUS[0]}
set -e
log "report only: TACC flash vs TACC fp32"
python scripts/compare_runs.py "$out/flash" "$out/fp32" --report-only --output "$out/compare_flash_vs_fp32.json" \
    | tee "$out/compare_flash_vs_fp32.txt"

[ "$gate" -eq 0 ] || die "TACC fp32 predictions differ from Windows beyond tolerance; see $out"
printf 'commit=%s\njob=%s\npassed_utc=%s\n' "$(git rev-parse HEAD)" "$SLURM_JOB_ID" \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$out/SMOKE_PASSED"
log "SMOKE PASSED: $out"
