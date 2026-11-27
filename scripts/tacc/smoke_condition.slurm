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
# 4. checks the prepared inputs (content, not raw bytes) before the GPU runs, then
#    both runs with scripts/check_smoke_run.py against the committed
#    reference (scripts/tacc/reference_condition004.json): GPU execution,
#    checkpoint, prepared-input content, valid outputs, the frozen shared
#    context and the context masks; fp32 ROC-AUC must match the Windows fp32 run
#    when the inputs are identical;
# 5. optional per-query comparison with copied Windows prediction files
#    (scripts/compare_runs.py). It runs if $WINDOWS_REF/run.json exists, and is
#    required if submitted with COMPARE_WINDOWS=1. Flash vs fp32 is report-only.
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
windows_ref=none
if [ -n "${WINDOWS_REF:-}" ] && [ -f "$WINDOWS_REF/run.json" ]; then
    windows_ref="$WINDOWS_REF"
elif [ "${COMPARE_WINDOWS:-0}" = 1 ]; then
    die "COMPARE_WINDOWS=1 but no Windows run at '${WINDOWS_REF:-}' (see docs/tacc.md)"
fi
log "per-query Windows comparison: $windows_ref"

# Content of the prepared inputs vs the reference, before any GPU time is spent.
# Raw SHA256s differ across platforms (CRLF JSON, zip headers); content must not.
log "gate: prepared-input content vs committed reference"
python scripts/check_smoke_run.py --prepared-root "$PREPARED_VAL" --output "$out/check_inputs.json" \
    | tee "$out/check_inputs.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] || die "prepared inputs differ from the reference ($out/check_inputs.txt)"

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

failed=()
set +e
log "gate: fp32 run vs committed reference"
python scripts/check_smoke_run.py "$out/fp32" --precision fp32 --output "$out/check_fp32.json" \
    | tee "$out/check_fp32.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] || failed+=(check_fp32)
log "gate: flash run vs committed reference (ROC-AUC reported, not gated)"
python scripts/check_smoke_run.py "$out/flash" --precision flash --output "$out/check_flash.json" \
    | tee "$out/check_flash.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] || failed+=(check_flash)
if [ "$windows_ref" != none ]; then
    log "gate: per-query probabilities, TACC fp32 vs Windows fp32"
    python scripts/compare_runs.py "$out/fp32" "$windows_ref" --output "$out/compare_fp32_vs_windows.json" \
        --content-reference scripts/tacc/reference_condition004.json \
        | tee "$out/compare_fp32_vs_windows.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || failed+=(compare_fp32_vs_windows)
fi
log "report only: TACC flash vs TACC fp32"
python scripts/compare_runs.py "$out/flash" "$out/fp32" --report-only --output "$out/compare_flash_vs_fp32.json" \
    | tee "$out/compare_flash_vs_fp32.txt"
set -e

[ "${#failed[@]}" -eq 0 ] || die "smoke gates failed: ${failed[*]}; see $out"
printf 'commit=%s\njob=%s\npassed_utc=%s\nwindows_reference=%s\n' "$(git rev-parse HEAD)" \
    "$SLURM_JOB_ID" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$windows_ref" > "$out/SMOKE_PASSED"
log "SMOKE PASSED: $out"
