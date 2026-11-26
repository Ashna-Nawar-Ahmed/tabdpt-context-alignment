#!/bin/bash
# E1: TabDPT paper Table 2, Diabetes 10-shot semi-supervised (target 72.01%, 50 seeds).
# Independent of the extension: raw OpenML Diabetes, its own split and protocol
# (scripts/reproduce_table2.py; deviations recorded in run.json).
#   bash scripts/tacc/submit.sh e1                # seeds 0-4 (team plan)
#   bash scripts/tacc/submit.sh e1 E1_SEEDS=50    # the paper's seed count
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

E1_SEEDS="${E1_SEEDS:-5}"
[[ "$E1_SEEDS" =~ ^[1-9][0-9]*$ ]] || die "E1_SEEDS must be a positive integer"
# Each job writes a new directory; an interrupted one stays without COMPLETE.
out="$RESULTS_ROOT/e1_table2/seeds0-$((E1_SEEDS - 1))_job${SLURM_JOB_ID}"
require_absent "$out"
write_manifest "$out.job"

# Upstream Linux default attention (flash) as in the official package; the
# setting is recorded in run.json (model.use_flash).
python scripts/reproduce_table2.py --output "$out" --seeds "$E1_SEEDS" --device cuda \
    --weights "$TABDPT_WEIGHTS" --cache-dir "$OPENML_CACHE"

[ -f "$out/run.json" ] && [ "$(wc -l < "$out/per_seed.jsonl")" -eq "$E1_SEEDS" ] \
    || die "E1 output incomplete: $out"
date -u +%Y-%m-%dT%H:%M:%SZ > "$out/COMPLETE"
log "E1 complete: $out"
