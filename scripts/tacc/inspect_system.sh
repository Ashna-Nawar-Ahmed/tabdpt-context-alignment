#!/bin/bash
# Record the live TACC facts the job scripts depend on (login node; read-only).
#   bash scripts/tacc/inspect_system.sh            # prints and saves a report
# Fill scripts/tacc/site.env from this report, not from documentation.
set -u
out_dir="${1:-$WORK/tabdpt_store/system}"
mkdir -p "$out_dir"
report="$out_dir/inspect_$(hostname -s)_$(date -u +%Y%m%dT%H%M%SZ).txt"

section() { printf '\n===== %s =====\n' "$*"; }
run() { echo "\$ $*"; "$@" 2>&1 || echo "(exit $?)"; }

{
    section "host / user"; run hostname -f; echo "USER=$USER"; echo "HOME=$HOME WORK=${WORK:-} SCRATCH=${SCRATCH:-}"
    section "allocations (use one as TACC_ACCOUNT)"
    if [ -x /usr/local/etc/taccinfo ]; then run /usr/local/etc/taccinfo; else echo "taccinfo not found"; fi
    run sacctmgr -nP show assoc user="$USER" format=account,partition,qos
    section "partitions (choose TACC_GPU_PARTITION from these)"; run sinfo -s
    section "GPU partitions: limits"
    for p in $(sinfo -h -o '%P' | tr -d '*' | grep -i gpu | sort -u); do
        echo "--- $p"; scontrol show partition "$p" | tr ' ' '\n' | grep -E '^(MaxTime|MaxNodes|DefaultTime|State|TotalNodes|TRES|TRESBillingWeights|QoS)='
        sinfo -h -p "$p" -o '  nodes=%D state=%t cpus=%c mem_MB=%m gres=%G features=%f' | sort -u
    done
    section "per-user queue limits"
    if command -v qlimits >/dev/null; then run qlimits; else echo "qlimits not found"; fi
    section "python and cuda modules"; run module -t spider python; run module -t spider python3; run module -t spider cuda
    section "storage"; run df -h "$HOME" "${WORK:-$HOME}" "${SCRATCH:-$HOME}"
    if command -v /usr/local/etc/quota_check >/dev/null 2>&1; then run /usr/local/etc/quota_check; fi
    section "outbound internet from this node (setup downloads run here)"
    run curl -sS -o /dev/null -w '%{http_code}\n' --max-time 10 https://huggingface.co
    run curl -sS -o /dev/null -w '%{http_code}\n' --max-time 10 https://www.openml.org
} | tee "$report"
echo
echo "Saved: $report"
echo "GPU model, driver and CUDA version are recorded by the smoke job (nvidia_smi.txt): login nodes have no GPU."
