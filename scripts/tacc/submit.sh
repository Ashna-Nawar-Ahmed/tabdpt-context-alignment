#!/bin/bash
# Submit one job after checking partition, walltime and allocation against the
# live system. Run from the repository root on a login node.
#
#   bash scripts/tacc/submit.sh smoke
#   bash scripts/tacc/submit.sh validation [--after SMOKE_JOB_ID] [DATASET=diabetes EXPECT=18]
#   bash scripts/tacc/submit.sh e1 [E1_SEEDS=5]
#   bash scripts/tacc/submit.sh test SELECTION=... VAL_RUNS=... [DATASET=diabetes EXPECT=18]
#   bash scripts/tacc/submit.sh prepare
#   add --dry-run to print the sbatch command without submitting
#
# KEY=VALUE arguments are exported to the job. --after makes the job start only
# if that job finished successfully (Slurm afterok), e.g. validation after smoke.
set -euo pipefail
source scripts/tacc/common.sh
load_site

job="${1:-}"; shift || true
case "$job" in
    smoke)      script=smoke_condition.slurm;   walltime="$WALLTIME_SMOKE" ;;
    validation) script=validation_batch.slurm;  walltime="$WALLTIME_VALIDATION" ;;
    e1)         script=reproduce_table2.slurm;  walltime="$WALLTIME_E1" ;;
    test)       script=test_batch.slurm;        walltime="$WALLTIME_TEST" ;;
    prepare)    script=prepare_inputs.slurm;    walltime="$WALLTIME_PREPARE" ;;
    *) die "usage: submit.sh smoke|validation|e1|test|prepare [--after JOBID] [--dry-run] [KEY=VALUE ...]" ;;
esac

dry=0; dependency=(); exports="ALL"
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) dry=1 ;;
        --after) shift; [[ "${1:-}" =~ ^[0-9]+$ ]] || die "--after needs a job ID"; dependency=(--dependency="afterok:$1" --kill-on-invalid-dep=yes) ;;
        *=*) [[ "$1" =~ ^[A-Z0-9_]+=[^,]*$ ]] || die "bad KEY=VALUE (no commas): $1"; exports="$exports,$1" ;;
        *) die "unknown argument: $1" ;;
    esac
    shift
done

[ -n "${TACC_ACCOUNT:-}" ] || die "TACC_ACCOUNT is empty in scripts/tacc/site.env (see inspect_system.sh)"
[ -n "${TACC_GPU_PARTITION:-}" ] || die "TACC_GPU_PARTITION is empty in scripts/tacc/site.env"
command -v sbatch >/dev/null || die "sbatch not found: run on a TACC login node"

# Partition must exist on this system right now.
sinfo -h -p "$TACC_GPU_PARTITION" -o '%P' | grep -q . \
    || die "partition '$TACC_GPU_PARTITION' is not listed by sinfo on $(hostname -s)"

to_seconds() {  # [D-]HH:MM:SS | MM:SS | UNLIMITED
    local t="$1" d=0
    [ "$t" = UNLIMITED ] && { echo 999999999; return; }
    [[ "$t" == *-* ]] && { d="${t%%-*}"; t="${t#*-}"; }
    IFS=: read -r a b c <<< "$t"
    if [ -z "${c:-}" ]; then c="$b"; b="$a"; a=0; fi
    echo $(( 10#$d*86400 + 10#$a*3600 + 10#$b*60 + 10#$c ))
}
max_time="$(scontrol show partition "$TACC_GPU_PARTITION" | tr ' ' '\n' | sed -n 's/^MaxTime=//p')"
[ -n "$max_time" ] || die "could not read MaxTime for $TACC_GPU_PARTITION"
[ "$(to_seconds "$walltime")" -le "$(to_seconds "$max_time")" ] \
    || die "requested walltime $walltime exceeds $TACC_GPU_PARTITION MaxTime=$max_time"

log_dir="$RESULTS_ROOT/slurm_logs"
mkdir -p "$log_dir"
cmd=(sbatch -A "$TACC_ACCOUNT" -p "$TACC_GPU_PARTITION" -t "$walltime" -N 1 -n 1
     -J "tabdpt-$job" -o "$log_dir/%x-%j.out" --export="$exports" "${dependency[@]}"
     "scripts/tacc/$script")
echo "partition $TACC_GPU_PARTITION MaxTime=$max_time; requesting $walltime"
echo "${cmd[*]}"
[ "$dry" = 1 ] && exit 0
"${cmd[@]}"
echo "log: $log_dir/tabdpt-$job-<jobid>.out   status: squeue -u $USER"
