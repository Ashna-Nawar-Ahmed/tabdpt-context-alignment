# Shared helpers for the TACC scripts. Source from the repository root:
#   source scripts/tacc/common.sh
# Requires scripts/tacc/site.env (copy site.env.example).

# Pinned model artifacts (docs/tabdpt.md, section 1).
TABDPT_VERSION=1.1.14
TABDPT_HF_REPO=Layer6/TabDPT
TABDPT_HF_REVISION=a5ca6e01c0fa09ec68c73e958e5199d1932abb3a
TABDPT_CKPT_FILE=tabdpt1_1.safetensors
TABDPT_CKPT_SHA256=4ec5d9e94e2502d21bfcf68b3a9a0b73d5520181f58f57712b1f710efedb28c7
# Diabetes validation condition used by the smoke test (reference_condition004.json).
SMOKE_CONDITION=004_diabetes_8e48ef3914d6

die() { echo "ERROR: $*" >&2; exit 1; }
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }

repo_root() {
    # In a batch job the script runs from a spool copy; submit.sh submits from the repo root.
    local root="${SLURM_SUBMIT_DIR:-$PWD}"
    [ -f "$root/pyproject.toml" ] && [ -d "$root/src/tabdpt_ext" ] || die "run from the repository root (got $root)"
    echo "$root"
}

load_site() {
    REPO="$(repo_root)"
    local site="$REPO/scripts/tacc/site.env"
    [ -f "$site" ] || die "missing $site; copy scripts/tacc/site.env.example and fill it in"
    set -a; source "$site"; set +a
    local v
    for v in TACC_PYTHON_MODULE TORCH_INDEX_URL TABDPT_VENV TABDPT_STORE HF_HOME OPENML_CACHE RESULTS_ROOT; do
        [ -n "${!v}" ] || die "$v is empty in $site"
    done
    TABDPT_WEIGHTS="$HF_HOME/hub/models--${TABDPT_HF_REPO//\//--}/snapshots/$TABDPT_HF_REVISION/$TABDPT_CKPT_FILE"
    export TABDPT_WEIGHTS HF_HOME
}

activate_env() {
    module load "$TACC_PYTHON_MODULE" || die "module load $TACC_PYTHON_MODULE failed"
    [ -f "$TABDPT_VENV/bin/activate" ] || die "no environment at $TABDPT_VENV; run scripts/tacc/setup_model_env.sh"
    source "$TABDPT_VENV/bin/activate"
    # Jobs never download: the checkpoint path is passed explicitly.
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONUNBUFFERED=1
}

verify_env() {
    # Fails unless the environment is the audited one: tabdpt 1.1.14, project pins,
    # the pinned checkpoint bytes and (when require_gpu=1) a working CUDA device.
    local require_gpu="${1:-1}"
    python - "$TABDPT_WEIGHTS" "$TABDPT_CKPT_SHA256" "$TABDPT_VERSION" "$require_gpu" <<'PY' || die "environment check failed"
import hashlib, sys
from importlib.metadata import version
path, sha, want, need_gpu = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"
pins = {"tabdpt": want, "numpy": "2.3.5", "pandas": "2.2.3", "scikit-learn": "1.8.0"}
bad = {k: version(k) for k, v in pins.items() if version(k) != v}
if bad:
    sys.exit(f"package versions differ from the pins: {bad}")
import faiss, torch, tabdpt_ext  # noqa: F401
h = hashlib.sha256()
with open(path, "rb") as f:
    for block in iter(lambda: f.read(1 << 20), b""):
        h.update(block)
if h.hexdigest() != sha:
    sys.exit(f"checkpoint SHA256 {h.hexdigest()} != pinned {sha}")
print(f"tabdpt {version('tabdpt')}  torch {torch.__version__}  cuda {torch.version.cuda}  "
      f"faiss {version('faiss-cpu')}  checkpoint ok")
if need_gpu:
    if not torch.cuda.is_available():
        sys.exit("torch.cuda.is_available() is False: driver/wheel mismatch? see TORCH_INDEX_URL")
    print("GPU:", torch.cuda.get_device_name(0))
PY
}

require_clean_git() {
    local dirty
    dirty="$(git -C "$REPO" status --porcelain)"
    [ -z "$dirty" ] || die "uncommitted changes in $REPO; results must name committed code:
$dirty"
}

require_gpu_partition() {
    [ -n "${SLURM_JOB_ID:-}" ] || die "run through scripts/tacc/submit.sh (sbatch), not directly"
    [ "${SLURM_JOB_PARTITION:-}" = "$TACC_GPU_PARTITION" ] \
        || die "job is on partition '${SLURM_JOB_PARTITION:-?}', expected '$TACC_GPU_PARTITION'"
}

write_manifest() {
    # Provenance for one job: code, node, GPU, modules and packages.
    local dir="$1"
    mkdir -p "$dir"
    {
        echo "job_id=${SLURM_JOB_ID:-}"; echo "job_name=${SLURM_JOB_NAME:-}"
        echo "partition=${SLURM_JOB_PARTITION:-}"; echo "account=${SLURM_JOB_ACCOUNT:-}"
        echo "nodelist=${SLURM_JOB_NODELIST:-}"; echo "host=$(hostname)"
        echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "git_commit=$(git -C "$REPO" rev-parse HEAD)"
        echo "git_branch=$(git -C "$REPO" rev-parse --abbrev-ref HEAD)"
        echo "git_dirty=$([ -z "$(git -C "$REPO" status --porcelain)" ] && echo false || echo true)"
        echo "checkpoint=$TABDPT_HF_REPO@$TABDPT_HF_REVISION:$TABDPT_CKPT_FILE:sha256=$TABDPT_CKPT_SHA256"
    } > "$dir/job_manifest.txt"
    (nvidia-smi || echo "nvidia-smi unavailable") > "$dir/nvidia_smi.txt" 2>&1
    (module list 2>&1) > "$dir/modules.txt"
    python -m pip freeze > "$dir/pip_freeze.txt" 2>&1
}

require_absent() {
    [ ! -e "$1" ] || die "$1 already exists; refusing to overwrite it"
}
