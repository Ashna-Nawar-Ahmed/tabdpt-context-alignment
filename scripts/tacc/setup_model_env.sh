#!/bin/bash
# One-time setup (login node; downloads need internet): model environment, pinned
# checkpoint and OpenML cache. Safe to rerun: existing pieces are verified, not replaced.
#   bash scripts/tacc/setup_model_env.sh
set -euo pipefail
source scripts/tacc/common.sh
load_site

module load "$TACC_PYTHON_MODULE"
mkdir -p "$TABDPT_STORE" "$HF_HOME" "$OPENML_CACHE" "$RESULTS_ROOT"

if [ ! -f "$TABDPT_VENV/bin/activate" ]; then
    log "creating $TABDPT_VENV"
    python3 -m venv "$TABDPT_VENV"
    source "$TABDPT_VENV/bin/activate"
    python -m pip install --upgrade pip
    # torch first from the CUDA index, then TabDPT with the project's pins (pyproject unchanged).
    python -m pip install torch --index-url "$TORCH_INDEX_URL"
    python -m pip install "tabdpt==$TABDPT_VERSION" "numpy==2.3.5" "pandas==2.2.3" "scikit-learn==1.8.0"
    python -m pip install --no-deps -e "$REPO"
else
    log "reusing $TABDPT_VENV (delete it yourself to rebuild)"
    source "$TABDPT_VENV/bin/activate"
    python -c "import tabdpt_ext" 2>/dev/null || python -m pip install --no-deps -e "$REPO"
fi

if [ ! -f "$TABDPT_WEIGHTS" ]; then
    log "downloading $TABDPT_CKPT_FILE at revision $TABDPT_HF_REVISION"
    python - <<PY
from huggingface_hub import hf_hub_download
print(hf_hub_download("$TABDPT_HF_REPO", "$TABDPT_CKPT_FILE", revision="$TABDPT_HF_REVISION"))
PY
fi

log "caching raw OpenML datasets (Diabetes 37, credit-g 31, QSAR 1494)"
python - "$OPENML_CACHE" <<'PY'
import sys
from tabdpt_ext.data import load_raw_dataset
for name in ("diabetes", "credit-g", "qsar-biodegradation"):
    raw = load_raw_dataset(name, cache_dir=sys.argv[1])
    print(name, raw.X.shape, raw.metadata.get("source_sha256", "")[:16])
PY

export HF_HUB_OFFLINE=1
verify_env 0
log "setup complete. GPU visibility is checked inside the smoke job."
