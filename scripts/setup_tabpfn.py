"""Download and hash-check the pinned v2 checkpoint; no fitting or inference."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from huggingface_hub import hf_hub_download
from tabdpt_ext.tabpfn_adapter import (CHECKPOINT_REPO, CHECKPOINT_FILE,
    CHECKPOINT_REVISION, CHECKPOINT_SHA256, SETTINGS, verify_runtime)


def main():
    """Download the checkpoint, verify it and the packages, and write setup/model.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    args = parser.parse_args()
    setup = args.store / "setup"
    setup.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(repo_id=CHECKPOINT_REPO, filename=CHECKPOINT_FILE,
        revision=CHECKPOINT_REVISION, cache_dir=str(args.store / "hf_home"))
    runtime = verify_runtime(path, "cpu")  # Imports/checks only; no predictions.
    metadata = {**SETTINGS, "checkpoint_repository": CHECKPOINT_REPO,
        "checkpoint_revision": CHECKPOINT_REVISION, "checkpoint_filename": CHECKPOINT_FILE,
        "checkpoint_sha256": CHECKPOINT_SHA256, "checkpoint_path": str(Path(path).resolve()),
        "runtime": runtime, "model_run": False}
    (setup / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (setup / "environment.txt").write_text(freeze)
    print(json.dumps(metadata, indent=2))
    print("TABPFN SETUP CHECK PASSED (checkpoint and packages verified; no inference run)")


if __name__ == "__main__":
    main()
