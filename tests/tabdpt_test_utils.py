"""Shared helpers for model-side tests (not a test module).

Model tests need the isolated TabDPT environment (torch + tabdpt==1.1.*) and
are skipped elsewhere, e.g. in the CPU-only project environment and CI.
By default they build a tiny randomly initialised checkpoint with the official
TabDPTModel class, so they run offline in seconds. Set TABDPT_CHECKPOINT to the
real tabdpt1_1.safetensors path to also run the real-checkpoint parity tests,
and TABDPT_TEST_DEVICE=cuda to run model tests on the GPU (fp32 attention).
"""
import importlib.util
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

HAS_TABDPT = all(importlib.util.find_spec(m) is not None for m in ("torch", "tabdpt", "faiss"))
REAL_CHECKPOINT = os.environ.get("TABDPT_CHECKPOINT")
SKIP_REASON = "requires the TabDPT model environment (torch, tabdpt==1.1.*, faiss)"

_TINY = None


def tiny_checkpoint():
    """Random-weight TabDPT v1.1 architecture (2 layers, width 16); cached per process."""
    global _TINY
    if _TINY is None:
        import torch
        from safetensors.torch import save_file
        from tabdpt.model import TabDPTModel

        torch.manual_seed(0)
        model = TabDPTModel(dropout=0.0, n_out=10, nhead=2, nhid=32, ninp=16, nlayers=2,
                            num_features=100, use_flash=False)
        for p in model.parameters():  # larger weights -> non-trivial probabilities
            torch.nn.init.normal_(p, std=0.3)
        cfg = {"model": {"max_num_classes": 10, "nhead": 2, "emsize": 16, "nhid_factor": 2,
                         "nlayers": 2, "max_num_features": 100},
               "training": {"dropout": 0.0}, "env": {"device": "cpu"}}
        path = Path(tempfile.mkdtemp(prefix="tabdpt_tiny_")) / "tiny_tabdpt1_1.safetensors"
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(path),
                  metadata={"cfg": json.dumps(cfg)})
        _TINY = str(path)
    return _TINY


def make_backbone(weights=None, **overrides):
    from tabdpt_ext.backbone import BackboneConfig, TabDPTBackbone

    settings = dict(device=os.environ.get("TABDPT_TEST_DEVICE", "cpu"), use_flash=False, compile=False, n_ensembles=1, seed=0,
                    inf_batch_size=4, model_weight_path=weights or tiny_checkpoint())
    settings.update(overrides)
    return TabDPTBackbone(BackboneConfig(**settings))


def mixed_data(n_train=40, n_query=10, seed=3):
    """Numeric + categorical data with natural missingness in train and query."""
    rng = np.random.default_rng(seed)

    def frame(n, prefix):
        X = pd.DataFrame({
            "a": rng.normal(size=n), "b": rng.normal(5, 2, size=n),
            "c": rng.choice(["red", "green", "blue"], size=n).astype(object),
            "d": rng.uniform(0, 10, size=n), "e": rng.normal(size=n),
        }, index=pd.Index([f"{prefix}:{i}" for i in range(n)], name="row_id"))
        return X

    X_train = frame(n_train, "train")
    X_train.iloc[2, 0] = np.nan
    X_train.iloc[5, 2] = np.nan
    y = pd.Series(np.where(X_train["a"].fillna(0) + rng.normal(0, .5, n_train) > 0,
                           "positive", "negative"), index=X_train.index, name="target")
    X_query = frame(n_query, "query")
    mask = np.zeros(X_query.shape, bool)
    mask[0, [0, 3]] = True
    mask[1, 2] = True
    mask[2, [1, 2, 4]] = True
    mask[4, 4] = True
    types = {"a": "numeric", "b": "numeric", "c": "categorical", "d": "numeric", "e": "numeric"}
    return X_train, y, X_query, X_query.mask(mask), mask, types, ("negative", "positive")
