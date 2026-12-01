"""Seed the inner ARPACK solver used by the pinned CPU SVD preprocessor.

sklearn 1.8.0 supplies a seeded v0 to scipy.sparse.linalg.svds, but the
SciPy 1.17/1.18 svds path does not forward its rng to eigsh. Rank-deficient
inputs can require additional random vectors. A fixed estimator random_state
therefore does not fully fix this computation. Whole-column masking exposes it.

This narrow, temporary hook supplies only the missing inner RNG. It does not
change the SVD algorithm, component count, model weights, or data. It is scoped
to serial estimator fit/predict and restores the original function on exit.
The adapter already pins n_preprocessing_jobs=1. Do not use this context manager
concurrently from multiple threads.
"""
from contextlib import contextmanager
import importlib
import inspect
from unittest.mock import patch

import numpy as np

SVD_RNG_SEED = 0
SVD_POLICY = "scipy_svds_inner_eigsh_rng0_scoped_v1"


@contextmanager
def deterministic_svd():
    """Context manager: pass a fresh RNG seeded with SVD_RNG_SEED to SciPy's inner eigsh call."""
    module = importlib.import_module("scipy.sparse.linalg._eigen._svds")
    native = module.eigsh
    if "rng" not in inspect.signature(native).parameters:
        raise RuntimeError("The installed SciPy eigsh lacks rng; do not run this repair.")

    def seeded_eigsh(*args, **kwargs):
        if kwargs.get("rng") is not None:
            raise RuntimeError("Upstream now supplies rng; re-audit instead of overriding it.")
        kwargs["rng"] = np.random.default_rng(SVD_RNG_SEED)
        return native(*args, **kwargs)

    with patch.object(module, "eigsh", seeded_eigsh):
        yield
