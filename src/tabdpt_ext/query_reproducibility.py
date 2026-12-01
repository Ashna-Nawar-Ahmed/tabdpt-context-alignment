"""Canonical single-row query preprocessing for pinned TabPFN 8.0.0.

Credit-g validation showed batch-dependent native fingerprint values even on
CPU and with float64 inference. A fingerprint hashes floating-point feature
bytes, so tiny upstream transform differences can become a different feature.

Fit the native training preprocessors as before. At prediction time, send each
query through the fitted CPU preprocessing pipeline separately, then concatenate
the transformed rows for the unchanged batched network forward pass. Retain the
native fingerprint, SVD, model weights, and prediction tolerance. This is a
numerical execution policy, not an accuracy-tuned hyperparameter.

The hook is temporary and process-local. Use only with serial preprocessing;
never use it concurrently from multiple threads. Installed files are not edited.
"""
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import inspect
from unittest.mock import patch

import numpy as np

QUERY_POLICY = 'tabpfn8_native_query_preprocessing_single_row_v1'
NATIVE_METHOD_SHA256 = '623f57e98dcbf62befea0fcd0f120bb91520fa962d89350e79f54d34692967ce'


def _native_member_class():
    if version('tabpfn') != '8.0.0':
        raise RuntimeError('Query preprocessing repair requires audited tabpfn==8.0.0')
    from tabpfn.preprocessing.ensemble import TabPFNEnsembleMember
    return TabPFNEnsembleMember


def transform_rows(native, member, X):
    """Preserve native row transformation, feature selection, dtype, and order."""
    if X.ndim != 2:
        raise ValueError('Expected a two-dimensional query array')
    if len(X) == 0:
        return native(member, X)
    outputs = []
    for i in range(len(X)):
        row = X[i:i+1].copy() if isinstance(X, np.ndarray) else X[i:i+1].clone()
        transformed = native(member, row)
        if transformed.ndim != 2 or len(transformed) != 1:
            raise RuntimeError('Native query preprocessor changed row count')
        outputs.append(transformed)
    if isinstance(outputs[0], np.ndarray):
        return np.concatenate(outputs, axis=0)
    import torch
    return torch.cat(outputs, dim=0)


@contextmanager
def canonical_query_preprocessing():
    """Scope the query-only change and restore the native method even on error."""
    cls = _native_member_class()
    native = cls.transform_X_test
    digest = hashlib.sha256(inspect.getsource(native).encode()).hexdigest()
    if digest != NATIVE_METHOD_SHA256:
        raise RuntimeError('Native query transform changed or hook is nested; re-audit before running')

    def rowwise(member, X):
        return transform_rows(native, member, X)

    with patch.object(cls, 'transform_X_test', rowwise):
        yield
