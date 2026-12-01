"""TabPFN-v2 comparison on numeric and mixed-type prepared data using its public fit/predict interface.

No model training: fit supplies labeled training context and fits the native
preprocessors. M3 refits those preprocessors for each distinct query mask.
"""
from contextlib import nullcontext
from dataclasses import dataclass, field
import hashlib
from importlib.metadata import version
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .contracts import validate_frame
from .backbone import TabularEncoder
from .alignment import random_equal_budget_mask
from .svd_reproducibility import deterministic_svd, SVD_POLICY
from .query_reproducibility import canonical_query_preprocessing, QUERY_POLICY

PACKAGE_VERSION = "8.0.0"
CHECKPOINT_REPO = "Prior-Labs/TabPFN-v2-clf"
CHECKPOINT_REVISION = "275f19d2add9c2c0de38f9ebaded3856599fa2e7"
CHECKPOINT_FILE = "tabpfn-v2-classifier-v2_default.ckpt"
CHECKPOINT_SHA256 = "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49"
METHODS = ("M0", "M1", "M2", "M3", "I1", "I2")
SETTINGS = {"model": "TabPFN-v2", "package": PACKAGE_VERSION,
            "n_estimators": 8, "softmax_temperature": 0.9,
            "random_state": 0, "inference_precision": "float32",
            "fit_mode": "fit_preprocessors", "n_preprocessing_jobs": 1,
            "context_policy": "all_training_rows_in_source_order",
            "alignment_mask_policy": "combined",
            "m3_preprocessing": "native_fit_on_each_masked_context",
            "external_scaling": False, "tuning_config": None,
            "m2_seed": 0, "m2_candidates": "all_features",
            "experiment": "rowwise_query_control_v5", "svd_rng_policy": SVD_POLICY,
            "query_preprocessing_policy": QUERY_POLICY}


def file_sha256(path):
    """SHA256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_runtime(checkpoint, device="cuda"):
    """Verify local bytes and installed versions; never download implicitly."""
    import torch
    import tabpfn
    pins = {"tabpfn": PACKAGE_VERSION, "numpy": "2.3.5", "pandas": "2.2.3",
            "scikit-learn": "1.8.0"}
    actual = {k: version(k) for k in pins}
    if actual != pins:
        raise RuntimeError(f"Package pins differ: {actual}; expected {pins}")
    if file_sha256(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("TabPFN-v2 checkpoint checksum mismatch")
    if device not in ("cpu", "cuda"):
        raise ValueError("Use cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; submit the GPU job")
    torch.set_num_threads(4)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    package_root = Path(tabpfn.__file__).parent
    source_files = ("classifier.py", "inference_config.py",
                    "architectures/encoders/steps/nan_handling_encoder_step.py",
                    "preprocessing/steps/remove_constant_features_step.py")
    actual.update({k: version(k) for k in ("scipy", "huggingface-hub", "einops", "joblib")})
    return {"packages": actual, "torch": torch.__version__,
            "cuda_build": torch.version.cuda, "device": device,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "checkpoint_revision": CHECKPOINT_REVISION,
            "upstream_source_sha256": {s: file_sha256(package_root / s) for s in source_files}}


def model_factory(checkpoint, device="cuda"):
    """Caller verifies the checkpoint once before constructing this factory."""
    import torch
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    checkpoint = str(Path(checkpoint).resolve())

    def create():
        return TabPFNClassifier.create_default_for_version(
            ModelVersion.V2, model_path=checkpoint, device=device,
            n_estimators=8, softmax_temperature=0.9, random_state=0,
            inference_precision=torch.float32, fit_mode="fit_preprocessors",
            n_preprocessing_jobs=1, tuning_config=None)
    create.device = device
    create.query_preprocessing_context = canonical_query_preprocessing
    return create


def mask_groups(mask):
    """Group identical masks, preserving original query positions for output."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError("Mask must be a two-dimensional boolean array")
    groups = {}
    for i, row in enumerate(mask):
        groups.setdefault(tuple(row.tolist()), []).append(i)
    return [(np.asarray(key, dtype=bool), np.asarray(rows, dtype=int))
            for key, rows in sorted(groups.items())]


@dataclass
class Prediction:
    """Probabilities for one method plus the context mask, fit count, latency and peak GPU memory."""
    probabilities: np.ndarray
    context_column_mask: np.ndarray
    n_context_fits: int
    latency_seconds: float
    peak_gpu_memory_bytes: int | None = None
    unknown_category_counts: dict = field(default_factory=dict)


class TabPFNComparison:
    """Full training context and a training-only category vocabulary across methods.

The injectable estimator factory permits meaningful tests without downloading
weights. No validation/test labels enter this class.
"""
    def __init__(self, factory, X_train, y_train, classes, feature_types=None):
        self.feature_types = dict(feature_types) if feature_types is not None else {c: "numeric" for c in X_train}
        validate_frame(X_train, self.feature_types)
        if not X_train.index.equals(y_train.index) or y_train.isna().any():
            raise ValueError("Training features and labels are not aligned")
        if len(classes) != 2 or len(set(classes)) != 2 or set(y_train) != set(classes):
            raise ValueError("Both declared classes must occur in training")
        if X_train.isna().all().any():
            raise ValueError("Original training context contains an all-missing feature")
        self.factory = factory
        self.X = X_train.copy(deep=True)
        self.y = y_train.copy(deep=True)
        self.classes = tuple(classes)
        # Same vocabulary and one-column-per-feature map as TabDPT. Fit once
        # on the original training pool, never on queries or masked contexts.
        self.encoder = TabularEncoder().fit(self.X, self.feature_types)
        self.encoded_X = self.encoder.transform(self.X)
        self.categorical_indices = [i for i, c in enumerate(self.X)
                                    if self.feature_types[c] == "categorical"]

    def encoding_identity(self):
        return {"schema": self.encoder.identity(),
                "categorical_features_indices": self.categorical_indices,
                "policy": "train_only_ordinal_same_as_tabdpt;unseen_to_nan;native_tabpfn_after_mask"}

    def predict(self, query, combined_mask, method):
        """Predict one method; probabilities are [n_queries, 2] in the declared class order."""
        if method not in METHODS:
            raise ValueError(f"Unknown method {method}")
        validate_frame(query, self.feature_types)
        if set(query.index) & set(self.X.index):
            raise ValueError("Query rows overlap training rows")
        mask = np.asarray(combined_mask)
        if mask.shape != query.shape or mask.dtype != np.bool_:
            raise ValueError("Query mask has incorrect shape or dtype")
        if method in ("M1", "M2", "M3") and not np.array_equal(query.isna(), mask):
            raise ValueError("Combined mask must equal incomplete-query missingness")
        if method in ("I1", "I2") and query.isna().any().any():
            raise ValueError("Repaired queries must have no missing values")
        if method in ("M2", "M3") and mask.all(axis=1).any():
            raise ValueError("Context masking requires at least one observed feature per query")
        context_mask = mask.copy() if method == "M3" else np.zeros_like(mask)
        if method == "M2":
            context_mask = random_equal_budget_mask(
                mask, list(query.index), list(query.columns), seed=SETTINGS["m2_seed"])
        encoded_query = self.encoder.transform(query)
        unknown_counts = dict(self.encoder.last_unknown_counts_)
        groups = mask_groups(context_mask)
        probabilities = np.empty((len(query), 2), dtype=float)
        gpu = getattr(self.factory, "device", None) == "cuda"
        if gpu:
            import torch
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for selected, positions in groups:
            context = self.encoded_X.copy()
            context[:, selected] = np.nan
            estimator = self.factory()
            if self.categorical_indices:
                # Public sklearn parameter, supported by pinned TabPFN 8.0.0.
                estimator.set_params(categorical_features_indices=list(self.categorical_indices))
            # Arrays avoid index leakage. Only training targets enter fit.
            query_context = getattr(self.factory, "query_preprocessing_context", nullcontext)
            with deterministic_svd(), query_context():
                estimator.fit(context, self.y.to_numpy(copy=True))
                p = np.asarray(estimator.predict_proba(
                    encoded_query[positions].copy()), dtype=float)
            order = list(estimator.classes_)
            if len(order) != 2 or set(order) != set(self.classes):
                raise ValueError("Estimator returned incorrect probability classes")
            if (p.shape != (len(positions), 2) or not np.isfinite(p).all()
                    or (p < 0).any() or (p > 1).any()
                    or not np.allclose(p.sum(1), 1, rtol=0, atol=1e-7)):
                raise ValueError("Estimator returned invalid probabilities")
            probabilities[positions] = p[:, [order.index(c) for c in self.classes]]
            del estimator
        if gpu:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        peak = int(torch.cuda.max_memory_allocated()) if gpu else None
        return Prediction(probabilities, context_mask, len(groups), elapsed, peak, unknown_counts)


def smoke_parity(comparison, masked, repaired, mask, *, atol=1e-4):
    """Required real-model gates: zero-mask parity and query order/batch stability.

Use only a few validation queries. This checks predictions, not predictive
quality; never selects settings based on validation AUC.
"""
    n = min(4, len(masked))
    masked, repaired, mask = masked.iloc[:n], repaired.iloc[:n], mask[:n]
    complete_mask = np.zeros(repaired.shape, dtype=bool)
    a = comparison.predict(repaired, complete_mask, "M1").probabilities
    b = comparison.predict(repaired, complete_mask, "M3").probabilities
    diagnostics = {"zero_alignment_max_probability_difference": float(np.max(np.abs(a-b)))}
    for method in ("M1", "M2", "M3"):
        batch = comparison.predict(masked, mask, method).probabilities
        reverse = comparison.predict(masked.iloc[::-1], mask[::-1], method).probabilities[::-1]
        singles = np.concatenate([comparison.predict(masked.iloc[i:i+1], mask[i:i+1], method)
                                  .probabilities for i in range(n)])
        diagnostics[f"{method}_order_max_probability_difference"] = float(np.max(np.abs(batch-reverse)))
        diagnostics[f"{method}_batch_max_probability_difference"] = float(np.max(np.abs(batch-singles)))
    diagnostics["tolerance"] = atol
    if any(v > atol for k, v in diagnostics.items() if k != "tolerance"):
        raise ValueError(f"Smoke parity failed: {diagnostics}")
    return diagnostics
