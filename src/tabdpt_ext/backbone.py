"""Thin adapter around the official TabDPT v1.1 classifier (``tabdpt==1.1.*``).

The upstream estimator is used unchanged: its fitted mean imputer, scaler,
FAISS index and Transformer are reused. The adapter adds one capability that
the public API lacks, fixed per-query context positions, by repeating the
upstream retrieval branch of ``TabDPTClassifier.predict_proba`` with injected
indices (see docs/tabdpt.md, section 6). With no context masking and the
native retrieval indices, it reproduces upstream predictions.

torch and tabdpt are imported lazily, so CPU-only environments can import this
module (for example, to read metadata) without the model dependencies.
"""
from dataclasses import asdict, dataclass, field
import hashlib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd

from .contracts import fingerprint, validate_frame

SUPPORTED_TABDPT_SERIES = "1.1."
# Upstream tag v1.1.14 corresponds to this commit of layer6ai-labs/TabDPT-inference.
KNOWN_TABDPT_COMMITS = {"1.1.14": "ba2b6ebeafc5bdc542d6083a3d940dca8c07eb64"}
CHECKPOINT_REPO = "Layer6/TabDPT"
CHECKPOINT_FILE = "tabdpt1_1.safetensors"
CATEGORICAL_POLICY = ("ordinal codes from sorted training categories (upstream "
                      "OrdinalEncoder convention); unseen categories -> NaN, i.e. "
                      "TabDPT's native missing-value path")


@dataclass(frozen=True)
class BackboneConfig:
    """Inference settings. Defaults follow upstream TabDPT v1.1 except where noted.

    compile defaults to False (torch.compile needs Triton, absent on Windows);
    it does not change the computation. use_flash=None keeps the upstream
    default (flash + bf16 autocast on CUDA). Windows PyTorch has no flash
    kernel, so local Windows runs must pass use_flash=False (fp32 attention).
    """
    context_size: int = 2048
    n_ensembles: int = 8
    temperature: float = 0.8
    permute_classes: bool = True
    seed: int = 0
    device: str | None = None
    use_flash: bool | None = None
    compile: bool = False
    inf_batch_size: int = 64
    normalizer: str = "standard"
    clip_sigma: float = 4.0
    faiss_metric: str = "l2"
    model_weight_path: str | None = None

    def __post_init__(self):
        for name in ("context_size", "n_ensembles", "inf_batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be positive")

    def inference_identity(self, resolved_device, resolved_flash):
        """Settings that can change predictions. Batch size and paths are excluded."""
        identity = {k: v for k, v in asdict(self).items()
                    if k not in {"inf_batch_size", "model_weight_path", "device", "use_flash"}}
        identity.update(device_type=str(resolved_device).split(":")[0],
                        use_flash=bool(resolved_flash),
                        precision="bf16/fp16 autocast" if resolved_flash else "fp32")
        return identity


@dataclass
class PredictionResult:
    """Probabilities follow query order; columns follow ``probability_classes``."""
    probabilities: np.ndarray
    probability_classes: tuple
    query_ids: list
    context_positions: np.ndarray
    context_row_ids: np.ndarray
    context_column_mask: np.ndarray
    latency_seconds: float
    peak_gpu_memory_bytes: int | None
    model_metadata: dict = field(default_factory=dict)


class TabularEncoder:
    """Original features -> one float column per feature (identity feature map).

    Keeping one encoded column per original feature lets alignment masks act on
    original feature indices directly. Numeric values keep their units (TabDPT
    scales internally). Categories become integer codes in sorted training
    order, as upstream's dataset loader does with sklearn's OrdinalEncoder.
    Categories absent from training become NaN and so follow TabDPT's native
    missing-value treatment; they are counted, never silently invented.
    """

    def fit(self, X, feature_types):
        """Learn the category vocabulary of each categorical column from training rows."""
        validate_frame(X, feature_types)
        self.columns_ = list(X.columns)
        self.feature_types_ = dict(feature_types)
        self.categories_ = {c: sorted(X[c].dropna().unique().tolist())
                            for c, kind in feature_types.items() if kind == "categorical"}
        return self

    def transform(self, X):
        """Encode features as floats: numeric unchanged, categories as training-vocabulary codes, unseen -> NaN."""
        if list(X.columns) != self.columns_:
            raise ValueError("Feature names/order differ from the training schema")
        validate_frame(X, self.feature_types_)
        out = np.empty(X.shape, dtype=float)
        unknown = {}
        for j, c in enumerate(self.columns_):
            if self.feature_types_[c] == "numeric":
                out[:, j] = X[c].to_numpy(dtype=float, na_value=np.nan)
            else:
                codes = {v: float(i) for i, v in enumerate(self.categories_[c])}
                values = X[c].to_numpy(dtype=object)
                present = pd.notna(values)
                mapped = np.array([codes.get(v, np.nan) if ok else np.nan
                                   for v, ok in zip(values, present)], dtype=float)
                unseen = int((present & np.isnan(mapped)).sum())
                if unseen:
                    unknown[c] = unseen
                out[:, j] = mapped
        self.last_unknown_counts_ = unknown
        return out

    def identity(self):
        return {"columns": self.columns_, "feature_types": self.feature_types_,
                "categories": self.categories_, "policy": CATEGORICAL_POLICY}


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _hf_revision(path):
    parts = Path(path).parts
    return parts[parts.index("snapshots") + 1] if "snapshots" in parts else None


class TabDPTBackbone:
    """Official TabDPT v1.1 classifier with fixed-context inference."""

    def __init__(self, config: BackboneConfig | None = None):
        import torch
        import tabdpt
        from tabdpt import TabDPTClassifier

        self.config = config or BackboneConfig()
        self.tabdpt_version = version("tabdpt")
        if not self.tabdpt_version.startswith(SUPPORTED_TABDPT_SERIES):
            raise RuntimeError(f"Paper-compatible TabDPT is {SUPPORTED_TABDPT_SERIES}*; "
                               f"installed {self.tabdpt_version}")
        cfg = self.config
        kwargs = dict(inf_batch_size=cfg.inf_batch_size, normalizer=cfg.normalizer,
                      missing_indicators=False, clip_sigma=cfg.clip_sigma,
                      feature_reduction="pca", faiss_metric=cfg.faiss_metric,
                      device=cfg.device, compile=cfg.compile,
                      model_weight_path=cfg.model_weight_path, verbose=False)
        if cfg.use_flash is not None:
            kwargs["use_flash"] = cfg.use_flash
        self.clf = TabDPTClassifier(**kwargs)
        self._torch = torch
        weights = Path(self.clf.path)
        n_parameters = sum(p.numel() for p in self.clf.model.parameters())
        self.metadata = {
            "model": "TabDPT",
            "tabdpt_version": self.tabdpt_version,
            "tabdpt_module_path": str(Path(tabdpt.__file__).parent),
            "model_code_commit": "layer6ai-labs/TabDPT-inference@" + KNOWN_TABDPT_COMMITS.get(
                self.tabdpt_version, f"tabdpt=={self.tabdpt_version}(commit unverified)"),
            "checkpoint_file": weights.name,
            "checkpoint_sha256": _sha256_file(weights),
            "checkpoint_hf_revision": _hf_revision(weights),
            "n_parameters": int(n_parameters),
            "model_config": {"n_layers": len(self.clf.model.transformer_encoder),
                             "embed_dim": self.clf.model.ninp,
                             "max_features": int(self.clf.max_features),
                             "max_classes": int(self.clf.max_num_classes)},
            "device": str(self.clf.device),
            "use_flash": bool(self.clf.use_flash),
            "compile": bool(self.clf.compile),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if str(self.clf.device).startswith("cuda") else None,
            "packages": {n: _version_or_none(n) for n in
                         ("numpy", "pandas", "scikit-learn", "faiss-cpu", "safetensors")},
        }
        self.metadata["checkpoint"] = (f"{CHECKPOINT_REPO}@{self.metadata['checkpoint_hf_revision']}:"
                                       f"{weights.name}:sha256={self.metadata['checkpoint_sha256']}")
        self.inference_identity = self.config.inference_identity(self.clf.device, self.clf.use_flash)

    # ------------------------------------------------------------------ fitting
    def fit(self, X_train, y_train, feature_types, classes):
        """Encode training features and labels and fit the official TabDPT estimator."""
        classes = tuple(classes)
        if len(classes) != 2 or len(set(classes)) != 2:
            raise ValueError("Require exactly two classes")
        if not isinstance(y_train, pd.Series) or not X_train.index.equals(y_train.index):
            raise ValueError("y_train must be a Series aligned with X_train")
        if not set(y_train) <= set(classes) or y_train.nunique() != 2:
            raise ValueError("Training labels must contain both known classes")
        self.encoder = TabularEncoder().fit(X_train, feature_types)
        X = self.encoder.transform(X_train)
        if X.shape[1] > self.clf.max_features:
            raise NotImplementedError("More features than TabDPT accepts: upstream PCA mixes "
                                      "features, so column-level context masks are undefined")
        # Integer label i means classes[i], so probability columns follow `classes`.
        y = np.array([classes.index(v) for v in y_train], dtype=np.int64)
        self.clf.fit(X, y)
        self.classes = classes
        self.columns = list(X_train.columns)
        self.train_row_ids = X_train.index.to_numpy(copy=True)
        # Model-space representation of a missing cell: upstream replaces it by the
        # training mean, then applies the fitted scaler (0 for "standard").
        fill = self.clf.imputer.statistics_[None, :]
        if self.clf.scaler is not None:
            fill = self.clf.scaler.transform(fill)
        if self.clf.normalizer == "quantile-uniform":
            fill = 2 * fill - 1
        self.missing_fill = fill[0].astype(np.float32)
        self.preprocessing = {
            "encoder": self.encoder.identity(),
            "training_ids_hash": fingerprint(self.train_row_ids.tolist()),
            "training_features_hash": fingerprint(X_train.to_json(orient="split", double_precision=15)),
            "training_labels_hash": fingerprint(list(map(str, y_train))),
            "classes": list(classes),
            "native_imputer": "sklearn SimpleImputer(strategy='mean'), fit on training rows",
            "imputer_statistics": self.clf.imputer.statistics_.tolist(),
            "normalizer": self.clf.normalizer,
            "scaler_mean": getattr(self.clf.scaler, "mean_", np.array([])).tolist(),
            "scaler_scale": getattr(self.clf.scaler, "scale_", np.array([])).tolist(),
            "missing_fill_model_space": self.missing_fill.tolist(),
        }
        return self

    def preprocessing_hash(self, extra=None):
        return fingerprint({**self.preprocessing, **(extra or {})})

    def _encode_queries(self, X_query):
        X = self.encoder.transform(X_query)
        if set(map(str, X_query.index)) & set(map(str, self.train_row_ids)):
            raise ValueError("Query row IDs overlap the training pool")
        return X

    # --------------------------------------------------------------- retrieval
    def retrieval_space(self, X_query):
        """Query features in upstream's retrieval space: mean-imputed and scaled."""
        X = self._encode_queries(X_query)
        self.clf._prepare_prediction(X)  # sets clf.X_test exactly as upstream does
        return np.asarray(self.clf.X_test, dtype=np.float64), dict(self.encoder.last_unknown_counts_)

    def native_knn_positions(self, X_query, context_size):
        """Upstream FAISS search (training rows only) for the given queries."""
        space, unknown = self.retrieval_space(X_query)
        return np.asarray(self.clf._get_faiss_knn_indices(space, context_size=int(context_size)),
                          dtype=np.int64), unknown

    # -------------------------------------------------------------- prediction
    def native_predict_proba(self, X_query):
        """Unmodified upstream prediction (for parity checks)."""
        cfg = self.config
        return self.clf.ensemble_predict_proba(
            self._encode_queries(X_query), n_ensembles=cfg.n_ensembles,
            temperature=cfg.temperature, context_size=cfg.context_size,
            permute_classes=cfg.permute_classes, seed=cfg.seed)

    def predict_proba_fixed(self, X_query, context_positions, context_column_mask=None):
        """Predict with given training positions per query, optionally masking context columns.

        context_column_mask[i, j] = True replaces feature j of every context row of
        query i by the native missing-value representation (training mean in
        model space), i.e. the value a missing training cell already receives.
        Natural context missingness was mean-filled by upstream fit() and stays so.
        Labels, query features and row order are never changed.
        """
        torch = self._torch
        X = self._encode_queries(X_query)
        positions = np.asarray(context_positions)
        n, d = X.shape
        if positions.ndim != 2 or positions.shape[0] != n or not positions.shape[1]:
            raise ValueError("context_positions must have shape [n_queries, context_size]")
        if not np.issubdtype(positions.dtype, np.integer):
            raise ValueError("context_positions must be integer training positions")
        if positions.min() < 0 or positions.max() >= len(self.train_row_ids):
            raise ValueError("context position outside the training partition")
        mask = np.zeros((n, d), bool) if context_column_mask is None else np.asarray(context_column_mask)
        if mask.dtype != bool or mask.shape != (n, d):
            raise ValueError("context_column_mask must be boolean [n_queries, n_features]")

        device = self.clf.device
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        probabilities = self._ensemble(X, positions, mask)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
            peak = int(torch.cuda.max_memory_allocated())
        else:
            peak = None
        latency = time.perf_counter() - start
        if not np.isfinite(probabilities).all():
            raise FloatingPointError("Non-finite TabDPT probabilities")
        # Upstream returns float32 softmax output; re-normalising after the float64
        # cast removes ~1e-7 rounding only (these are already probabilities).
        probabilities = probabilities.astype(np.float64)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        return PredictionResult(
            probabilities=probabilities, probability_classes=self.classes,
            query_ids=X_query.index.tolist(), context_positions=positions.copy(),
            context_row_ids=self.train_row_ids[positions], context_column_mask=mask.copy(),
            latency_seconds=latency, peak_gpu_memory_bytes=peak,
            model_metadata=dict(self.metadata))

    def _ensemble(self, X, positions, mask):
        """Mirror of upstream ensemble_predict_proba with fixed contexts."""
        from scipy.special import softmax
        from tabdpt.utils import generate_random_permutation

        cfg, C = self.config, len(self.classes)
        if cfg.n_ensembles == 1:
            return self._member(X, positions, mask, seed=cfg.seed, class_perm=None, logits=False)
        total = None
        for inner_seed in np.random.SeedSequence(cfg.seed).generate_state(cfg.n_ensembles):
            inner_seed = int(inner_seed)
            perm = (generate_random_permutation(C, inner_seed) if cfg.permute_classes
                    else self._torch.arange(C))
            inv_perm = np.argsort(perm)
            member = self._member(X, positions, mask, seed=inner_seed, class_perm=perm, logits=True)
            member = member[..., inv_perm]
            total = member if total is None else total + member
        logits = (total / cfg.n_ensembles)[..., :C] / cfg.temperature
        prob = softmax(logits, axis=-1)
        return prob / prob.sum(axis=-1, keepdims=True)

    def _member(self, X, positions, mask, *, seed, class_perm, logits):
        """Mirror of the retrieval branch of upstream predict_proba (v1.1.14)."""
        torch = self._torch
        from tabdpt.utils import generate_random_permutation, pad_x

        clf = self.clf
        with torch.no_grad():
            train_x, train_y, test_x = clf._prepare_prediction(X, class_perm=class_perm, seed=seed)
            feat_perm = generate_random_permutation(train_x.shape[1], seed) if seed is not None else None
            outputs = []
            for start in range(0, len(X), clf.inf_batch_size):
                end = min(len(X), start + clf.inf_batch_size)
                # Mask in original feature space, before upstream's feature permutation.
                X_nni, y_nni = self._gather(train_x, train_y, positions[start:end], mask[start:end])
                X_eval = test_x[start:end]
                if feat_perm is not None:
                    X_nni, X_eval = X_nni[..., feat_perm], X_eval[:, feat_perm]
                X_nni = pad_x(X_nni, clf.max_features).to(clf.device)
                X_eval = pad_x(X_eval.unsqueeze(1), clf.max_features).to(clf.device)
                pred = clf.model(x_src=torch.cat([X_nni, X_eval], dim=1),
                                 y_src=y_nni.to(clf.device).unsqueeze(-1), task="cls").float()
                if not logits:
                    pred = torch.nn.functional.softmax(pred[..., :clf.num_classes] / self.config.temperature, dim=-1)
                    pred /= pred.sum(axis=-1, keepdims=True)
                outputs.append(pred.squeeze(dim=0).reshape(end - start, -1))
            return torch.cat(outputs, dim=0).detach().cpu().float().numpy()

    def _gather(self, train_x, train_y, positions, mask):
        torch = self._torch
        idx = torch.as_tensor(positions, device=train_x.device)
        fill = torch.as_tensor(self.missing_fill, device=train_x.device)
        mask_t = torch.as_tensor(mask, device=train_x.device)
        return torch.where(mask_t[:, None, :], fill, train_x[idx]), train_y[idx]

    def model_space_context(self, X_query, context_positions, context_column_mask=None):
        """Inspection helper: the exact (unpermuted, unpadded) arrays given to the model.

        Returns context features [n, k, d], context labels [n, k] and query features
        [n, d] after upstream imputation/scaling and the adapter's context mask.
        """
        X = self._encode_queries(X_query)
        positions = np.asarray(context_positions)
        mask = (np.zeros(X.shape, bool) if context_column_mask is None
                else np.asarray(context_column_mask))
        with self._torch.no_grad():
            train_x, train_y, test_x = self.clf._prepare_prediction(X)
            ctx_x, ctx_y = self._gather(train_x, train_y, positions, mask)
        return ctx_x.cpu().numpy(), ctx_y.cpu().numpy(), test_x.cpu().numpy()


def _version_or_none(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def full_context_positions(n_queries, n_train):
    """Upstream behaviour when context_size >= n_train: every training row, in order."""
    return np.tile(np.arange(n_train, dtype=np.int64), (n_queries, 1))
