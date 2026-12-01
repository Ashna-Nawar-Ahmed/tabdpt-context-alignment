"""E1: attempt the TabDPT paper's Table 2 Diabetes few-shot result (72.01%).

Independent of the extension experiment: raw OpenML Diabetes (ID 37, zeros
kept), not the cleaned Pima data or the 60/20/20 extension split.

Protocol (TabDPT NeurIPS 2025, Sec. 4.6, which adopts STUNT's 10-shot setup):
- 80% train / 20% test (STUNT); only 10 labeled rows per class in train, the
  rest of train is unlabeled; min-max scaling for non-income datasets (STUNT).
- Self-training as in the paper and the official implementation
  (TabDPT-inference main: src/tabdpt/self_training.py, examples/few_shot_example.py):
  predict the unlabeled rows with the 10-shot context, keep the top-1000 most
  confident (global selection), refit on shots + pseudo-labels, predict test.
- Paper: 50 seeds. Default here: 5 seeds, i.e. a partial reproduction.

Details the paper/STUNT do not publish (split code, shot sampler, few-shot
ensemble/context settings) are filled with the choices below and recorded as
deviations in run.json and docs/tabdpt.md (section 9).

Example:
    python scripts/reproduce_table2.py --output results/e1_table2/seeds0-4 --device cuda --no-flash
"""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
import platform
import sys
import time

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from tabdpt_ext.backbone import KNOWN_TABDPT_COMMITS, _sha256_file
from tabdpt_ext.contracts import fingerprint
from tabdpt_ext.data import load_raw_dataset

PAPER_TARGET = {"dataset": "diabetes", "accuracy_percent": 72.01, "seeds": 50, "shots_per_class": 10,
                "method": "TabDPT (semi)", "source": "TabDPT NeurIPS 2025 Table 2 (arXiv:2410.18164v3)"}
DEVIATIONS = [
    "Seeds: --seeds (default 5) instead of the paper's 50.",
    "Split: STUNT states 80/20 train/test but publishes no Diabetes split code; we draw a "
    "non-stratified 80/20 split with random_state=seed, so the test set changes per seed.",
    "Shots: sampler unpublished; we draw 10 rows per class from train with "
    "numpy default_rng(seed), as in TabDPT's official few_shot_example.py.",
    "Few-shot inference settings unstated in the paper; we use the official defaults "
    "(8 ensemble members, temperature 0.8, context_size 2048, class permutation).",
    "Self-training: official TabDPTSelfTrainingClassifier targets the v1.3 API; the same "
    "algorithm (global top-n_pseudo, n_pseudo=1000) is re-implemented here on tabdpt 1.1.*.",
    "Unlabeled pool = all non-shot training rows (594 < 1000), so every unlabeled row is "
    "pseudo-labeled; STUNT's 20% pseudo-validation hold-out applies to STUNT only.",
    "Min-max scaling is fitted on the training split (STUNT); TabDPT then standardises again, "
    "so this is an affine no-op up to floating point.",
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", required=True, help="new or empty directory")
    p.add_argument("--seeds", type=int, default=5, help="seeds 0..N-1 (paper: 50)")
    p.add_argument("--shots", type=int, default=10)
    p.add_argument("--n-pseudo", type=int, default=1000)
    p.add_argument("--n-ensembles", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--context-size", type=int, default=2048)
    p.add_argument("--device", default=None)
    p.add_argument("--no-flash", action="store_true", help="fp32 attention (required on Windows)")
    p.add_argument("--weights", default=None, help="local tabdpt1_1.safetensors")
    p.add_argument("--cache-dir", default="data/openml")
    return p.parse_args(argv)


def few_shot_labels(y, shots, seed):
    """Official few_shot_example.py sampler: shots per class, rest marked -1."""
    rng = np.random.default_rng(seed)
    y_few = np.full_like(y, -1)
    for c in np.unique(y):
        y_few[rng.permutation(np.flatnonzero(y == c))[:shots]] = c
    return y_few


def self_train(model, X, y_few, args, seed):
    """Algorithm of upstream TabDPTSelfTrainingClassifier.fit (selection='global')."""
    labelled = y_few != -1
    unlabelled = np.flatnonzero(~labelled)
    model.fit(X[labelled], y_few[labelled])
    proba = model.ensemble_predict_proba(X[unlabelled], n_ensembles=args.n_ensembles,
                                         temperature=args.temperature,
                                         context_size=args.context_size, seed=seed)
    predicted, confidence = proba.argmax(axis=1), proba.max(axis=1)
    kept = np.argsort(-confidence)[:args.n_pseudo]
    pseudo_idx, pseudo_y = unlabelled[kept], predicted[kept].astype(y_few.dtype)
    model.fit(np.concatenate([X[labelled], X[pseudo_idx]]), np.concatenate([y_few[labelled], pseudo_y]))
    return pseudo_idx, pseudo_y


def predict(model, X, args, seed):
    """Predicted class indices from TabDPT's ensemble with the configured settings."""
    return model.ensemble_predict_proba(X, n_ensembles=args.n_ensembles, temperature=args.temperature,
                                        context_size=args.context_size, seed=seed).argmax(axis=1)


def main(args):
    """Run all seeds and write per_seed.jsonl and run.json (summary, deviations, provenance)."""
    import torch
    from tabdpt import TabDPTClassifier

    tabdpt_version = version("tabdpt")
    if not tabdpt_version.startswith("1.1."):
        raise RuntimeError(f"Paper reproduction requires tabdpt==1.1.*, found {tabdpt_version}")
    out = Path(args.output)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"Output must be a new or empty directory: {out}")
    out.mkdir(parents=True, exist_ok=True)

    raw = load_raw_dataset("diabetes", cache_dir=args.cache_dir)  # zeros kept: no Pima cleaning
    if raw.X.isna().any().any() or set(raw.feature_types.values()) != {"numeric"}:
        raise ValueError("Expected raw Diabetes with 8 complete numeric features")
    X_all = raw.X.to_numpy(dtype=float)
    classes = sorted(raw.y.unique())
    y_all = np.array([classes.index(v) for v in raw.y], dtype=np.int64)

    kwargs = dict(device=args.device, compile=False, verbose=False, model_weight_path=args.weights)
    if args.no_flash:
        kwargs["use_flash"] = False
    model = TabDPTClassifier(**kwargs)  # one checkpoint load, refitted per seed

    rows = []
    for seed in range(args.seeds):
        start = time.perf_counter()
        train, test = train_test_split(np.arange(len(y_all)), test_size=0.2, random_state=seed)
        train, test = np.sort(train), np.sort(test)
        scaler = MinMaxScaler().fit(X_all[train])
        X_train, X_test = scaler.transform(X_all[train]), scaler.transform(X_all[test])
        y_train, y_test = y_all[train], y_all[test]
        y_few = few_shot_labels(y_train, args.shots, seed)
        labelled = y_few != -1

        model.fit(X_train[labelled], y_train[labelled])
        baseline = accuracy_score(y_test, predict(model, X_test, args, seed))
        pseudo_idx, pseudo_y = self_train(model, X_train, y_few, args, seed)
        semi = accuracy_score(y_test, predict(model, X_test, args, seed))
        row = {"seed": seed, "n_train": len(train), "n_test": len(test),
               "n_labelled": int(labelled.sum()), "n_unlabelled": int((~labelled).sum()),
               "n_pseudo": len(pseudo_idx),
               "pseudo_label_accuracy": float(accuracy_score(y_train[pseudo_idx], pseudo_y)),
               "accuracy_10shot_only": float(baseline), "accuracy_semi": float(semi),
               "shot_row_ids": raw.X.index[train[labelled]].tolist(),
               "test_ids_hash": fingerprint(raw.X.index[test].tolist()),
               "seconds": time.perf_counter() - start}
        rows.append(row)
        print(f"seed {seed}: 10-shot {baseline:.4f}  semi {semi:.4f}  "
              f"pseudo-acc {row['pseudo_label_accuracy']:.4f}", flush=True)
        with (out / "per_seed.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")

    semi = np.array([r["accuracy_semi"] for r in rows]) * 100
    base = np.array([r["accuracy_10shot_only"] for r in rows]) * 100
    summary = {
        "paper_target": PAPER_TARGET,
        "n_seeds": len(rows),
        "accuracy_semi_mean": float(semi.mean()),
        "accuracy_semi_sd": float(semi.std(ddof=1)) if len(rows) > 1 else None,
        "accuracy_10shot_only_mean": float(base.mean()),
        "accuracy_10shot_only_sd": float(base.std(ddof=1)) if len(rows) > 1 else None,
        "difference_from_paper_points": float(semi.mean() - PAPER_TARGET["accuracy_percent"]),
        "status": "partial reproduction attempt (protocol details unpublished; see deviations)",
    }
    run = {"summary": summary, "deviations": DEVIATIONS, "args": vars(args), "argv": sys.argv,
           "dataset": raw.metadata, "classes": classes,
           "model": {"tabdpt_version": tabdpt_version, "checkpoint_file": Path(model.path).name,
                     "checkpoint_sha256": _sha256_file(model.path),
                     "model_code_commit": KNOWN_TABDPT_COMMITS.get(tabdpt_version),
                     "device": str(model.device), "use_flash": bool(model.use_flash),
                     "torch": torch.__version__, "cuda": torch.version.cuda},
           "python": platform.python_version(),
           "packages": {n: version(n) for n in ("numpy", "pandas", "scikit-learn", "faiss-cpu")}}
    (out / "run.json").write_text(json.dumps(run, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(parse_args())
