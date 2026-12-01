"""Download one pinned OpenML dataset, audit splits and save masks (no model)."""
import argparse
import json
from pathlib import Path

from tabdpt_ext.data import DATASETS, load_dataset, save_split_manifest
from tabdpt_ext.missingness import generate_missingness, save_missingness
from tabdpt_ext.imputation import TrainPoolImputer


def main():
    """Prepare one dataset split and one missingness condition, and save the audit files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="diabetes")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--mask-seed", type=int, default=0)
    parser.add_argument("--rate", type=float, default=.3)
    parser.add_argument("--mechanism", choices=["mcar", "shared_columns"], default="mcar")
    parser.add_argument("--expected-version")
    parser.add_argument("--output", default="results/data_audit")
    args = parser.parse_args()
    policy = "pima_clean" if args.dataset == "diabetes" else "as_provided"
    bundle = load_dataset(args.dataset, args.split_seed, policy, expected_version=args.expected_version)
    out = Path(args.output) / args.dataset / f"split_{args.split_seed}" / f"{args.mechanism}_{args.rate}_seed_{args.mask_seed}"
    save_split_manifest(bundle, out / "split_manifest.json")
    result = generate_missingness(bundle.test.X, ~bundle.test.natural_missing_mask,
                                 args.mechanism, args.rate, args.mask_seed)
    save_missingness(result, out / "masks.npz")
    status = {}
    for method in ("median_mode", "knn"):
        imputer = TrainPoolImputer(method).fit(bundle.train.X, bundle.feature_types)
        repaired = imputer.transform(result.X_masked)
        status[method] = {"remaining_missing": int(repaired.isna().sum().sum()),
                          "train_feature_hash": imputer.train_feature_hash_}
    audit = {"dataset": args.dataset, "source_sha256": bundle.metadata["source_sha256"],
             "split_sizes": {s: len(getattr(bundle, s).X) for s in ("train", "val", "test")},
             "pima_audit": bundle.metadata["pima_audit"], "missingness": result.metadata,
             "imputation": status, "model_run": False}
    (out / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
