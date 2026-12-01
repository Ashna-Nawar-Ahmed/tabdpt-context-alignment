"""Offline contract exercise. All predictions and contexts are explicitly mock."""
import argparse
import json
from pathlib import Path

import numpy as np
from tabdpt_ext.contracts import fingerprint
from tabdpt_ext.fixtures import integration_fixture
from tabdpt_ext.missingness import generate_missingness, save_missingness
from tabdpt_ext.imputation import TrainPoolImputer
from tabdpt_ext.evaluation import (classification_metrics, make_result_record, write_results,
                                   paired_deltas, aggregate_seeds, plot_paired_deltas)


def main():
    """Run the synthetic fixture through masking, imputation and evaluation with dummy predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/mock_smoke")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    fixture = integration_fixture()
    train, queries = fixture["X_train"], fixture["X_query_clean"]
    classes = fixture["classes"]
    labels = np.array([classes[0], classes[1], classes[0], classes[1]])
    # Deliberately constant dummy predictions; no model quality claims.
    probabilities = np.full((4, 2), .5)
    metrics = classification_metrics(labels, probabilities, classes=classes, probability_classes=classes)
    records = []
    for seed in (0, 1, 2):
        masks = generate_missingness(queries, queries.notna().to_numpy(), "mcar", .3, seed)
        save_missingness(masks, out / f"masks_{seed}.npz")
        variants = {"M1": masks.X_masked}
        for method, implementation in [("I1", "median_mode"), ("I2", "knn")]:
            imputer = TrainPoolImputer(implementation).fit(train, fixture["feature_types"])
            variants[method] = imputer.transform(masks.X_masked)
            assert not variants[method].isna().any().any()
            observed = masks.X_masked.notna().to_numpy()
            np.testing.assert_array_equal(variants[method].to_numpy()[observed],
                                          masks.X_masked.to_numpy()[observed])
        metadata = {"dataset": "MOCK_FIXTURE", "openml_id": "NOT_OPENML", "openml_version": "NOT_OPENML",
                    "source_sha256": fingerprint("synthetic fixture v0.1"), "protocol": "mock_only",
                    "preprocessing_policy": "fixture", "split_seed": 0,
                    "split_hash": fingerprint({"train": train.index.tolist(), "test": queries.index.tolist()}),
                    "checkpoint": "NO_MODEL", "model_code_commit": "NO_MODEL",
                    "experiment_code_commit": "MOCK_NOT_A_REAL_RUN", "preprocessing_hash": fingerprint("none"),
                    "inference_config_hash": fingerprint("dummy_p=0.5"), **masks.metadata}
        for method in variants:
            records.append(make_result_record(metadata, method=method, query_ids=queries.index,
                                              y_true=labels, classes=classes,
                                              context_row_ids=fixture["context_row_ids"], metrics=metrics))
    write_results(records, out / "mock_results.jsonl")
    paired = paired_deltas(records)
    summary = aggregate_seeds(paired)
    paired.to_csv(out / "mock_paired.csv", index=False)
    summary.to_csv(out / "mock_summary.csv", index=False)
    if args.plot:
        plot_paired_deltas(summary, out / "mock_auc.png")
    print(json.dumps({"status": "passed", "kind": "MOCK ONLY: no TabDPT inference",
                      "records": len(records), "paired_records": len(paired), "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
