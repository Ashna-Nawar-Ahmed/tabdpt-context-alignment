import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

from tabdpt_ext.evaluation import (PAIR_KEYS, classification_metrics, make_result_record,
                                   paired_deltas, aggregate_seeds, write_results)


def metrics():
    return classification_metrics(["no", "yes"], [[.8, .2], [.1, .9]],
                                  classes=("no", "yes"), probability_classes=("no", "yes"))


def record(method="M1", seed=0, **overrides):
    meta = dict.fromkeys(PAIR_KEYS, "fixture")
    meta.update(mask_seed=seed, requested_rate=.3, split_seed=42, mask_hash=f"mask:{seed}")
    meta.update(overrides)
    return make_result_record(meta, method=method, query_ids=["q0", "q1"], y_true=["no", "yes"],
                              classes=["no", "yes"], context_row_ids=[["t0", "t1"], ["t0", "t1"]], metrics=metrics())


class EvaluationTests(unittest.TestCase):
    def test_known_metrics_and_logloss(self):
        m = metrics()
        self.assertEqual(m["roc_auc"], 1)
        self.assertEqual(m["balanced_accuracy"], 1)
        self.assertEqual(m["accuracy"], 1)
        self.assertAlmostEqual(m["log_loss"], -(np.log(.8) + np.log(.9)) / 2)

    def test_explicit_probability_order(self):
        m = classification_metrics(["no", "yes"], [[.2, .8], [.9, .1]],
                                   classes=("no", "yes"), probability_classes=("yes", "no"))
        self.assertEqual(m, metrics())

    def test_single_class_explicit_undefined(self):
        m = classification_metrics(["no"], [[.8, .2]], classes=("no", "yes"),
                                   probability_classes=("no", "yes"))
        self.assertIsNone(m["roc_auc"])
        self.assertIsNone(m["balanced_accuracy"])
        self.assertAlmostEqual(m["log_loss"], -np.log(.8))

    def test_unknown_target_and_duplicate_probability_class_rejected(self):
        with self.assertRaises(ValueError):
            classification_metrics(["unknown"], [[.8, .2]], classes=("no", "yes"),
                                   probability_classes=("no", "yes"))
        with self.assertRaises(ValueError):
            classification_metrics(["no"], [[.8, .2]], classes=("no", "yes"),
                                   probability_classes=("no", "no"))

    def test_bad_probabilities_and_unknown_classes_rejected(self):
        for p in [[[.8, .8], [.1, .9]], [[np.nan, .2], [.1, .9]], [[-1, 2], [.1, .9]]]:
            with self.assertRaises(ValueError):
                classification_metrics(["no", "yes"], p, classes=("no", "yes"), probability_classes=("no", "yes"))

    def test_pairing_and_seed_aggregation(self):
        rows = []
        for seed, delta in enumerate([.1, .3]):
            base, method = record(seed=seed), record("M3", seed)
            base["roc_auc"] = .5
            method["roc_auc"] = .5 + delta
            rows.extend([base, method])
        paired = paired_deltas(rows)
        summary = aggregate_seeds(paired)
        auc = summary[summary.metric == "roc_auc"].iloc[0]
        self.assertAlmostEqual(auc.mean_delta, .2)
        self.assertAlmostEqual(auc.sd_delta, np.std([.1, .3], ddof=1))
        self.assertEqual(auc.n_valid, 2)

    def test_mismatched_context_mask_target_or_duplicates_rejected(self):
        for key in ["context_ids_hash", "mask_hash", "target_hash", "query_ids_hash", "checkpoint"]:
            bad = record("M3")
            bad[key] = "different"
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                paired_deltas([record(), bad])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            paired_deltas([record(), record(), record("M3")])

    def test_missing_condition_not_silently_dropped(self):
        with self.assertRaises(ValueError):
            paired_deltas([record(), record(seed=1), record("M3")])

    def test_failed_runs_retained_and_m0_excluded(self):
        bad = record("I2")
        bad.update(status="failed", error="fixture failure", roc_auc=None)
        pairs = paired_deltas([record(), bad, record("M0", checkpoint="other")])
        self.assertEqual(len(pairs), 1)
        summary = aggregate_seeds(pairs)
        self.assertTrue((summary.n_failed == 1).all())
        self.assertTrue((summary.n_valid == 0).all())

    def test_json_nulls_and_missing_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results.jsonl"
            write_results([record()], path)
            saved = json.loads(path.read_text())
            self.assertIsNone(saved["peak_gpu_memory_bytes"])
        with self.assertRaises(ValueError):
            make_result_record({}, method="M1", query_ids=["q0", "q1"], y_true=["no", "yes"],
                               classes=["no", "yes"], context_row_ids=[["t0"], ["t0"]], metrics=metrics())


if __name__ == "__main__":
    unittest.main()
