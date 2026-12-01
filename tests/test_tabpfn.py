"""Offline tests: masks, leakage boundaries, ordering, artifacts and stage gates."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from tabdpt_ext.tabpfn_adapter import TabPFNComparison, mask_groups, smoke_parity
from tabdpt_ext.contracts import RawDataset
from tabdpt_ext.data import prepare_dataset
from tabdpt_ext.preparation import prepare_grid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_tabpfn as runner


class FakeClassifier:
    fits = []
    def fit(self, X, y):
        self.X = X.copy()
        self.classes_ = np.array(["yes", "no"])
        self.fits.append((X.copy(), y.copy()))
        return self

    def predict_proba(self, Q):
        available = ~np.isnan(self.X).all(axis=0)
        p = .2 + .6 / (1 + np.exp(-np.nan_to_num(Q[:, available]).sum(axis=1) / 100))
        return np.column_stack([p, 1-p])


def numeric_fixture(name, split_seed, preprocessing_policy, **kwargs):
    n = 80
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.uniform(10, 100, (n, 8)),
        columns=["preg", "plas", "pres", "skin", "insu", "mass", "pedi", "age"],
        index=pd.Index([f"row:{i}" for i in range(n)], name="row_id"))
    X.loc[X.index[::4], "insu"] = 0
    y = pd.Series(["no", "yes"] * (n//2), index=X.index, name="target")
    raw = RawDataset(X, y, {c: "numeric" for c in X},
        {"dataset": name, "openml_id": 37, "openml_version": 1, "source_sha256": "fixture"})
    return prepare_dataset(raw, split_seed=split_seed, preprocessing_policy=preprocessing_policy)


class TabPFNAdapterTests(unittest.TestCase):
    def setUp(self):
        FakeClassifier.fits = []
        self.X = pd.DataFrame({"a": [1., 2., 3., 4.], "b": [2., np.nan, 4., 5.]},
                              index=["t0", "t1", "t2", "t3"])
        self.y = pd.Series(["no", "yes", "no", "yes"], index=self.X.index)
        self.Q = pd.DataFrame({"a": [np.nan, 9., np.nan], "b": [4., np.nan, 6.]},
                              index=["q0", "q1", "q2"])
        self.mask = self.Q.isna().to_numpy()
        self.adapter = TabPFNComparison(FakeClassifier, self.X, self.y, ("no", "yes"))

    def test_m3_exact_columns_and_training_labels_only(self):
        result = self.adapter.predict(self.Q, self.mask, "M3")
        self.assertEqual(result.n_context_fits, 2)
        np.testing.assert_array_equal(result.context_column_mask, self.mask)
        for X, y in FakeClassifier.fits:
            self.assertEqual(X.shape, self.X.shape)
            np.testing.assert_array_equal(y, self.y)
            selected = np.isnan(X).all(axis=0)
            self.assertEqual(selected.sum(), 1)
            np.testing.assert_array_equal(X[:, ~selected], self.X.to_numpy()[:, ~selected])

    def test_input_and_training_copies_not_mutated(self):
        train, query = self.X.copy(), self.Q.copy()
        self.adapter.predict(self.Q, self.mask, "M3")
        assert_frame_equal(self.X, train)
        assert_frame_equal(self.Q, query)
        self.X.iloc[0, 0] = 999
        self.assertEqual(self.adapter.X.iloc[0, 0], 1)

    def test_class_order_and_probability_values(self):
        p = self.adapter.predict(self.Q, self.mask, "M1").probabilities
        positive = .2 + .6 / (1 + np.exp(-np.nan_to_num(self.Q.to_numpy()).sum(1) / 100))
        np.testing.assert_allclose(p[:, 1], positive)
        self.assertEqual(len(FakeClassifier.fits), 1)

    def test_group_order_batch_and_zero_alignment_parity(self):
        result = smoke_parity(self.adapter, self.Q, self.Q.fillna(2), self.mask)
        self.assertTrue(all(v == 0 for k, v in result.items() if k != "tolerance"))

    def test_repairs_preserve_context_and_do_not_donate(self):
        for method in ("I1", "I2"):
            self.adapter.predict(self.Q.fillna(3), self.mask, method)
            np.testing.assert_array_equal(FakeClassifier.fits[-1][0], self.X)
        self.assertTrue(all(len(y) == len(self.y) for _, y in FakeClassifier.fits))

    def test_reject_overlap_schema_masks_and_all_missing(self):
        bad = self.Q.copy()
        bad.index = ["t0", "q1", "q2"]
        cases = [(bad, self.mask, "M1"), (self.Q[["b", "a"]], self.mask, "M1"),
                 (self.Q, self.mask.astype(int), "M3"), (self.Q, ~self.mask, "M3"),
                 (self.Q, self.mask, "I1"), (self.Q, self.mask, "bogus"),
                 (self.Q * np.nan, np.ones_like(self.mask), "M3")]
        for Q, mask, method in cases:
            with self.subTest(method=method), self.assertRaises(ValueError):
                self.adapter.predict(Q, mask, method)

    def test_reject_training_label_misalignment(self):
        with self.assertRaises(ValueError):
            TabPFNComparison(FakeClassifier, self.X, self.y.iloc[::-1], ("no", "yes"))

    def test_invalid_probabilities_rejected(self):
        with patch.object(FakeClassifier, "predict_proba", return_value=np.array([[2., -1.]]*3)):
            with self.assertRaisesRegex(ValueError, "invalid probabilities"):
                self.adapter.predict(self.Q, self.mask, "M1")

    def test_mask_groups_do_not_merge_different_columns(self):
        groups = mask_groups(self.mask)
        self.assertEqual([rows.tolist() for _, rows in groups], [[1], [0, 2]])
        with self.assertRaises(ValueError):
            mask_groups(self.mask.astype(int))

    def test_m2_equal_budget_observed_columns_and_no_query_changes(self):
        q = pd.concat([self.Q] * 10, ignore_index=True)
        q.index = [f"q{i}" for i in range(len(q))]
        mask = q.isna().to_numpy()
        before = q.copy(deep=True)
        result = self.adapter.predict(q, mask, "M2")
        np.testing.assert_array_equal(result.context_column_mask.sum(1), mask.sum(1))
        self.assertTrue((result.context_column_mask & ~mask).any())
        assert_frame_equal(q, before)
        for context, labels in FakeClassifier.fits:
            np.testing.assert_array_equal(labels, self.y)
            selected = np.isnan(context).all(axis=0)
            self.assertEqual(int(selected.sum()), 1)
            np.testing.assert_array_equal(context[:, ~selected], self.X.to_numpy()[:, ~selected])

    def test_m2_row_order_batch_and_zero_budget_parity(self):
        a = self.adapter.predict(self.Q, self.mask, "M2")
        b = self.adapter.predict(self.Q.iloc[::-1], self.mask[::-1], "M2")
        np.testing.assert_array_equal(a.context_column_mask, b.context_column_mask[::-1])
        np.testing.assert_array_equal(a.probabilities, b.probabilities[::-1])
        singles = [self.adapter.predict(self.Q.iloc[i:i+1], self.mask[i:i+1], "M2")
                   for i in range(len(self.Q))]
        np.testing.assert_array_equal(a.probabilities, np.concatenate([s.probabilities for s in singles]))
        q = self.Q.fillna(2)
        zero = np.zeros(q.shape, dtype=bool)
        np.testing.assert_array_equal(self.adapter.predict(q, zero, "M1").probabilities,
                                      self.adapter.predict(q, zero, "M2").probabilities)

    def test_m2_rejects_wrong_and_fully_missing_query_masks(self):
        with self.assertRaises(ValueError):
            self.adapter.predict(self.Q, ~self.mask, "M2")
        with self.assertRaises(ValueError):
            self.adapter.predict(self.Q * np.nan, np.ones_like(self.mask), "M2")

    def test_gpu_measurement_boundaries_and_cpu_null(self):
        events = []
        cuda = SimpleNamespace(synchronize=lambda: events.append("sync"),
            reset_peak_memory_stats=lambda: events.append("reset"),
            max_memory_allocated=lambda: 12345)
        def factory():
            events.append("fit_start")
            return FakeClassifier()
        factory.device = "cuda"
        gpu_adapter = TabPFNComparison(factory, self.X, self.y, ("no", "yes"))
        with patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda)}):
            result = gpu_adapter.predict(self.Q, self.mask, "M1")
        self.assertEqual(events, ["sync", "reset", "fit_start", "sync"])
        self.assertEqual(result.peak_gpu_memory_bytes, 12345)
        self.assertIsNone(self.adapter.predict(self.Q, self.mask, "M1").peak_gpu_memory_bytes)


class TabPFNRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = json.loads((ROOT / "configs/preparation_validation.json").read_text())
        self.config["datasets"] = ["diabetes"]
        with patch("tabdpt_ext.preparation.load_dataset", side_effect=numeric_fixture):
            prepare_grid(self.config, self.root / "val", progress=None)
            prepare_grid({**self.config, "query_split": "test"}, self.root / "test", progress=None)
        for name, value in [("code_state", {"dirty": False, "commit": "offline-test"}),
                            ("verify_runtime", {"fixture": True}), ("model_factory", FakeClassifier)]:
            p = patch.object(runner, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)

    def call(self, stage, *, prerequisite=None, output=None, reverse=False):
        args = ["--stage", stage, "--prepared", str(self.root / ("test" if stage == "test" else "val")),
                "--checkpoint", "unused-in-offline-test", "--output", str(output or self.root / stage)]
        if prerequisite:
            args += ["--prerequisite", str(prerequisite)]
        if reverse:
            args += ["--reverse-method-order"]
        # Expected fixture failures should not look like real GPU failures in
        # the unit-test log. unittest still reports assertion errors normally.
        with contextlib.redirect_stdout(io.StringIO()):
            return runner.main(args)

    def test_complete_stage_chain_resume_and_test_gate(self):
        with self.assertRaisesRegex(ValueError, "previous stage"):
            self.call("test")
        self.call("smoke")
        smoke = self.root / "smoke/COMPLETE.json"
        with self.assertRaisesRegex(ValueError, "Expected validation"):
            self.call("test", prerequisite=smoke)
        self.call("validation", prerequisite=smoke)
        val = self.root / "validation/COMPLETE.json"
        self.call("test", prerequisite=val, output=self.root / "test_runs")
        done = json.loads((self.root / "test_runs/COMPLETE.json").read_text())
        self.assertEqual((done["n_conditions"], done["n_records"]), (18, 108))
        records = [json.loads(s) for s in (self.root / "test_runs/results.jsonl").read_text().splitlines()]
        controls = [r for r in records if r["method"] == "M2"]
        self.assertEqual(len(controls), 18)
        self.assertTrue(all(r["m2_seed"] == 0 and r["m2_candidates"] == "all_features" for r in controls))
        with patch.object(runner, "run_condition", side_effect=AssertionError("should resume")):
            self.call("validation", prerequisite=smoke)

    def test_query_labels_read_only_after_predictions(self):
        original = runner.load_evaluation
        calls = []
        def checked(root, manifest, key, ids):
            calls.append(key)
            if key == "query_y":
                self.assertGreaterEqual(len(FakeClassifier.fits), 6)
            return original(root, manifest, key, ids)
        FakeClassifier.fits = []
        with patch.object(runner, "load_evaluation", side_effect=checked):
            self.call("smoke")
        self.assertEqual(calls, ["query_reference_X", "query_y"])

    def test_full_validation_repeat_under_reverse_order(self):
        from check_tabpfn_repeat import check
        self.call("smoke")
        smoke = self.root / "smoke/COMPLETE.json"
        self.call("validation", prerequisite=smoke)
        self.call("validation", prerequisite=smoke, output=self.root / "repeat", reverse=True)
        result = check(self.root / "validation", self.root / "repeat")
        self.assertEqual(result["status"], "passed")
        self.assertTrue(all(x == 0 for x in result["max_probability_difference_by_method"].values()))
        # Corruption cannot be passed off as a successful repeated execution.
        prediction = next((self.root / "repeat").glob("*/M3.json"))
        prediction.write_text("{}")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            check(self.root / "validation", self.root / "repeat")

    def test_repeat_verifier_rejects_self_comparison(self):
        from check_tabpfn_repeat import check
        with self.assertRaisesRegex(ValueError, "separate"):
            check(self.root / "validation", self.root / "validation")

    def test_reverse_order_not_allowed_for_test(self):
        with self.assertRaisesRegex(ValueError, "validation only"):
            self.call("test", reverse=True)

    def test_tampered_predictions_and_changed_code_rejected(self):
        self.call("smoke")
        completion = self.root / "smoke/COMPLETE.json"
        with patch.object(runner, "code_state", return_value={"dirty": False, "commit": "changed"}):
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                self.call("validation", prerequisite=completion)
        prediction = next((self.root / "smoke").glob("*/M1.json"))
        prediction.write_text("{}")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            self.call("validation", prerequisite=completion)

    def test_incomplete_grid_and_wrong_split_rejected(self):
        with self.assertRaises(ValueError):
            runner.plan(self.root / "test", "validation")
        path = self.root / "val/index.json"
        obj = json.loads(path.read_text()); obj["conditions"].pop()
        path.write_text(json.dumps(obj))
        with self.assertRaises(ValueError):
            runner.plan(self.root / "val", "validation")

    def test_failure_retained_and_no_completion_marker(self):
        with patch.object(FakeClassifier, "predict_proba", side_effect=RuntimeError("fixture failure")):
            with self.assertRaisesRegex(RuntimeError, "Failed methods recorded"):
                self.call("smoke")
        self.assertFalse((self.root / "smoke/COMPLETE.json").exists())
        records = [json.loads(s) for s in next((self.root / "smoke").glob("*/results.jsonl")).read_text().splitlines()]
        self.assertEqual(len(records), 6)
        self.assertTrue(all(r["status"] == "failed" for r in records))
        with self.assertRaisesRegex(FileExistsError, "Partial condition"):
            self.call("smoke")


if __name__ == "__main__":
    unittest.main()
