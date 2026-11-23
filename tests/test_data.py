import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from tabdpt_ext.contracts import RawDataset
from tabdpt_ext.data import (apply_diabetes_policy, prepare_dataset,
                             load_raw_dataset, save_split_manifest)


def pima_frame(n=60):
    return pd.DataFrame({"preg": np.arange(n) % 3, "plas": [0., 120.] * (n // 2),
                         "pres": 70., "skin": 20., "insu": 90., "mass": 25.,
                         "pedi": .4, "age": 40.}, index=[f"row:{i}" for i in range(n)])


class DataTests(unittest.TestCase):
    def test_raw_unchanged(self):
        X = pima_frame()
        raw, audit = apply_diabetes_policy(X, "paper_raw")
        assert_frame_equal(X, raw)
        self.assertIsNot(X, raw)
        self.assertEqual(audit["converted_zero_counts"], {})

    def test_only_designated_zeros(self):
        X = pima_frame()
        X.iloc[0] = 0
        out, audit = apply_diabetes_policy(X, "pima_clean")
        self.assertEqual(out.iloc[0].isna().sum(), 5)
        for c in ["preg", "pedi", "age"]:
            self.assertEqual(out.iloc[0][c], 0)
        self.assertEqual(audit["converted_zero_counts"]["plas"], 30)
        self.assertEqual(X.iloc[0].isna().sum(), 0)

    def test_long_aliases_and_existing_nan(self):
        X = pima_frame().rename(columns=dict(plas="Glucose", pres="BloodPressure",
                                            skin="SkinThickness", insu="Insulin", mass="BMI"))
        X.iloc[1, 1] = np.nan
        out, _ = apply_diabetes_policy(X, "pima_clean")
        self.assertTrue(pd.isna(out.iloc[1, 1]))

    def test_missing_or_ambiguous_alias_rejected(self):
        for X in [pima_frame().drop(columns="mass"), pima_frame().assign(BMI=0)]:
            with self.assertRaises(ValueError):
                apply_diabetes_policy(X, "pima_clean")

    def test_splits_deterministic_disjoint_and_exhaustive(self):
        X = pima_frame()
        y = pd.Series(["neg", "pos"] * 30, index=X.index)
        raw = RawDataset(X, y, dict.fromkeys(X, "numeric"), {"dataset": "diabetes"})
        a = prepare_dataset(raw, split_seed=42, preprocessing_policy="pima_clean")
        b = prepare_dataset(raw, split_seed=42, preprocessing_policy="pima_clean")
        c = prepare_dataset(raw, split_seed=43, preprocessing_policy="pima_clean")
        self.assertEqual(a.metadata, b.metadata)
        self.assertNotEqual(a.metadata["split_hash"], c.metadata["split_hash"])
        groups = [set(s.row_ids) for s in [a.train, a.val, a.test]]
        self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))
        self.assertEqual(set.union(*groups), set(X.index))
        self.assertEqual([len(g) for g in groups], [36, 12, 12])
        for part in [a.train, a.val, a.test]:
            np.testing.assert_array_equal(part.natural_missing_mask, part.X.isna())
        with tempfile.TemporaryDirectory() as d:
            save_split_manifest(a, Path(d) / "split.json")
            self.assertIn(a.metadata["split_hash"], (Path(d) / "split.json").read_text())

    def test_e1_not_silently_using_extension_split(self):
        with self.assertRaisesRegex(ValueError, "E1"):
            prepare_dataset(None, split_seed=42, preprocessing_policy="paper_raw")

    def test_openml_loader_contract_and_version_pin(self):
        X = pd.DataFrame({"n": [0., 1., 2., 3.],
                          "cat": pd.Categorical(["a", None, "b", "a"])})
        fake = SimpleNamespace(data=X, target=pd.Series(["no", "yes", "no", "yes"]),
                               details={"id": "31", "version": "1"})
        with patch("tabdpt_ext.data.fetch_openml", return_value=fake) as fetch:
            a = load_raw_dataset("credit-g", expected_version=1)
            b = load_raw_dataset("credit-g", expected_version=1)
            self.assertEqual(fetch.call_args.kwargs["data_id"], 31)
            self.assertEqual(a.metadata, b.metadata)
            self.assertEqual(a.feature_types, {"n": "numeric", "cat": "categorical"})
            self.assertEqual(a.X.index[0], "openml:31:0")
            self.assertTrue(pd.isna(a.X.iloc[1, 1]))
            with self.assertRaises(ValueError):
                load_raw_dataset("credit-g", expected_version=2)


if __name__ == "__main__":
    unittest.main()
