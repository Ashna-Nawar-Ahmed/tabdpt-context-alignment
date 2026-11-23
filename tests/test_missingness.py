import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from tabdpt_ext.missingness import generate_missingness, save_missingness


class MissingnessTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame(np.ones((40, 6)), columns=list("abcdef"),
                              index=[f"q:{i}" for i in range(40)])
        self.X.iloc[0, 0] = np.nan

    def mask(self, mechanism="mcar", rate=.5, seed=7):
        return generate_missingness(self.X, self.X.notna().to_numpy(), mechanism, rate, seed)

    def test_deterministic_observed_only_and_no_mutation(self):
        before = self.X.copy()
        a, b = self.mask(), self.mask()
        np.testing.assert_array_equal(a.synthetic_mask, b.synthetic_mask)
        self.assertFalse(np.array_equal(a.synthetic_mask, self.mask(seed=8).synthetic_mask))
        self.assertFalse((a.natural_missing_mask & a.synthetic_mask).any())
        np.testing.assert_array_equal(a.combined_missing_mask, a.X_masked.isna())
        assert_frame_equal(self.X, before)

    def test_zero_synthetic_parity_preserves_natural(self):
        for mechanism in ["mcar", "shared_columns"]:
            a = self.mask(mechanism, rate=0)
            assert_frame_equal(a.X_masked, self.X)
            self.assertFalse(a.synthetic_mask.any())
            self.assertEqual(a.combined_missing_mask.sum(), 1)

    def test_full_rate_still_preserves_one_observation(self):
        for mechanism in ["mcar", "shared_columns"]:
            a = self.mask(mechanism, rate=1)
            self.assertTrue(a.X_masked.notna().any(axis=1).all())
            self.assertLess(a.metadata["realized_observed_cell_rate"], 1)

    def test_shared_columns_exact_and_shared(self):
        a = self.mask("shared_columns", .5)
        columns = a.metadata["selected_columns"]
        self.assertEqual(len(columns), 3)
        expected = self.X.notna().to_numpy() & np.array([c in columns for c in self.X])
        np.testing.assert_array_equal(a.synthetic_mask, expected)

    def test_outage_does_not_restore_one_row_only(self):
        self.X.iloc[1] = np.nan
        self.X.iloc[1, 0] = 1
        a = self.mask("shared_columns", 1)
        self.assertNotIn("a", a.metadata["selected_columns"])
        self.assertTrue(a.X_masked.a.iloc[2:].notna().all())

    def test_invalid_observed_mask_rate_and_all_missing_rejected(self):
        with self.assertRaises(ValueError):
            generate_missingness(self.X, np.ones(self.X.shape, bool), "mcar", .5, 7)
        with self.assertRaises(ValueError):
            self.mask(rate=-.1)
        self.X.iloc[0] = np.nan
        with self.assertRaises(ValueError):
            self.mask()

    def test_categorical_missingness_and_saved_masks(self):
        self.X["cat"] = "known"
        a = self.mask()
        self.assertTrue(set(a.X_masked["cat"].dropna()) <= {"known"})
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "masks.npz"
            save_missingness(a, path)
            with np.load(path, allow_pickle=False) as stored:
                np.testing.assert_array_equal(stored["synthetic"], a.synthetic_mask)


if __name__ == "__main__":
    unittest.main()
