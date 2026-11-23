import unittest
import numpy as np
from tabdpt_ext.fixtures import integration_fixture
from tabdpt_ext.imputation import TrainPoolImputer


class FixtureTests(unittest.TestCase):
    def test_shapes_ids_and_exact_query_mask(self):
        f = integration_fixture()
        self.assertEqual(f["X_train"].shape, (12, 6))
        self.assertEqual(f["X_query_masked"].shape, (4, 6))
        np.testing.assert_array_equal(np.flatnonzero(f["combined_missing_mask"][0]), [1, 3, 5])
        self.assertEqual(f["natural_missing_mask"].sum(), 1)
        self.assertEqual(f["X_train"].isna().to_numpy().sum(), 1)
        np.testing.assert_array_equal(f["context_row_ids"],
                                      f["X_train"].index.to_numpy()[f["context_indices"]])
        self.assertEqual(len(set(f["X_train"].index) & set(f["X_query_masked"].index)), 0)

    def test_repair_keeps_observed_features_and_mask_identity(self):
        f = integration_fixture()
        before = f["combined_missing_mask"].copy()
        for method in ("median_mode", "knn"):
            out = TrainPoolImputer(method).fit(f["X_train"], f["feature_types"]).transform(f["X_query_masked"])
            self.assertFalse(out.isna().any().any())
            np.testing.assert_array_equal(out.to_numpy()[~before], f["X_query_masked"].to_numpy()[~before])
            np.testing.assert_array_equal(f["combined_missing_mask"], before)
