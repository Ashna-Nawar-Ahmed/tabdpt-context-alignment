import unittest
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from tabdpt_ext.imputation import TrainPoolImputer


class ImputationTests(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame({"x": [0., 1., 10., 11.], "target_feature": [10., 20., 80., 90.],
                                   "cat": ["a", "a", "b", "b"]}, index=[f"t:{i}" for i in range(4)])
        self.types = {"x": "numeric", "target_feature": "numeric", "cat": "categorical"}
        self.query = pd.DataFrame({"x": [0.1], "target_feature": [np.nan], "cat": ["a"]}, index=["q:0"])

    def fitted(self, method="knn", k=1):
        return TrainPoolImputer(method, k).fit(self.train, self.types)

    def test_median_and_mode_known_values(self):
        q = self.query.copy()
        q["cat"] = np.nan
        result = self.fitted("median_mode").transform(q)
        self.assertEqual(result.loc["q:0", "target_feature"], 50.)
        self.assertEqual(result.loc["q:0", "cat"], "a")  # deterministic mode tie

    def test_knn_matches_hand_calculation(self):
        result = self.fitted(k=2).transform(self.query)
        self.assertEqual(result.loc["q:0", "target_feature"], 15.)
        self.assertAlmostEqual(result.loc["q:0", "x"], .1)

    def test_query_batch_cannot_donate_or_change_fit(self):
        for method in ["knn", "median_mode"]:
            imputer = self.fitted(method)
            before = imputer._train.copy()
            alone = imputer.transform(self.query)
            poison = pd.DataFrame({"x": [.1], "target_feature": [999999.], "cat": ["a"]}, index=["q:poison"])
            together = imputer.transform(pd.concat([self.query, poison]))
            assert_frame_equal(alone, together.loc[["q:0"]])
            assert_frame_equal(imputer._train, before)

    def test_train_is_copied_and_inputs_unchanged(self):
        imputer = self.fitted()
        before = self.query.copy()
        self.train.loc["t:0", "target_feature"] = 9999
        self.assertEqual(imputer.transform(self.query).loc["q:0", "target_feature"], 10.)
        assert_frame_equal(before, self.query)

    def test_numeric_unit_scaling_invariance(self):
        expected = self.fitted().transform(self.query)
        self.train["x"] *= 1000
        self.query["x"] *= 1000
        actual = self.fitted().transform(self.query)
        self.assertEqual(expected.target_feature.iloc[0], actual.target_feature.iloc[0])

    def test_missing_category_uses_vote_not_numeric_average(self):
        q = self.query.copy()
        q["cat"] = np.nan
        result = self.fitted(k=2).transform(q)
        self.assertEqual(result.cat.iloc[0], "a")

    def test_unknown_category_retained_and_no_overlap_fallback(self):
        q = self.query.copy()
        q["cat"] = "unseen"
        self.assertEqual(self.fitted().transform(q).cat.iloc[0], "unseen")
        q.iloc[0] = np.nan
        result = self.fitted().transform(q)
        self.assertEqual(result.target_feature.iloc[0], 50.)
        self.assertEqual(result.cat.iloc[0], "a")

    def test_constant_columns_and_insufficient_donors(self):
        self.train["x"] = 1.
        self.train["target_feature"] = [10., np.nan, np.nan, np.nan]
        result = self.fitted(k=5).transform(self.query)
        self.assertEqual(result.target_feature.iloc[0], 10.)

    def test_no_fit_overlap_bad_schema_and_empty_training_column(self):
        with self.assertRaises(ValueError):
            TrainPoolImputer().transform(self.query)
        with self.assertRaises(ValueError):
            self.fitted().transform(self.train)
        with self.assertRaises(ValueError):
            self.fitted().transform(self.query[self.query.columns[::-1]])
        self.train["cat"] = np.nan
        with self.assertRaisesRegex(ValueError, "entirely missing"):
            self.fitted()


if __name__ == "__main__":
    unittest.main()
