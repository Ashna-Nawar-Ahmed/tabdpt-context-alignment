import copy
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from tabdpt_ext.feature_ranking import (
    fit_feature_ranking, select_partial_mask,
)


class FeatureRankingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7)
        n = 120
        signal = np.linspace(-3, 3, n)
        cls.X = pd.DataFrame({
            "signal": signal,
            "noise": rng.normal(size=n),
            "group": rng.choice(["a", "b"], size=n),
        }, index=[f"train:{i}" for i in range(n)])
        cls.X.loc["train:3", "noise"] = np.nan
        cls.y = pd.Series(
            np.where(signal > 0, "yes", "no"), index=cls.X.index
        )
        cls.types = {
            "signal": "numeric", "noise": "numeric", "group": "categorical"
        }
        cls.ranking = fit_feature_ranking(cls.X, cls.y, cls.types)

    def select(self, mask, fraction, strategy="importance", ids=None):
        if ids is None:
            ids = [f"query:{i}" for i in range(len(mask))]
        return select_partial_mask(
            mask, ids, self.X.columns, self.ranking,
            fraction=fraction, strategy=strategy, seed=9,
        )

    def test_deterministic_fit_and_no_input_changes(self):
        original = self.X.copy(deep=True)
        repeated = fit_feature_ranking(self.X, self.y, self.types)
        self.assertEqual(repeated, self.ranking)
        assert_frame_equal(self.X, original)

    def test_auxiliary_partitions_are_training_only(self):
        fit = set(self.ranking["auxiliary_fit_ids"])
        probe = set(self.ranking["auxiliary_probe_ids"])
        self.assertFalse(fit & probe)
        self.assertEqual(fit | probe, set(self.X.index))
        self.assertEqual(len(probe), 24)

    def test_known_signal_has_highest_importance(self):
        scores = self.ranking["importance_mean"]
        self.assertEqual(int(np.argmax(scores)), 0)
        self.assertGreater(scores[0], 0)

    def test_subsets_and_hand_calculated_budgets(self):
        mask = np.array([
            [True, True, True],
            [False, True, False],
            [False, False, False],
        ])
        for strategy in ("importance", "random"):
            selected = self.select(mask, 0.5, strategy)
            self.assertFalse((selected & ~mask).any())
            np.testing.assert_array_equal(selected.sum(axis=1), [2, 1, 0])

    def test_importance_selects_lowest_missing_feature(self):
        mask = np.array([[True, True, True]])
        selected = self.select(mask, 1 / 3)
        expected = int(np.argmin(self.ranking["importance_mean"]))
        self.assertEqual(np.flatnonzero(selected[0]).tolist(), [expected])

    def test_endpoints(self):
        mask = np.array([[True, False, True], [False, False, False]])
        for strategy in ("importance", "random"):
            self.assertFalse(self.select(mask, 0, strategy).any())
            np.testing.assert_array_equal(
                self.select(mask, 1, strategy), mask
            )

    def test_random_control_is_stable_across_query_order_and_batches(self):
        mask = np.ones((2, 3), dtype=bool)
        first = self.select(mask, 0.5, "random", ["query:a", "query:b"])
        reordered = self.select(mask, 0.5, "random", ["query:b", "query:a"])
        alone = self.select(mask[:1], 0.5, "random", ["query:a"])
        np.testing.assert_array_equal(first, reordered[::-1])
        np.testing.assert_array_equal(first[:1], alone)

    def test_invalid_inputs_are_rejected(self):
        mask = np.ones((1, 3), dtype=bool)
        with self.assertRaises(ValueError):
            self.select(mask, -0.1)
        with self.assertRaises(ValueError):
            self.select(mask.astype(int), 0.5)
        with self.assertRaises(ValueError):
            select_partial_mask(
                mask, ["q"], list(reversed(self.X.columns)), self.ranking,
                fraction=0.5,
            )
        changed = copy.deepcopy(self.ranking)
        changed["importance_mean"][0] += 1
        with self.assertRaises(ValueError):
            select_partial_mask(
                mask, ["q"], self.X.columns, changed, fraction=0.5
            )
        with self.assertRaises(ValueError):
            fit_feature_ranking(self.X, self.y.iloc[::-1], self.types)


if __name__ == "__main__":
    unittest.main()
