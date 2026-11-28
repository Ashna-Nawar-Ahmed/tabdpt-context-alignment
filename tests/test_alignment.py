"""Context-column masks for M0-M4/I1/I2 (pure NumPy; runs without the model)."""
import copy
import unittest

import numpy as np
import pandas as pd

from tabdpt_ext.alignment import (
    METHODS, M4Settings, context_column_mask, random_equal_budget_mask, verify_ranking,
)
from tabdpt_ext.feature_ranking import fit_feature_ranking, select_partial_mask
from tabdpt_ext.fixtures import integration_fixture


class AlignmentMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        n, d = 80, 6
        cls.columns = [f"F{i}" for i in range(d)]
        cls.X_train = pd.DataFrame(rng.normal(size=(n, d)), columns=cls.columns,
                                   index=[f"train:{i}" for i in range(n)])
        cls.X_train.iloc[4, 2] = np.nan
        y = pd.Series(np.where(cls.X_train["F0"] + .3 * cls.X_train["F3"] > 0, "pos", "neg"),
                      index=cls.X_train.index)
        cls.ranking = fit_feature_ranking(cls.X_train, y, dict.fromkeys(cls.columns, "numeric"))
        cls.row_ids = [f"query:{i}" for i in range(30)]
        mask = rng.random((30, d)) < .4
        mask[mask.all(axis=1), 0] = False  # each query keeps an observed feature
        mask[0] = False                    # a complete query
        cls.mask = mask

    def build(self, method, **kwargs):
        return context_column_mask(method, self.mask, self.row_ids, self.columns, **kwargs)

    def m4(self, fraction=.5, strategy="importance", seed=3):
        return M4Settings(self.ranking, fraction, strategy, seed)

    def test_unmasked_methods(self):
        for method in ("M0", "M1", "I1", "I2"):
            result = self.build(method)
            self.assertEqual(result.shape, self.mask.shape)
            self.assertFalse(result.any(), method)

    def test_m3_is_exactly_the_alignment_mask(self):
        result = self.build("M3")
        np.testing.assert_array_equal(result, self.mask)
        self.assertIsNot(result, self.mask)

    def test_m2_matches_m3_budget_per_query(self):
        for seed in (0, 1, 2):
            m2 = self.build("M2", m2_seed=seed)
            np.testing.assert_array_equal(m2.sum(axis=1), self.mask.sum(axis=1))
        self.assertFalse(self.build("M2")[0].any())  # zero budget for a complete query
        # Over many queries random columns are not just the missing ones.
        self.assertFalse(np.array_equal(self.build("M2"), self.mask))

    def test_m2_is_seeded_and_stable_to_reordering(self):
        a = self.build("M2", m2_seed=4)
        np.testing.assert_array_equal(a, self.build("M2", m2_seed=4))
        self.assertFalse(np.array_equal(a, self.build("M2", m2_seed=5)))
        order = np.arange(len(self.row_ids))[::-1]
        reordered = random_equal_budget_mask(self.mask[order], [self.row_ids[i] for i in order],
                                             self.columns, seed=4)
        np.testing.assert_array_equal(reordered, a[order])

    def test_m4_selects_only_missing_columns(self):
        for strategy in ("importance", "random"):
            for fraction in (0, .25, .5, .75, 1):
                result = self.build("M4", m4=self.m4(fraction, strategy))
                self.assertFalse((result & ~self.mask).any())
                expected = np.floor(fraction * self.mask.sum(axis=1) + .5)
                np.testing.assert_array_equal(result.sum(axis=1), expected)
        np.testing.assert_array_equal(self.build("M4", m4=self.m4(1)), self.mask)
        self.assertFalse(self.build("M4", m4=self.m4(0)).any())

    def test_m4_reuses_existing_ranking_selection(self):
        for strategy in ("importance", "random"):
            expected = select_partial_mask(self.mask, self.row_ids, self.columns, self.ranking,
                                           fraction=.5, strategy=strategy, seed=3)
            np.testing.assert_array_equal(self.build("M4", m4=self.m4(.5, strategy)), expected)

    def test_importance_and_random_controls_have_equal_budget(self):
        importance = self.build("M4", m4=self.m4(.5, "importance"))
        random = self.build("M4", m4=self.m4(.5, "random"))
        np.testing.assert_array_equal(importance.sum(axis=1), random.sum(axis=1))

    def test_m4_importance_masks_lowest_ranked_missing_feature_first(self):
        scores = np.asarray(self.ranking["importance_mean"])
        result = self.build("M4", m4=self.m4(.5))
        for i in np.flatnonzero(self.mask.sum(axis=1) >= 2):
            chosen, kept = scores[result[i]], scores[self.mask[i] & ~result[i]]
            if len(chosen) and len(kept):
                self.assertLessEqual(chosen.max(), kept.min())

    def test_inputs_are_not_mutated(self):
        before = self.mask.copy()
        ranking = copy.deepcopy(self.ranking)
        for method in METHODS:
            self.build(method, m4=self.m4())
        np.testing.assert_array_equal(self.mask, before)
        self.assertEqual(ranking, self.ranking)

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            self.build("M5")
        with self.assertRaises(ValueError):
            self.build("M4")
        with self.assertRaises(ValueError):
            context_column_mask("M3", self.mask.astype(int), self.row_ids, self.columns)
        with self.assertRaises(ValueError):
            context_column_mask("M3", self.mask[:, :-1], self.row_ids, self.columns)
        all_missing = self.mask.copy()
        all_missing[1] = True
        with self.assertRaises(ValueError):
            context_column_mask("M2", all_missing, self.row_ids, self.columns)

    def test_ranking_must_match_training_pool(self):
        verify_ranking(self.ranking, self.X_train)
        changed = self.X_train.copy()
        changed.iloc[0, 0] += 1
        with self.assertRaises(ValueError):
            verify_ranking(self.ranking, changed)
        with self.assertRaises(ValueError):
            verify_ranking(self.ranking, self.X_train.iloc[1:])

    def test_shared_fixture_masks(self):
        f = integration_fixture()
        ids, cols = f["X_query_masked"].index.tolist(), f["X_query_masked"].columns.tolist()
        m3 = context_column_mask("M3", f["combined_missing_mask"], ids, cols)
        self.assertEqual(m3[0].nonzero()[0].tolist(), [1, 3, 5])   # synthetic F2/F4/F6
        self.assertEqual(m3[1].nonzero()[0].tolist(), [0])         # natural F1
        np.testing.assert_array_equal(
            context_column_mask("M2", f["combined_missing_mask"], ids, cols).sum(axis=1), [3, 1, 0, 0])


if __name__ == "__main__":
    unittest.main()
