"""Random-context control for the context-size ablation (no model needed).

retrieve_random_context reads only a few backbone attributes, so a stub
backbone is enough to check reproducibility, nesting across sizes, order
independence and input validation.
"""
import unittest

import numpy as np
import pandas as pd

from tabdpt_ext.retrieval import POLICY_RANDOM, retrieve_random_context


class StubBackbone:
    """The attributes retrieve_random_context uses; no TabDPT install required."""

    def __init__(self, n_train=40, columns=("a", "b", "c")):
        self.columns = list(columns)
        self.train_row_ids = np.array([f"train:{i}" for i in range(n_train)])
        self.preprocessing = {"training_ids_hash": "ids", "training_features_hash": "features"}
        self.tabdpt_version = "stub"

    def retrieval_space(self, X):
        return None, {}


def queries(ids, columns=("a", "b", "c")):
    frame = pd.DataFrame({c: [1.0] * len(ids) for c in columns}, index=pd.Index(ids, name="row_id"))
    frame.iloc[0, 1] = np.nan  # incomplete query, as in the experiments
    return frame


class RandomContextTests(unittest.TestCase):
    def setUp(self):
        self.backbone = StubBackbone()
        self.ids = [f"query:{i}" for i in range(6)]

    def test_reproducible_valid_rows(self):
        a = retrieve_random_context(self.backbone, queries(self.ids), 8, seed=0)
        b = retrieve_random_context(self.backbone, queries(self.ids), 8, seed=0)
        np.testing.assert_array_equal(a.positions, b.positions)
        self.assertEqual(a.positions.shape, (6, 8))
        self.assertTrue(all(len(set(row)) == 8 for row in a.positions.tolist()))  # no replacement
        self.assertTrue((a.positions >= 0).all() and (a.positions < 40).all())
        np.testing.assert_array_equal(a.row_ids, self.backbone.train_row_ids[a.positions])
        self.assertEqual(a.policy, f"{POLICY_RANDOM}_seed0")
        self.assertEqual(a.context_size, 8)

    def test_smaller_context_is_prefix_of_larger(self):
        small = retrieve_random_context(self.backbone, queries(self.ids), 8, seed=1)
        large = retrieve_random_context(self.backbone, queries(self.ids), 16, seed=1)
        np.testing.assert_array_equal(small.positions, large.positions[:, :8])

    def test_independent_of_query_order(self):
        forward = retrieve_random_context(self.backbone, queries(self.ids), 8, seed=2)
        backward = retrieve_random_context(self.backbone, queries(self.ids[::-1]), 8, seed=2)
        np.testing.assert_array_equal(forward.positions, backward.positions[::-1])

    def test_seed_changes_selection(self):
        a = retrieve_random_context(self.backbone, queries(self.ids), 8, seed=0)
        b = retrieve_random_context(self.backbone, queries(self.ids), 8, seed=1)
        self.assertFalse(np.array_equal(a.positions, b.positions))

    def test_invalid_inputs_rejected(self):
        X = queries(self.ids)
        for k in (0, 40, 41):
            with self.subTest(k=k), self.assertRaises(ValueError):
                retrieve_random_context(self.backbone, X, k)
        for seed in (True, -1, 1.5):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                retrieve_random_context(self.backbone, X, 8, seed=seed)
        with self.assertRaises(ValueError):
            retrieve_random_context(self.backbone, queries(self.ids, columns=("a", "c", "b")), 8)


if __name__ == "__main__":
    unittest.main()
