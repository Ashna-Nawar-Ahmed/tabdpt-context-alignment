"""Regression tests for repeated masked-context preprocessing."""
import importlib
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.decomposition import TruncatedSVD

from tabdpt_ext.svd_reproducibility import deterministic_svd


class SVDReproducibilityTests(unittest.TestCase):
    def test_rank_deficient_svd_repeat_after_unrelated_fit(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(80, 8))
        x[:, 1:] = 0
        with deterministic_svd():
            first = TruncatedSVD(n_components=2, algorithm="arpack", random_state=123).fit(x)
            TruncatedSVD(n_components=2, algorithm="arpack", random_state=37).fit(rng.normal(size=(80, 8)))
            second = TruncatedSVD(n_components=2, algorithm="arpack", random_state=123).fit(x)
        np.testing.assert_array_equal(first.components_, second.components_)
        np.testing.assert_array_equal(first.transform(x), second.transform(x))

    def test_original_hook_restored_after_success_and_error(self):
        module = importlib.import_module("scipy.sparse.linalg._eigen._svds")
        original = module.eigsh
        with deterministic_svd():
            self.assertIsNot(module.eigsh, original)
        self.assertIs(module.eigsh, original)
        with self.assertRaisesRegex(ValueError, "fixture"):
            with deterministic_svd():
                raise ValueError("fixture")
        self.assertIs(module.eigsh, original)

    def test_does_not_change_global_numpy_rng(self):
        np.random.seed(41)
        before = np.random.get_state()
        with deterministic_svd():
            x = np.diag([1., 0., 0., 0.])
            TruncatedSVD(n_components=2, algorithm="arpack", random_state=123).fit(x)
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_refuses_changed_upstream_rng_contract(self):
        module = importlib.import_module("scipy.sparse.linalg._eigen._svds")
        with deterministic_svd():
            with self.assertRaisesRegex(RuntimeError, "Upstream now supplies"):
                module.eigsh(np.eye(4), k=1, rng=np.random.default_rng(8))
        with patch.object(module, "eigsh", lambda a: a):
            with self.assertRaisesRegex(RuntimeError, "lacks rng"):
                with deterministic_svd():
                    pass


if __name__ == "__main__":
    unittest.main()
