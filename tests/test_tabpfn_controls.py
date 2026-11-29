"""Supplemental checks must detect changed identities and predictions."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_tabpfn_controls import compare_predictions


class ControlChecks(unittest.TestCase):
    def setUp(self):
        self.p = {"query_ids": ["q1", "q2"], "probability_classes": ["no", "yes"],
                  "context_column_mask": [[False, True], [True, False]],
                  "probabilities": [[0.2, 0.8], [0.7, 0.3]]}

    def test_equal_predictions_and_roundoff(self):
        self.assertEqual(compare_predictions(self.p, self.p), 0)
        q = copy.deepcopy(self.p)
        q["probabilities"][0] = [0.200001, 0.799999]
        self.assertLess(compare_predictions(self.p, q), 1e-4)

    def test_changed_identity_or_prediction_rejected(self):
        for key, value in [("query_ids", ["q2", "q1"]),
                           ("probability_classes", ["yes", "no"]),
                           ("context_column_mask", [[True, False], [False, True]]),
                           ("probabilities", [[0.3, 0.7], [0.7, 0.3]])]:
            q = copy.deepcopy(self.p)
            q[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare_predictions(self.p, q)


if __name__ == "__main__":
    unittest.main()
