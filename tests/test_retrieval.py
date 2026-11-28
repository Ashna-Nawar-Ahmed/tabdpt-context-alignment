"""Retrieval: training-only positions, no hidden values/labels, frozen reuse."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tabdpt_test_utils import HAS_TABDPT, SKIP_REASON, make_backbone, mixed_data


@unittest.skipUnless(HAS_TABDPT, SKIP_REASON)
class RetrievalTests(unittest.TestCase):
    def setUp(self):
        from tabdpt_ext.retrieval import retrieve_context
        self.retrieve = retrieve_context
        (self.X_train, self.y, self.X_query, self.X_masked, self.mask, self.types,
         self.classes) = mixed_data()
        self.model = make_backbone(context_size=16).fit(self.X_train, self.y, self.types, self.classes)

    def test_positions_belong_to_training_partition(self):
        ctx = self.retrieve(self.model, self.X_masked, 16)
        self.assertEqual(ctx.positions.shape, (len(self.X_masked), 16))
        self.assertTrue(((ctx.positions >= 0) & (ctx.positions < len(self.X_train))).all())
        self.assertTrue(set(ctx.row_ids.ravel()) <= set(self.X_train.index))
        self.assertFalse(set(ctx.row_ids.ravel()) & set(self.X_query.index))
        np.testing.assert_array_equal(ctx.row_ids, self.X_train.index.to_numpy()[ctx.positions])
        for row in ctx.positions:  # no duplicate context rows per query
            self.assertEqual(len(set(row)), 16)

    def test_matches_exact_l2_search_in_native_space(self):
        ctx = self.retrieve(self.model, self.X_masked, 16)
        train = self.model.clf.X_train
        query, _ = self.model.retrieval_space(self.X_masked)
        distances = ((query[:, None, :] - train[None, :, :]) ** 2).sum(-1)
        expected = np.sort(distances, axis=1)[:, :16]
        got = np.take_along_axis(distances, ctx.positions, axis=1)
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)

    def test_missing_query_cells_are_mean_imputed_not_hidden_values(self):
        # The hidden values never enter: retrieval equals retrieval with each
        # missing cell set to the training mean, and differs from the clean query.
        masked = self.retrieve(self.model, self.X_masked, 16)
        filled = self.X_masked.copy()
        means = dict(zip(self.X_train.columns, self.model.clf.imputer.statistics_))
        for j, column in enumerate(filled.columns):
            if self.types[column] == "numeric":
                filled.loc[self.mask[:, j], column] = means[column]
        numeric_only = ~self.mask[:, 2].astype(bool)
        mean_ctx = self.retrieve(self.model, filled, 16)
        np.testing.assert_array_equal(masked.positions[numeric_only], mean_ctx.positions[numeric_only])
        clean = self.retrieve(self.model, self.X_query, 16)
        self.assertFalse(np.array_equal(masked.positions, clean.positions))

    def test_retrieval_does_not_use_labels(self):
        before = self.retrieve(self.model, self.X_masked, 16).positions
        shuffled = self.y.sample(frac=1, random_state=0)
        shuffled.index = self.y.index
        model = make_backbone(context_size=16).fit(self.X_train, shuffled, self.types, self.classes)
        np.testing.assert_array_equal(before, self.retrieve(model, self.X_masked, 16).positions)

    def test_full_training_context_when_context_size_exceeds_pool(self):
        from tabdpt_ext.retrieval import POLICY_FULL
        ctx = self.retrieve(self.model, self.X_masked, 2048)
        self.assertEqual(ctx.policy, POLICY_FULL)
        self.assertEqual(ctx.context_size, len(self.X_train))
        np.testing.assert_array_equal(ctx.positions[3], np.arange(len(self.X_train)))

    def test_rejects_training_rows_as_queries(self):
        with self.assertRaises(ValueError):
            self.retrieve(self.model, self.X_train.iloc[:3], 16)

    def test_cache_roundtrip_and_tamper_detection(self):
        from tabdpt_ext.retrieval import load_context, save_context
        ctx = self.retrieve(self.model, self.X_masked, 16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ctx.json"
            save_context(ctx, path)
            again = load_context(path, query_ids=self.X_masked.index, train_row_ids=self.X_train.index)
            np.testing.assert_array_equal(again.positions, ctx.positions)
            with self.assertRaises(FileExistsError):
                save_context(ctx, path)
            with self.assertRaises(ValueError):
                load_context(path, query_ids=self.X_masked.index[::-1], train_row_ids=self.X_train.index)
            with self.assertRaises(ValueError):
                load_context(path, query_ids=self.X_masked.index, train_row_ids=self.X_train.index[::-1])


@unittest.skipUnless(HAS_TABDPT, SKIP_REASON)
class FrozenContextTests(unittest.TestCase):
    """I1/I2 and M1-M4 reuse the context retrieved from the incomplete query."""

    def setUp(self):
        from tabdpt_ext.imputation import TrainPoolImputer
        from tabdpt_ext.retrieval import retrieve_context
        (self.X_train, self.y, self.X_query, self.X_masked, self.mask, self.types,
         self.classes) = mixed_data()
        self.model = make_backbone(context_size=16).fit(self.X_train, self.y, self.types, self.classes)
        self.context = retrieve_context(self.model, self.X_masked, 16)
        self.repaired = {m: TrainPoolImputer(i).fit(self.X_train, self.types).transform(self.X_masked)
                         for m, i in (("I1", "median_mode"), ("I2", "knn"))}

    def test_imputed_queries_keep_retrieved_context(self):
        from tabdpt_ext.alignment import predict_with_context
        for method, X in self.repaired.items():
            result = predict_with_context(self.model, X, self.context, method, self.mask)
            np.testing.assert_array_equal(result.context_positions, self.context.positions)
            np.testing.assert_array_equal(result.context_row_ids, self.context.row_ids)
            self.assertFalse(result.context_column_mask.any())

    def test_all_paired_methods_share_context_ids(self):
        from tabdpt_ext.alignment import predict_with_context
        ids = {predict_with_context(self.model, self.X_masked, self.context, m, self.mask,
                                    m2_seed=1).context_row_ids.tobytes() for m in ("M1", "M2", "M3")}
        self.assertEqual(len(ids), 1)

    def test_paired_methods_reject_context_from_other_queries(self):
        from tabdpt_ext.alignment import predict_with_context
        from tabdpt_ext.retrieval import retrieve_context
        other = retrieve_context(self.model, self.repaired["I2"], 16, source="query_knn")
        with self.assertRaises(ValueError):
            predict_with_context(self.model, self.repaired["I2"], other, "I2", self.mask)
        with self.assertRaises(ValueError):  # rows/order must match
            predict_with_context(self.model, self.X_masked.iloc[::-1], self.context, "M1", self.mask)
        with self.assertRaises(ValueError):  # alignment mask must be the query's own
            predict_with_context(self.model, self.X_masked, self.context, "M3", ~self.mask)


if __name__ == "__main__":
    unittest.main()
