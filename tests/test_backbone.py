"""TabDPT adapter: native parity, class order, preprocessing and masking stage."""
import unittest

import numpy as np

from tabdpt_ext.evaluation import classification_metrics
from tabdpt_ext.fixtures import integration_fixture
from tabdpt_test_utils import HAS_TABDPT, REAL_CHECKPOINT, SKIP_REASON, make_backbone, mixed_data


@unittest.skipUnless(HAS_TABDPT, SKIP_REASON)
class NativeParityTests(unittest.TestCase):
    """Unmodified inputs + native contexts must reproduce upstream TabDPT."""

    def setUp(self):
        self.X_train, self.y, self.X_query, self.X_masked, _, self.types, self.classes = mixed_data()

    def fitted(self, **overrides):
        return make_backbone(**overrides).fit(self.X_train, self.y, self.types, self.classes)

    def test_knn_branch_matches_upstream_single_member(self):
        model = self.fitted(context_size=16)
        for X in (self.X_query, self.X_masked):
            positions, _ = model.native_knn_positions(X, 16)
            ours = model.predict_proba_fixed(X, positions).probabilities
            np.testing.assert_allclose(ours, model.native_predict_proba(X), atol=1e-6, rtol=0)

    def test_knn_branch_matches_upstream_ensemble(self):
        model = self.fitted(context_size=16, n_ensembles=4, seed=11)
        positions, _ = model.native_knn_positions(self.X_masked, 16)
        ours = model.predict_proba_fixed(self.X_masked, positions).probabilities
        np.testing.assert_allclose(ours, model.native_predict_proba(self.X_masked), atol=1e-6, rtol=0)

    def test_full_context_branch_matches_upstream(self):
        # Upstream shares one context sequence; the adapter gives each query its own
        # copy of the same rows. Identical maths, different tensor layout.
        from tabdpt_ext.backbone import full_context_positions
        model = self.fitted(context_size=2048, n_ensembles=3, seed=5)
        positions = full_context_positions(len(self.X_masked), len(self.X_train))
        ours = model.predict_proba_fixed(self.X_masked, positions).probabilities
        np.testing.assert_allclose(ours, model.native_predict_proba(self.X_masked), atol=1e-5, rtol=0)

    def test_all_false_mask_is_identical_to_no_mask(self):
        model = self.fitted(context_size=16)
        positions, _ = model.native_knn_positions(self.X_masked, 16)
        plain = model.predict_proba_fixed(self.X_masked, positions).probabilities
        zeros = model.predict_proba_fixed(self.X_masked, positions,
                                          np.zeros(self.X_masked.shape, bool)).probabilities
        np.testing.assert_array_equal(plain, zeros)

    @unittest.skipUnless(REAL_CHECKPOINT, "set TABDPT_CHECKPOINT to the real tabdpt1_1.safetensors")
    def test_real_checkpoint_parity(self):
        from tabdpt_ext.backbone import full_context_positions
        for context_size in (16, 2048):
            model = self.fitted(weights=REAL_CHECKPOINT, context_size=context_size, n_ensembles=2)
            if context_size < len(self.X_train):
                positions, _ = model.native_knn_positions(self.X_masked, context_size)
                atol = 1e-6
            else:
                positions, atol = full_context_positions(len(self.X_masked), len(self.X_train)), 1e-5
            ours = model.predict_proba_fixed(self.X_masked, positions).probabilities
            np.testing.assert_allclose(ours, model.native_predict_proba(self.X_masked), atol=atol, rtol=0)
            self.assertTrue(model.metadata["checkpoint"].endswith(
                "sha256=4ec5d9e94e2502d21bfcf68b3a9a0b73d5520181f58f57712b1f710efedb28c7"))


@unittest.skipUnless(HAS_TABDPT, SKIP_REASON)
class OutputContractTests(unittest.TestCase):
    def setUp(self):
        self.X_train, self.y, _, self.X_masked, _, self.types, self.classes = mixed_data()
        self.model = make_backbone(context_size=16, n_ensembles=2).fit(
            self.X_train, self.y, self.types, self.classes)
        self.positions, _ = self.model.native_knn_positions(self.X_masked, 16)

    def test_probabilities_valid_and_class_order_explicit(self):
        result = self.model.predict_proba_fixed(self.X_masked, self.positions)
        p = result.probabilities
        self.assertEqual(p.shape, (len(self.X_masked), 2))
        self.assertTrue(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all())
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-7)
        self.assertEqual(result.probability_classes, self.classes)
        self.assertEqual(result.query_ids, self.X_masked.index.tolist())
        labels = np.array(self.classes)[np.arange(len(p)) % 2]
        metrics = classification_metrics(labels, p, classes=self.classes,
                                         probability_classes=result.probability_classes)
        self.assertEqual(metrics["n_queries"], len(p))

    def test_label_encoding_follows_classes_tuple(self):
        # classes[i] must be integer label i inside TabDPT, so column i is classes[i].
        y_int = self.model.clf.y_train
        np.testing.assert_array_equal(y_int, (self.y == self.classes[1]).astype(int).to_numpy())

    def test_contexts_reported_as_training_row_ids(self):
        result = self.model.predict_proba_fixed(self.X_masked, self.positions)
        np.testing.assert_array_equal(result.context_row_ids, self.X_train.index.to_numpy()[self.positions])
        self.assertEqual(result.model_metadata["tabdpt_version"][:4], "1.1.")
        self.assertGreater(result.latency_seconds, 0)
        if str(self.model.clf.device).startswith("cuda"):
            self.assertGreater(result.peak_gpu_memory_bytes, 0)
        else:
            self.assertIsNone(result.peak_gpu_memory_bytes)  # CPU: not measured, not invented

    def test_rejects_invalid_positions_and_masks(self):
        with self.assertRaises(ValueError):
            self.model.predict_proba_fixed(self.X_masked, self.positions + len(self.X_train))
        with self.assertRaises(ValueError):
            self.model.predict_proba_fixed(self.X_masked, self.positions[:-1])
        with self.assertRaises(ValueError):
            self.model.predict_proba_fixed(self.X_masked, self.positions,
                                           np.zeros(self.X_masked.shape, int))
        with self.assertRaises(ValueError):  # query rows must not come from training
            self.model.predict_proba_fixed(self.X_train.iloc[:3], self.positions[:3])


@unittest.skipUnless(HAS_TABDPT, SKIP_REASON)
class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.X_train, self.y, self.X_query, self.X_masked, self.mask, self.types, self.classes = mixed_data()
        self.model = make_backbone(context_size=16).fit(self.X_train, self.y, self.types, self.classes)

    def test_categorical_ordinal_codes_and_unknown_categories(self):
        enc = self.model.encoder
        self.assertEqual(enc.categories_["c"], ["blue", "green", "red"])
        X = self.X_query.copy()
        X.loc[X.index[3], "c"] = "purple"  # unseen in training
        encoded = enc.transform(X)
        self.assertTrue(np.isnan(encoded[3, 2]))
        self.assertEqual(enc.last_unknown_counts_, {"c": 1})
        self.assertEqual(encoded[4, 2], ["blue", "green", "red"].index(X.iloc[4, 2]))
        # An unseen category follows exactly the native missing-value path.
        as_missing = X.copy()
        as_missing.loc[X.index[3], "c"] = np.nan
        positions, _ = self.model.native_knn_positions(as_missing, 16)
        np.testing.assert_array_equal(
            self.model.predict_proba_fixed(X, positions).probabilities,
            self.model.predict_proba_fixed(as_missing, positions).probabilities)

    def test_one_encoded_column_per_original_feature(self):
        self.assertEqual(self.model.encoder.transform(self.X_query).shape, self.X_query.shape)

    def test_masked_context_uses_native_missing_representation(self):
        positions, _ = self.model.native_knn_positions(self.X_masked, 16)
        ctx, ctx_y, _ = self.model.model_space_context(self.X_masked, positions, self.mask)
        plain, plain_y, _ = self.model.model_space_context(self.X_masked, positions)
        fill = self.model.missing_fill
        np.testing.assert_allclose(fill, 0, atol=1e-6)  # standard scaler: training mean -> 0
        for i in range(len(self.X_masked)):
            masked_cols = self.mask[i]
            np.testing.assert_array_equal(ctx[i][:, masked_cols], np.broadcast_to(
                fill[masked_cols], ctx[i][:, masked_cols].shape))
            np.testing.assert_array_equal(ctx[i][:, ~masked_cols], plain[i][:, ~masked_cols])
        np.testing.assert_array_equal(ctx_y, plain_y)  # labels never change
        np.testing.assert_array_equal(plain_y, self.model.clf.y_train[positions])

    def test_natural_context_missingness_has_same_representation(self):
        # Training cell (train:2, a) is naturally missing: upstream fit already holds it at
        # the fill value, for every method and whether or not the column is masked.
        row = self.X_train.index.get_loc("train:2")
        positions = np.full((len(self.X_masked), 1), row)
        for mask in (None, self.mask):
            ctx, _, _ = self.model.model_space_context(self.X_masked, positions, mask)
            np.testing.assert_allclose(ctx[:, 0, 0], self.model.missing_fill[0], atol=1e-6)

    def test_fitted_preprocessing_is_shared_by_all_methods(self):
        before = self.model.preprocessing_hash()
        positions, _ = self.model.native_knn_positions(self.X_masked, 16)
        for mask in (None, self.mask, np.zeros_like(self.mask)):
            self.model.predict_proba_fixed(self.X_masked, positions, mask)
        self.assertEqual(before, self.model.preprocessing_hash())

    def test_fully_masked_context_column_suppresses_the_feature(self):
        # Documented consequence of TabDPT's per-context normalisation: once a
        # column is constant in context, the query's value in it has no effect.
        positions, _ = self.model.native_knn_positions(self.X_query, 16)
        mask = np.zeros(self.X_query.shape, bool)
        mask[:, 1] = True
        changed = self.X_query.copy()
        changed["b"] = changed["b"] * 3 + 7
        a = self.model.predict_proba_fixed(self.X_query, positions, mask).probabilities
        b = self.model.predict_proba_fixed(changed, positions, mask).probabilities
        np.testing.assert_allclose(a, b, atol=1e-6)
        unmasked = self.model.predict_proba_fixed(changed, positions).probabilities
        self.assertGreater(np.abs(unmasked - a).max(), 1e-4)

    def test_shared_integration_fixture(self):
        f = integration_fixture()
        model = make_backbone(context_size=4).fit(f["X_train"], f["y_train"], f["feature_types"],
                                                  f["classes"])
        result = model.predict_proba_fixed(f["X_query_masked"], f["context_indices"],
                                           f["combined_missing_mask"])
        np.testing.assert_array_equal(result.context_row_ids, f["context_row_ids"])
        np.testing.assert_allclose(result.probabilities.sum(axis=1), 1, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
