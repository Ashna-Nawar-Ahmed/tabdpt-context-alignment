import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from tabdpt_ext.contracts import RawDataset
from tabdpt_ext.data import prepare_dataset
from tabdpt_ext.imputation import TrainPoolImputer
from tabdpt_ext.preparation import (load_frame, planned_conditions, prepare_grid,
                                     save_frame, validate_config)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = json.loads((ROOT / "configs/preparation_grid.json").read_text())


def fixture_loader(name, split_seed, preprocessing_policy, **kwargs):
    n = 40
    ids = pd.Index([f"{name}:{i}" for i in range(n)], name="row_id")
    X = pd.DataFrame({"preg": np.arange(n, dtype=float) % 4,
                      "plas": np.arange(n, dtype=float) + 90,
                      "pres": 70., "skin": 20., "insu": 90., "mass": 25.,
                      "group": ["red", "blue"] * (n // 2)}, index=ids)
    X.loc[ids[::3], "plas"] = 0 if name == "diabetes" else np.nan
    X.loc[ids[::7], "group"] = np.nan
    types = {c: "categorical" if c == "group" else "numeric" for c in X}
    raw = RawDataset(X, pd.Series(["no", "yes"] * (n // 2), index=ids), types,
                     {"dataset": name, "source_sha256": "offline-fixture",
                      "openml_version": "fixture-only"})
    return prepare_dataset(raw, split_seed=split_seed, preprocessing_policy=preprocessing_policy)


def small_config(**kwargs):
    return {**DEFAULT, "datasets": ["credit-g"], "mechanisms": ["mcar"],
            "rates": [.3], "mask_seeds": [0], **kwargs}


class PreparationTests(unittest.TestCase):
    def test_default_grid_and_invalid_config(self):
        self.assertEqual(len(planned_conditions(DEFAULT)), 54)
        for changes in ({"rates": [.3, .3]}, {"rates": [0, 0.]},
                        {"rates": [float("nan")]}, {"rates": [True]},
                        {"datasets": ["unknown"]}, {"mask_seeds": [-1]},
                        {"split_seed": True}, {"query_split": "train"},
                        {"n_neighbors": 0}, {"mechanisms": []}, {"typo": 1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_config({**DEFAULT, **changes})

    def test_frame_roundtrip_preserves_order_missingness_and_precision(self):
        X = pd.DataFrame({"z": [1.2345678901234567, np.nan], "a": ["NaN", np.nan]},
                         index=pd.Index(["row:9", "row:2"], name="row_id"))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "frame.json"
            save_frame(X, {"z": "numeric", "a": "categorical"}, path)
            assert_frame_equal(load_frame(path), X, check_exact=True)
            obj = json.loads(path.read_text())
            self.assertEqual(obj["values"][1], [None, None])
            self.assertNotIn("labels", obj)

    @patch("tabdpt_ext.preparation.load_dataset", side_effect=fixture_loader)
    def test_full_grid_loads_once_fits_train_only_and_writes_all_conditions(self, loader):
        fits = []
        original_fit = TrainPoolImputer.fit

        def tracked_fit(obj, X, types):
            fits.append((obj.method, X.copy()))
            return original_fit(obj, X, types)

        with tempfile.TemporaryDirectory() as temp, patch.object(TrainPoolImputer, "fit", tracked_fit):
            rows = prepare_grid(DEFAULT, temp, progress=None)
            self.assertEqual(loader.call_count, 3)
            self.assertEqual(len(fits), 6)
            for i, name in enumerate(DEFAULT["datasets"]):
                bundle = fixture_loader(name, 42, "pima_clean" if name == "diabetes" else "as_provided")
                for method, frame in fits[2*i:2*i+2]:
                    assert_frame_equal(frame, bundle.train.X)
            self.assertEqual(len(rows), 54)
            self.assertTrue(all(r["status"] == "ok" and not r["model_run"] for r in rows))
            index = json.loads((Path(temp) / "index.json").read_text())
            self.assertEqual(index["counts"], {"pending": 0, "ok": 54, "failed": 0})
            self.assertEqual(len((Path(temp) / "summary.csv").read_text().splitlines()), 55)

    @patch("tabdpt_ext.preparation.load_dataset", side_effect=fixture_loader)
    def test_adapter_artifacts_match_original_and_training_only_imputation(self, _):
        cfg = small_config(mechanisms=["mcar", "shared_columns"])
        bundle = fixture_loader("credit-g", 42, "as_provided")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = prepare_grid(cfg, root, progress=None)
            for row in rows:
                manifest = json.loads((root / row["manifest"]).read_text())
                self.assertNotIn("query_y", manifest["inference_inputs"])
                self.assertNotIn("query_reference_X", manifest["inference_inputs"])
                artifacts = {**manifest["inference_inputs"], **manifest["evaluation_only"]}
                for artifact in artifacts.values():
                    self.assertEqual(hashlib.sha256((root / artifact["path"]).read_bytes()).hexdigest(),
                                     artifact["sha256"])
                def read(key):
                    return load_frame(root / artifacts[key]["path"])
                assert_frame_equal(read("train_X"), bundle.train.X)
                assert_frame_equal(read("query_reference_X"), bundle.test.X)
                masked = read("query_masked")
                with np.load(root / artifacts["masks"]["path"], allow_pickle=False) as masks:
                    np.testing.assert_array_equal(masks["natural"], bundle.test.X.isna())
                    self.assertFalse((masks["natural"] & masks["synthetic"]).any())
                    np.testing.assert_array_equal(masks["combined"], masked.isna())
                    self.assertTrue((~masks["combined"]).any(axis=1).all())
                for method in ("median_mode", "knn"):
                    expected = TrainPoolImputer(method, 5).fit(bundle.train.X, bundle.feature_types).transform(masked)
                    assert_frame_equal(read(f"query_{method}"), expected, check_exact=True)

    @patch("tabdpt_ext.preparation.load_dataset", side_effect=fixture_loader)
    def test_repeated_runs_and_explicit_validation_split(self, _):
        cfg = small_config(query_split="val")
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / "a", Path(temp) / "b"
            first = prepare_grid(cfg, a, progress=None)
            second = prepare_grid(cfg, b, progress=None)
            self.assertEqual(first, second)
            for path in a.rglob("*.json"):
                self.assertEqual(json.loads(path.read_text()), json.loads((b / path.relative_to(a)).read_text()))
            manifest = json.loads((a / first[0]["manifest"]).read_text())
            masked = load_frame(a / manifest["inference_inputs"]["query_masked"]["path"])
            bundle = fixture_loader("credit-g", 42, "as_provided")
            self.assertEqual(masked.index.tolist(), bundle.val.X.index.tolist())
            self.assertFalse(set(masked.index) & set(bundle.test.X.index))

    def test_invalid_or_nonempty_output_never_downloads_or_overwrites(self):
        with tempfile.TemporaryDirectory() as temp, patch("tabdpt_ext.preparation.load_dataset") as loader:
            sentinel = Path(temp) / "keep.txt"
            sentinel.write_text("keep")
            with self.assertRaises(FileExistsError):
                prepare_grid(small_config(), temp)
            with self.assertRaises(ValueError):
                prepare_grid(small_config(query_split="train"), Path(temp) / "new")
            loader.assert_not_called()
            self.assertEqual(sentinel.read_text(), "keep")
            self.assertFalse((Path(temp) / "new").exists())

    def test_load_failure_is_recorded_and_other_dataset_continues(self):
        def sometimes(name, *args, **kwargs):
            if name == "diabetes":
                raise RuntimeError("download unavailable")
            return fixture_loader(name, *args, **kwargs)
        with tempfile.TemporaryDirectory() as temp, patch("tabdpt_ext.preparation.load_dataset", side_effect=sometimes):
            rows = prepare_grid(small_config(datasets=["diabetes", "credit-g"]), temp, progress=None)
            self.assertEqual([r["status"] for r in rows], ["failed", "ok"])
            self.assertIn("download unavailable", rows[0]["error"])
            index = json.loads((Path(temp) / "index.json").read_text())
            self.assertEqual(index["counts"], {"pending": 0, "ok": 1, "failed": 1})

    @patch("tabdpt_ext.preparation.load_dataset", side_effect=fixture_loader)
    def test_condition_failure_does_not_erase_successes(self, _):
        from tabdpt_ext.missingness import generate_missingness
        def sometimes(X, observed, mechanism, rate, seed):
            if seed == 1:
                raise ValueError("injected mask failure")
            return generate_missingness(X, observed, mechanism, rate, seed)
        with tempfile.TemporaryDirectory() as temp, patch("tabdpt_ext.preparation.generate_missingness", side_effect=sometimes):
            rows = prepare_grid(small_config(mask_seeds=[0, 1, 2]), temp, progress=None)
            self.assertEqual([r["status"] for r in rows], ["ok", "failed", "ok"])
            self.assertNotIn("manifest", rows[1])

    def test_cli_dry_run_and_failure_exit(self):
        spec = importlib.util.spec_from_file_location("prepare_grid_cli", ROOT / "scripts/prepare_grid.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        with tempfile.TemporaryDirectory() as temp, patch.object(cli, "prepare_grid") as runner, patch("builtins.print"):
            args = ["--config", str(ROOT / "configs/preparation_grid.json"), "--output", str(Path(temp) / "out")]
            self.assertEqual(cli.main([*args, "--dry-run"]), 0)
            runner.assert_not_called()
            self.assertFalse((Path(temp) / "out").exists())
            runner.return_value = [{"status": "failed"}]
            self.assertEqual(cli.main(args), 1)
            runner.return_value = [{"status": "ok"}]
            self.assertEqual(cli.main(args), 0)


if __name__ == "__main__":
    unittest.main()
