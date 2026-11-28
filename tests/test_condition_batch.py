"""Batch driver and run comparison: resume, refusal and verification logic.

Uses a fake runner script instead of TabDPT, so it runs in the CPU environment.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


batch = load_script("run_condition_batch")
compare_runs = load_script("compare_runs")
check_smoke = load_script("check_smoke_run")

FAKE_RUNNER = textwrap.dedent('''
    import argparse, json, os, sys
    from pathlib import Path
    p = argparse.ArgumentParser()
    for a in ("--prepared", "--condition", "--methods", "--output", "--m4-ranking",
              "--m4-fractions", "--m4-strategies"):
        p.add_argument(a)
    p.add_argument("--no-flash", action="store_true")
    p.add_argument("--final-test", action="store_true")
    a = p.parse_args()
    fail_on = os.environ.get("FAKE_FAIL_CONDITION")
    out = Path(a.output); out.mkdir(parents=True)
    (out / "contexts").mkdir(); (out / "contexts" / "primary.json").write_text("{}")
    (out / "predictions").mkdir()
    labels = []
    for m in a.methods.split(","):
        labels += ([f"M4_{s}_f{float(f):g}" for s in a.m4_strategies.split(",")
                    for f in a.m4_fractions.split(",")] if m == "M4" else [m])
    split = "test" if a.final_test else "val"
    with (out / "results.jsonl").open("w") as h:
        for lab in labels:
            ok = a.condition != fail_on
            h.write(json.dumps({"run_label": lab, "status": "ok" if ok else "failed",
                                "error": None if ok else "boom", "condition_id": a.condition,
                                "query_split": split, "n_queries": 5,
                                "experiment_code_commit": "abc123"}) + "\\n")
            (out / "predictions" / f"{lab}.json").write_text("{}")
    if a.condition == fail_on:
        sys.exit(1)
    (out / "paired.csv").write_text(""); (out / "summary.csv").write_text("")
    (out / "run.json").write_text(json.dumps({"condition": {"condition_id": a.condition},
                                              "inference_identity": {"use_flash": False},
                                              "wall_seconds": 1.0}))
''')


def write_prepared(root, n=3, split="val"):
    conditions = [{"dataset": "diabetes", "query_split": split, "condition_id": f"00{i}_diabetes_x",
                   "status": "ok", "query_rows": 5} for i in range(1, n + 1)]
    conditions.append({"dataset": "credit-g", "query_split": split, "condition_id": "009_credit-g_x",
                       "status": "ok", "query_rows": 5})
    root.mkdir(parents=True)
    (root / "index.json").write_text(json.dumps({"config_hash": "cfg", "conditions": conditions}))
    return conditions


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.prepared = self.tmp / "prepared"
        self.conditions = write_prepared(self.prepared)
        self.ranking = self.tmp / "ranking.json"
        self.ranking.write_text(json.dumps({"ranking": {"ranking_hash": "rk"}}))
        runner = self.tmp / "fake_runner.py"
        runner.write_text(FAKE_RUNNER)
        self._saved = batch.RUNNER, batch.git_state
        batch.RUNNER = runner
        batch.git_state = lambda: {"commit": "abc123", "dirty": False}
        self.runs = self.tmp / "runs"

    def tearDown(self):
        batch.RUNNER, batch.git_state = self._saved

    def argv(self, *extra, runs=None):
        return ["--prepared", str(self.prepared), "--datasets", "diabetes", "--split", "val",
                "--expect", "3", "--runs", str(runs or self.runs), "--m4-ranking", str(self.ranking),
                "--m4-fractions", "0.25,0.5", *extra, "--", "--no-flash"]

    def test_plan_requires_expected_count_and_ok_status(self):
        index = {"conditions": self.conditions}
        self.assertEqual(len(batch.plan_conditions(index, {"diabetes"}, "val", 3)), 3)
        with self.assertRaises(ValueError):
            batch.plan_conditions(index, {"diabetes"}, "val", 18)
        index["conditions"][0]["status"] = "failed"
        with self.assertRaises(ValueError):
            batch.plan_conditions(index, {"diabetes"}, "val", 3)

    def test_expected_labels_match_runner_format(self):
        self.assertEqual(batch.expected_labels(["M1", "M4"], ["importance", "random"], [0.25, 0.5]),
                         ["M1", "M4_importance_f0.25", "M4_importance_f0.5",
                          "M4_random_f0.25", "M4_random_f0.5"])

    def test_full_batch_then_resume_skips_verified_runs(self):
        self.assertEqual(batch.main(self.argv()), 0)
        for c in self.conditions[:3]:
            self.assertTrue((self.runs / c["condition_id"] / "BATCH_RUN_OK.json").is_file())
        self.assertTrue((self.runs / "BATCH_COMPLETE.json").is_file())
        self.assertFalse(any((self.runs / "_inprogress").iterdir()))
        with self.assertRaises(FileExistsError):      # no silent re-entry
            batch.main(self.argv())
        before = (self.runs / "001_diabetes_x" / "results.jsonl").stat().st_mtime_ns
        self.assertEqual(batch.main(self.argv("--resume")), 0)
        self.assertEqual((self.runs / "001_diabetes_x" / "results.jsonl").stat().st_mtime_ns, before)

    def test_failed_condition_is_kept_aside_and_never_reused(self):
        import os
        os.environ["FAKE_FAIL_CONDITION"] = "002_diabetes_x"
        try:
            self.assertEqual(batch.main(self.argv()), 1)
        finally:
            del os.environ["FAKE_FAIL_CONDITION"]
        self.assertTrue((self.runs / "_inprogress" / "002_diabetes_x").is_dir())
        self.assertFalse((self.runs / "002_diabetes_x").exists())
        self.assertFalse((self.runs / "BATCH_COMPLETE.json").exists())
        with self.assertRaises(RuntimeError):         # leftover partial output stops the resume
            batch.main(self.argv("--resume"))
        self.assertEqual(batch.main(self.argv("--resume", "--quarantine-incomplete")), 0)
        moved = list((self.runs / "_incomplete").iterdir())
        self.assertEqual(len(moved), 1)
        self.assertTrue(moved[0].name.startswith("002_diabetes_x__"))
        self.assertTrue((self.runs / "002_diabetes_x" / "BATCH_RUN_OK.json").is_file())

    def test_resume_refuses_changed_settings(self):
        self.assertEqual(batch.main(self.argv()), 0)
        argv = self.argv("--resume")
        argv[argv.index("0.25,0.5")] = "0.5"
        with self.assertRaises(ValueError):
            batch.main(argv)

    def test_corrupted_complete_run_is_not_overwritten(self):
        self.assertEqual(batch.main(self.argv()), 0)
        (self.runs / "003_diabetes_x" / "run.json").unlink()
        with self.assertRaises(RuntimeError):
            batch.main(self.argv("--resume"))

    def test_test_split_guards(self):
        test_prepared = self.tmp / "prepared_test"
        write_prepared(test_prepared, split="test")
        base = ["--prepared", str(test_prepared), "--datasets", "diabetes", "--split", "test",
                "--expect", "3", "--runs", str(self.tmp / "t"), "--m4-ranking", str(self.ranking)]
        with self.assertRaises(PermissionError):      # test split without --final-test
            batch.main(base)
        with self.assertRaises(ValueError):           # --final-test without a selection
            batch.main(base + ["--final-test"])
        selection = self.tmp / "sel.json"
        selection.write_text(json.dumps({"selected_fraction": 0.5, "ranking_hash": "rk"}))
        with self.assertRaises(ValueError):           # fraction must come from the selection
            batch.main(base + ["--final-test", "--selection", str(selection), "--m4-fractions", "0.25"])
        with self.assertRaises(ValueError):           # no validation reference batch
            batch.main(base + ["--final-test", "--selection", str(selection)])
        # Reference batch with the same model settings: runs the selected fraction only.
        self.assertEqual(batch.main(self.argv()), 0)
        argv = base + ["--final-test", "--selection", str(selection), "--reference-batch",
                       str(self.runs), "--", "--no-flash"]
        self.assertEqual(batch.main(argv), 0)
        labels = {json.loads(l)["run_label"] for l in
                  (self.tmp / "t" / "001_diabetes_x" / "results.jsonl").read_text().splitlines()}
        self.assertEqual(labels, {"M0", "M1", "M2", "M3", "I1", "I2",
                                  "M4_importance_f0.5", "M4_random_f0.5"})
        with self.assertRaises(ValueError):           # different model settings than validation
            batch.main(base[:-3] + [str(self.tmp / "t2"), "--m4-ranking", str(self.ranking),
                                    "--final-test", "--selection", str(selection),
                                    "--reference-batch", str(self.runs)])

    def test_reserved_runner_options_rejected_after_separator(self):
        with self.assertRaises(SystemExit):
            batch.parse_args(["--prepared", "p", "--datasets", "d", "--split", "val", "--expect", "1",
                              "--runs", "r", "--", "--output", "x"])


class CompareRunsTests(unittest.TestCase):
    def make_run(self, root, probs, ctx="c1"):
        root.mkdir(parents=True)
        (root / "predictions").mkdir()
        (root / "run.json").write_text(json.dumps({
            "condition": {"condition_id": "004"}, "input_artifacts": {"train_X": {"sha256": "h"}},
            "preprocessing_hash": "p", "model": {"checkpoint": "ck"},
            "inference_identity": {"device_type": "cuda", "use_flash": False, "precision": "fp32"}}))
        (root / "results.jsonl").write_text(json.dumps({
            "run_label": "M1", "roc_auc": 0.8, "context_ids_hash": ctx, "context_mask_hash": "m",
            "query_ids_hash": "q", "target_hash": "t"}) + "\n")
        (root / "predictions" / "M1.json").write_text(json.dumps({
            "query_ids": ["a", "b"], "probability_classes": ["0", "1"], "probabilities": probs}))
        return root

    def test_tolerances_and_context_identity(self):
        tmp = Path(tempfile.mkdtemp())
        a = self.make_run(tmp / "a", [[0.7, 0.3], [0.2, 0.8]])
        b = self.make_run(tmp / "b", [[0.70001, 0.29999], [0.2, 0.8]])
        self.assertTrue(compare_runs.compare(a, b)["passed"])
        c = self.make_run(tmp / "c", [[0.6, 0.4], [0.2, 0.8]])
        self.assertFalse(compare_runs.compare(a, c)["passed"])
        d = self.make_run(tmp / "d", [[0.7, 0.3], [0.2, 0.8]], ctx="c2")
        self.assertIn("M1: context_ids_hash differs", compare_runs.compare(a, d)["problems"])


def _save_json(path, obj, newline):
    path.parent.mkdir(parents=True, exist_ok=True)
    # newline="\r\n" reproduces Windows text-mode output (Path.write_text on win32).
    with open(path, "w", encoding="utf-8", newline=newline) as handle:
        handle.write(json.dumps(obj, indent=2) + "\n")


def _save_npz(path, arrays, platform):
    path.parent.mkdir(parents=True, exist_ok=True)
    real = sys.platform
    sys.platform = platform  # zipfile records the creating OS in each entry
    try:
        np.savez_compressed(path, **arrays)
    finally:
        sys.platform = real


def tiny_inputs():
    """Small stand-ins for the seven prepared inputs (same structure as prepare_grid)."""
    train_ids, val_ids = ["r1", "r2", "r3"], ["r4", "r5"]
    types = {"a": "numeric", "b": "categorical"}

    def frame(ids, values):
        return {"format_version": "prepared-grid-1", "row_ids": ids, "index_name": "row_id",
                "columns": ["a", "b"], "feature_types": types, "values": values}
    natural = np.array([[False, False], [False, False]])
    synthetic = np.array([[True, False], [False, False]])
    meta = {"mask_hash": "m", "row_ids": val_ids, "columns": ["a", "b"]}
    return {
        "split_manifest": {"split_ids": {"train": train_ids, "val": val_ids, "test": ["r6"]},
                           "classes": ["neg", "pos"], "feature_types": types, "split_hash": "s"},
        "train_X": frame(train_ids, [[1.5, "x"], [None, "y"], [0.1 + 0.2, "x"]]),
        "train_y": {"row_ids": train_ids, "labels": ["neg", "pos", "neg"]},
        "query_masked": frame(val_ids, [[None, "x"], [2.25, "y"]]),
        "query_median_mode": frame(val_ids, [[1.5, "x"], [2.25, "y"]]),
        "query_knn": frame(val_ids, [[0.9000000000000001, "x"], [2.25, "y"]]),
        "masks": {"natural": natural, "synthetic": synthetic, "combined": natural | synthetic,
                  "metadata": np.array(json.dumps(meta))},
    }


def write_inputs(root, inputs, windows):
    """Write inputs as the Windows (CRLF, win32 zip) or Linux (LF, unix zip) prep would."""
    artifacts = {}
    for key, obj in inputs.items():
        rel = f"conditions/c/{key}.npz" if key == "masks" else f"conditions/c/{key}.json"
        path = root / rel
        if key == "masks":
            _save_npz(path, obj, "win32" if windows else "linux")
        else:
            _save_json(path, obj, "\r\n" if windows else "\n")
        artifacts[key] = {"path": rel, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return artifacts


class CheckSmokeRunTests(unittest.TestCase):
    """A synthetic run built from the committed condition-004 reference.

    Its inputs are tiny stand-ins written once as the Windows preparation writes them
    (the test reference) and once as Linux does (the run), so raw bytes differ while
    content is identical.
    """

    def setUp(self):
        self.ref = json.loads(check_smoke.REFERENCE.read_text(encoding="utf-8"))
        self.tmp = Path(tempfile.mkdtemp())
        self.inputs = tiny_inputs()
        win = write_inputs(self.tmp / "windows", self.inputs, windows=True)
        root = self.tmp / "windows"
        self.ref["input_artifacts_sha256"] = {k: v["sha256"] for k, v in win.items()}
        content = {"version": check_smoke.CONTENT_VERSION}
        for k, v in win.items():
            info = check_smoke.describe_input(k, root / v["path"])
            content[k] = {"sha256_crlf_to_lf": info["sha256_crlf_to_lf"], "content": info["content"]}
        self.ref["input_artifacts_content"] = content

    def write_run(self, use_flash=False, auc_shift=0.0, mutate=None, change_input=None, windows=False):
        base = Path(tempfile.mkdtemp(dir=self.tmp))  # fresh run and prepared root per call
        self.run = base / "run"
        ref, run = self.ref, self.run
        inputs = json.loads(json.dumps({k: v for k, v in self.inputs.items() if k != "masks"}))
        inputs["masks"] = {k: v.copy() for k, v in self.inputs["masks"].items()}
        if change_input:
            change_input(inputs)
        prepared = base / ("prepared_win" if windows else "prepared_linux")
        artifacts = write_inputs(prepared, inputs, windows=windows)
        (run / "predictions").mkdir(parents=True)
        common = {k: ref[k] for k in ("mask_hash", "split_hash", "source_sha256",
                                      "query_ids_hash", "target_hash", "n_queries")}
        labels = {"M0": {"context_mask_hash": "m0", "masked_context_cells_per_query": 0.0,
                         "roc_auc_fp32_windows": 0.8}, **ref["labels"]}
        records = []
        for label, info in labels.items():
            records.append({**common, "run_label": label, "status": "ok", "error": None,
                            "context_ids_hash": ref["context_ids_hash"],
                            "context_mask_hash": info["context_mask_hash"],
                            "masked_context_cells_per_query": info["masked_context_cells_per_query"],
                            "roc_auc": info["roc_auc_fp32_windows"] + auc_shift})
            n = ref["n_queries"]
            (run / "predictions" / f"{label}.json").write_text(json.dumps({
                "query_ids": [f"q{i}" for i in range(n)], "probability_classes": ref["classes"],
                "probabilities": [[0.25, 0.75]] * n}))
        contexts = {m: {"policy": ref["retrieval_policy"], "context_size": ref["n_train"],
                        "context_ids_hash": ref["context_ids_hash"],
                        "source": "query_reference_X" if m == "M0" else "query_masked"}
                    for m in ("M0", "M1", "M2", "M3", "M4", "I1", "I2")}
        meta = {"condition": {"condition_id": ref["condition_id"]},
                "prepared_root": str(prepared), "prepared_config_hash": ref["prepared_config_hash"],
                "input_artifacts": artifacts,
                "preprocessing_hash": ref["preprocessing_hash"], "classes": ref["classes"],
                "m4_ranking": {"ranking_hash": ref["m4_ranking_hash"]}, "contexts": contexts,
                "model": {"checkpoint": ref["checkpoint"]},
                "inference_identity": {"device_type": "cuda", "use_flash": use_flash}}
        if mutate:
            mutate(meta, records)
        (run / "run.json").write_text(json.dumps(meta))
        (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))

    def errors_after(self, change_input):
        self.write_run(change_input=change_input)
        report = check_smoke.check(self.run, self.ref, "fp32")
        self.assertFalse(report["passed"])
        return report["errors"]

    def test_matching_run_passes(self):
        self.write_run()
        report = check_smoke.check(self.run, self.ref, "fp32")
        self.assertTrue(report["passed"], report["errors"])
        self.assertTrue(report["auc_gated"])

    def test_serialization_only_differences_are_accepted(self):
        self.write_run()  # LF JSON and a unix-made zip: every raw sha256 differs
        for key, item in json.loads((self.run / "run.json").read_text())["input_artifacts"].items():
            self.assertNotEqual(item["sha256"], self.ref["input_artifacts_sha256"][key], key)
        evidence = check_smoke.check(self.run, self.ref, "fp32")["input_evidence"]
        for key in check_smoke.INPUTS:
            want = ("identical content, different serialization" if key == "masks"
                    else "identical bytes after CRLF->LF")
            self.assertEqual(evidence[key], want, key)

    def test_byte_identical_inputs_pass(self):
        self.write_run(windows=True)
        report = check_smoke.check(self.run, self.ref, "fp32")
        self.assertTrue(report["passed"], report["errors"])
        self.assertEqual(set(report["input_evidence"].values()), {"byte-identical"})

    def test_changed_values_are_rejected(self):
        def change(i):  # one ulp-scale change in one imputed value
            i["query_knn"]["values"][0][0] = 0.9
        errors = self.errors_after(change)
        self.assertIn("input query_knn: content differs from the reference (document, values)", errors)

    def test_changed_missing_positions_are_rejected(self):
        def change(i):
            i["query_masked"]["values"][1][0] = None
        errors = self.errors_after(change)
        self.assertTrue(any(e.startswith("input query_masked") and "missing_positions" in e
                            for e in errors), errors)

    def test_changed_masks_are_rejected(self):
        def change(i):
            i["masks"]["synthetic"][1, 1] = True
        self.assertTrue(any(e.startswith("input masks") and "synthetic.true_positions" in e
                            for e in self.errors_after(change)))

        def dtype(i):
            i["masks"]["natural"] = i["masks"]["natural"].astype(np.uint8)
        self.assertTrue(any(e.startswith("input masks") and "natural.dtype_shape" in e
                            for e in self.errors_after(dtype)))

    def test_changed_row_ids_or_order_are_rejected(self):
        def rename(i):
            i["train_X"]["row_ids"][0] = "r9"
        self.assertTrue(any(e.startswith("input train_X") and "row_ids" in e
                            for e in self.errors_after(rename)))

        def reorder(i):
            for key in ("row_ids", "values"):
                i["train_X"][key] = i["train_X"][key][::-1]
        errors = self.errors_after(reorder)
        self.assertTrue(any(e.startswith("input train_X") and "row_ids" in e and "values" in e
                            for e in errors), errors)

        def columns(i):
            i["query_masked"]["columns"] = ["b", "a"]
        self.assertTrue(any(e.startswith("input query_masked") and "columns" in e
                            for e in self.errors_after(columns)))

    def test_changed_labels_or_split_are_rejected(self):
        def labels(i):
            i["train_y"]["labels"][0] = "pos"
        self.assertTrue(any(e.startswith("input train_y") and "labels" in e
                            for e in self.errors_after(labels)))

        def split(i):  # a validation row moved into training
            i["split_manifest"]["split_ids"]["train"].append("r4")
        self.assertTrue(any(e.startswith("input split_manifest") and "split_ids.train" in e
                            for e in self.errors_after(split)))

    def test_unverifiable_inputs_fail(self):
        # File replaced after the run verified it.
        self.write_run()
        meta = json.loads((self.run / "run.json").read_text())
        path = Path(meta["prepared_root"]) / meta["input_artifacts"]["train_y"]["path"]
        path.write_text(path.read_text() + " ")
        self.assertIn("input train_y: file on disk is not the one the run verified",
                      check_smoke.check(self.run, self.ref, "fp32")["errors"])
        # Reference without content digests: a raw mismatch cannot be excused.
        ref = {k: v for k, v in self.ref.items() if k != "input_artifacts_content"}
        errors = check_smoke.check(self.run, ref, "fp32")["errors"]
        self.assertIn("input masks: sha256 differs and the reference has no content digest", errors)

    def test_windows_comparison_with_content_reference(self):
        self.write_run(windows=True)  # stands in for the copied Windows run
        windows = self.run
        self.write_run()
        linux = self.run
        plain = compare_runs.compare(linux, windows)
        self.assertTrue(any(p.startswith("input artifacts differ") for p in plain["problems"]))
        self.assertTrue(compare_runs.compare(linux, windows, content_reference=self.ref)["passed"])

        def change(i):
            i["query_masked"]["values"][1][0] = 2.5
        self.write_run(change_input=change)
        problems = compare_runs.compare(self.run, windows, content_reference=self.ref)["problems"]
        self.assertTrue(any("input query_masked: content differs" in p for p in problems), problems)

    def test_cpu_execution_and_wrong_precision_fail(self):
        self.write_run(mutate=lambda meta, recs: meta["inference_identity"].update(device_type="cpu"))
        errors = check_smoke.check(self.run, self.ref, "flash")["errors"]
        self.assertTrue(any("cuda" in e for e in errors))
        self.assertTrue(any("use_flash" in e for e in errors))

    def test_changed_context_fails(self):
        self.write_run(mutate=lambda meta, recs: recs[3].update(context_ids_hash="other"))
        errors = check_smoke.check(self.run, self.ref, "fp32")["errors"]
        self.assertTrue(any("shared frozen context" in e for e in errors))

    def test_invalid_probabilities_and_failed_method_fail(self):
        self.write_run(mutate=lambda meta, recs: recs[1].update(status="failed", error="x"))
        p = self.run / "predictions" / "M2.json"
        pred = json.loads(p.read_text())
        pred["probabilities"][0] = [0.5, 0.6]
        p.write_text(json.dumps(pred))
        errors = check_smoke.check(self.run, self.ref, "fp32")["errors"]
        self.assertTrue(any("M1: status failed" in e for e in errors))
        self.assertTrue(any("M2: probability rows" in e for e in errors))

    def test_auc_gated_only_when_fair(self):
        self.write_run(auc_shift=0.01)
        self.assertFalse(check_smoke.check(self.run, self.ref, "fp32")["passed"])
        self.write_run(use_flash=True, auc_shift=0.01)
        report = check_smoke.check(self.run, self.ref, "flash")
        self.assertTrue(report["passed"], report["errors"])
        self.assertTrue(report["warnings"])


if __name__ == "__main__":
    unittest.main()
