"""Batch driver and run comparison: resume, refusal and verification logic.

Uses a fake runner script instead of TabDPT, so it runs in the CPU environment.
"""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


batch = load_script("run_condition_batch")
compare_runs = load_script("compare_runs")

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


if __name__ == "__main__":
    unittest.main()
