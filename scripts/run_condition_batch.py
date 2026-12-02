"""Run scripts/run_model_condition.py over many prepared conditions, resumably.

Each condition is run in a fresh directory and published only once it has
fully succeeded and passed verification:

    RUNS/batch.json                 settings, fixed when the batch is created
    RUNS/_inprogress/<condition>/   the condition currently running (or a crashed one)
    RUNS/_incomplete/<condition>__<UTC time>/   crashed runs set aside by --quarantine-incomplete
    RUNS/_logs/<condition>.log      runner output for every attempt (appended)
    RUNS/<condition>/               complete, verified run (+ BATCH_RUN_OK.json)
    RUNS/BATCH_COMPLETE.json        written when every planned condition is complete

Nothing is ever overwritten or deleted. On --resume, complete conditions are
re-verified and skipped; a leftover _inprogress directory stops the batch
unless --quarantine-incomplete moves it aside, so partial outputs are never
reused silently. select_m4_fraction.py reads RUNS/*/results.jsonl, which only
matches complete runs.

Validation (choose M4 settings):
    python scripts/run_condition_batch.py --prepared results/prepared_validation_v1 \
        --datasets diabetes --split val --expect 18 --runs RUNS \
        --m4-ranking results/m4_rankings_v1/diabetes.json \
        --m4-fractions 0.25,0.5,0.75 -- --no-flash --weights CKPT

Final test (after selection; fraction comes from the selection file):
    python scripts/run_condition_batch.py --prepared results/prepared_grid_v1 \
        --datasets diabetes --split test --expect 18 --runs RUNS_TEST --final-test \
        --selection SELECTION.json --reference-batch RUNS \
        --m4-ranking results/m4_rankings_v1/diabetes.json -- --no-flash --weights CKPT

Arguments after "--" go unchanged to run_model_condition.py (model settings).
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
RUNNER = REPO / "scripts" / "run_model_condition.py"
FORMAT = "condition-batch-1"
# Runner options the batch owns; passing them after "--" would bypass its checks.
RESERVED = {"--prepared", "--condition", "--methods", "--output", "--final-test", "--max-queries",
            "--m4-ranking", "--m4-fractions", "--m4-strategies"}


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_state():
    """Current commit and whether the checkout has uncommitted changes."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, check=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True,
                                    text=True, check=True, timeout=10).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}
    return {"commit": head, "dirty": dirty}


def plan_conditions(index, datasets, split, expect):
    """Conditions of the requested datasets/split; every one must be status ok."""
    chosen = [c for c in index["conditions"] if c["dataset"] in datasets and c["query_split"] == split]
    bad = [c["condition_id"] for c in chosen if c["status"] != "ok"]
    if bad:
        raise ValueError(f"Prepared conditions not ok: {bad}")
    missing = set(datasets) - {c["dataset"] for c in chosen}
    if missing:
        raise ValueError(f"No {split} conditions for {sorted(missing)} in this prepared root")
    if len(chosen) != expect:
        raise ValueError(f"Expected {expect} conditions, found {len(chosen)} "
                         f"({sorted(datasets)}, split={split})")
    ids = [c["condition_id"] for c in chosen]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate condition IDs in index.json")
    return chosen


def expected_labels(methods, strategies, fractions):
    labels = []
    for m in methods:
        labels += ([f"M4_{s}_f{float(f):g}" for s in strategies for f in fractions] if m == "M4" else [m])
    return labels


def read_records(run_dir):
    path = Path(run_dir) / "results.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_run(run_dir, entry, labels, *, identity=None, commit=None):
    """Problems with one finished condition directory (empty list = verified)."""
    run_dir = Path(run_dir)
    problems = []
    required = ["run.json", "results.jsonl", "summary.csv", "contexts/primary.json"]
    if "M1" in labels:
        required.append("paired.csv")
    for name in required:
        if not (run_dir / name).is_file():
            problems.append(f"missing {name}")
    if problems:
        return problems
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    records = read_records(run_dir)
    got = [r["run_label"] for r in records]
    if sorted(got) != sorted(labels) or len(set(got)) != len(got):
        problems.append(f"run labels {sorted(got)} != expected {sorted(labels)}")
    for r in records:
        tag = r.get("run_label")
        if r.get("status") != "ok":
            problems.append(f"{tag}: status {r.get('status')} ({r.get('error')})")
        if r.get("condition_id") != entry["condition_id"]:
            problems.append(f"{tag}: condition {r.get('condition_id')}")
        if r.get("query_split") != entry["query_split"]:
            problems.append(f"{tag}: split {r.get('query_split')}")
        if r.get("n_queries") != entry["query_rows"]:
            problems.append(f"{tag}: n_queries {r.get('n_queries')} != {entry['query_rows']}")
        if r.get("status") == "ok" and not (run_dir / "predictions" / f"{tag}.json").is_file():
            problems.append(f"{tag}: prediction file missing")
        if commit is not None and r.get("experiment_code_commit") != commit:
            problems.append(f"{tag}: code {r.get('experiment_code_commit')} != batch {commit}")
    if run.get("condition", {}).get("condition_id") != entry["condition_id"]:
        problems.append("run.json condition differs")
    if identity is not None and run.get("inference_identity") != identity:
        problems.append("inference settings differ from the rest of the batch")
    return problems


def batch_settings(args, passthrough, ranking_hash, fractions, strategies, code):
    """Settings that define a batch; a resumed batch must match them exactly."""
    return {"format": FORMAT, "prepared": str(Path(args.prepared).resolve()),
            "prepared_config_hash": json.loads((Path(args.prepared) / "index.json")
                                               .read_text(encoding="utf-8"))["config_hash"],
            "datasets": sorted(args.datasets), "split": args.split, "expect": args.expect,
            "methods": args.methods, "m4_ranking_hash": ranking_hash,
            "m4_fractions": fractions, "m4_strategies": strategies,
            "final_test": args.final_test,
            "selection": None if not args.selection else {
                "path": str(Path(args.selection).resolve()), "sha256": sha256_file(args.selection)},
            "runner_args": passthrough, "experiment_code_commit": code["commit"]}


def resolve_m4(args):
    """Fractions/strategies for M4: from the command line (val) or selection file (test)."""
    strategies = [s.strip() for s in args.m4_strategies.split(",") if s.strip()]
    if not args.final_test:
        if args.selection:
            raise ValueError("--selection is only for --final-test")
        return [float(f) for f in args.m4_fractions.split(",") if f.strip()], strategies, None
    if not args.selection:
        raise ValueError("--final-test needs --selection (the frozen validation choice)")
    if args.m4_fractions_given:
        raise ValueError("--final-test takes the M4 fraction from --selection; do not pass --m4-fractions")
    sel = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    return [float(sel["selected_fraction"])], strategies, sel


def check_reference(reference_dir, settings):
    """Test batches must use the validation batch's model settings and ranking."""
    ref = json.loads((Path(reference_dir) / "batch.json").read_text(encoding="utf-8"))
    if not (Path(reference_dir) / "BATCH_COMPLETE.json").is_file():
        raise ValueError(f"Reference batch {reference_dir} is not complete")
    diffs = [k for k in ("runner_args", "methods", "m4_ranking_hash", "m4_strategies")
             if ref.get(k) != settings.get(k)]
    if ref.get("split") != "val":
        diffs.append("reference split is not val")
    if diffs:
        raise ValueError(f"Settings differ from the validation batch: {diffs}")


def prepare_slot(runs, cid, quarantine, log):
    """Return 'done' if already complete, else make sure _inprogress/<cid> is free."""
    final, slot = runs / cid, runs / "_inprogress" / cid
    if slot.exists():
        if not quarantine:
            raise RuntimeError(f"{slot} is left over from an interrupted run. It is not reused. "
                               f"Inspect it, then rerun with --quarantine-incomplete to move it "
                               f"to {runs / '_incomplete'} and run the condition again.")
        target = runs / "_incomplete" / f"{cid}__{utc_now()}"
        target.parent.mkdir(exist_ok=True)
        slot.rename(target)
        log(f"{cid}: moved interrupted run to {target}")
    return "done" if final.exists() else "todo"


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough = []
    if "--" in argv:
        cut = argv.index("--")
        argv, passthrough = argv[:cut], argv[cut + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prepared", required=True)
    p.add_argument("--datasets", required=True, help="comma list, e.g. diabetes")
    p.add_argument("--split", required=True, choices=["val", "test"])
    p.add_argument("--expect", type=int, required=True, help="number of conditions that must exist")
    p.add_argument("--runs", required=True, help="batch directory (keep it outside Git)")
    p.add_argument("--methods", default="M0,M1,M2,M3,M4,I1,I2")
    p.add_argument("--m4-ranking")
    p.add_argument("--m4-fractions", default=None)
    p.add_argument("--m4-strategies", default="importance,random")
    p.add_argument("--final-test", action="store_true")
    p.add_argument("--selection", help="select_m4_fraction.py output (required with --final-test)")
    p.add_argument("--reference-batch", help="completed validation batch whose settings must match")
    p.add_argument("--resume", action="store_true", help="continue an existing batch directory")
    p.add_argument("--quarantine-incomplete", action="store_true",
                   help="move a leftover _inprogress run to _incomplete/ instead of stopping")
    p.add_argument("--allow-dirty", action="store_true", help="permit uncommitted code (not for results)")
    args = p.parse_args(argv)
    args.datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    args.m4_fractions_given = args.m4_fractions is not None
    if args.m4_fractions is None:
        args.m4_fractions = "0.25,0.5,0.75"
    clash = sorted({a.split("=")[0] for a in passthrough} & RESERVED)
    if clash:
        p.error(f"pass {clash} to the batch, not after '--'")
    return args, passthrough


def main(argv=None):
    """Run every planned condition, verify each output, and mark the batch complete."""
    args, passthrough = parse_args(argv)
    if args.split == "test" and not args.final_test:
        raise PermissionError("Test-split batches need --final-test (after the M4 choice is frozen)")
    if args.split == "val" and args.final_test:
        raise ValueError("--final-test is for split=test")
    runs = Path(args.runs)
    code = git_state()
    if code["dirty"] and not args.allow_dirty:
        raise RuntimeError("Uncommitted changes in the checkout; commit first so results name real code")

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    fractions, strategies, selection = resolve_m4(args)
    ranking_hash = None
    if "M4" in methods:
        if not args.m4_ranking:
            raise ValueError("M4 needs --m4-ranking")
        ranking_hash = json.loads(Path(args.m4_ranking).read_text(encoding="utf-8"))["ranking"]["ranking_hash"]
        if selection is not None and selection.get("ranking_hash") != ranking_hash:
            raise ValueError("Ranking differs from the one used for the selection")
    settings = batch_settings(args, passthrough, ranking_hash, fractions, strategies, code)
    if args.reference_batch:
        check_reference(args.reference_batch, settings)
    elif args.final_test:
        raise ValueError("--final-test needs --reference-batch (the validation batch)")

    index = json.loads((Path(args.prepared) / "index.json").read_text(encoding="utf-8"))
    plan = plan_conditions(index, set(args.datasets), args.split, args.expect)
    labels = expected_labels(methods, strategies, fractions)

    batch_file = runs / "batch.json"
    if batch_file.exists():
        if not args.resume:
            raise FileExistsError(f"{runs} already holds a batch; pass --resume to continue it, "
                                  f"or choose a new --runs directory")
        old = json.loads(batch_file.read_text(encoding="utf-8"))
        changed = sorted(k for k in settings if old.get(k) != settings[k])
        if changed:
            raise ValueError(f"Batch settings changed since it started: {changed}. "
                             f"Use a new --runs directory instead of mixing settings.")
    else:
        if runs.exists() and any(runs.iterdir()):
            raise FileExistsError(f"{runs} is not empty and has no batch.json")
        runs.mkdir(parents=True, exist_ok=True)
        with batch_file.open("x", encoding="utf-8") as handle:
            json.dump({**settings, "created_utc": utc_now(), "code": code}, handle, indent=2)
    for sub in ("_inprogress", "_logs"):
        (runs / sub).mkdir(exist_ok=True)

    def log(msg):
        print(f"[{utc_now()}] {msg}", flush=True)

    # Runner records label "<commit>" or "<commit>-dirty" (same rule as git_state).
    code_label = None if code["commit"] is None else code["commit"] + ("-dirty" if code["dirty"] else "")
    identity, failures = None, []
    for i, entry in enumerate(plan, 1):
        cid = entry["condition_id"]
        state = prepare_slot(runs, cid, args.quarantine_incomplete, log)
        if state == "done":
            problems = verify_run(runs / cid, entry, labels, identity=identity, commit=code_label)
            if problems or not (runs / cid / "BATCH_RUN_OK.json").is_file():
                raise RuntimeError(f"{runs / cid} exists but does not verify: "
                                   f"{problems or ['no BATCH_RUN_OK.json']}. Not overwriting.")
            identity = identity or json.loads((runs / cid / "run.json").read_text())["inference_identity"]
            log(f"[{i}/{len(plan)}] {cid}: already complete, verified, skipped")
            continue
        slot = runs / "_inprogress" / cid
        cmd = [sys.executable, "-u", str(RUNNER), "--prepared", args.prepared, "--condition", cid,
               "--methods", ",".join(methods), "--output", str(slot), *passthrough]
        if "M4" in methods:
            cmd += ["--m4-ranking", args.m4_ranking, "--m4-fractions", ",".join(f"{f:g}" for f in fractions),
                    "--m4-strategies", ",".join(strategies)]
        if args.final_test:
            cmd.append("--final-test")
        log(f"[{i}/{len(plan)}] {cid}: running")
        with (runs / "_logs" / f"{cid}.log").open("a", encoding="utf-8") as handle:
            handle.write(f"\n=== {utc_now()} {' '.join(cmd)}\n")
            handle.flush()
            code_rc = subprocess.run(cmd, cwd=REPO, stdout=handle, stderr=subprocess.STDOUT).returncode
        problems = ([f"runner exit code {code_rc}"] if code_rc else []) + (
            verify_run(slot, entry, labels, identity=identity, commit=code_label) if slot.is_dir()
            else ["no output directory"])
        if problems:
            failures.append(cid)
            log(f"{cid}: NOT complete, left in {slot}: {problems[:5]}")
            continue
        run = json.loads((slot / "run.json").read_text(encoding="utf-8"))
        identity = identity or run["inference_identity"]
        with (slot / "BATCH_RUN_OK.json").open("x", encoding="utf-8") as handle:
            json.dump({"verified_utc": utc_now(), "labels": labels,
                       "results_sha256": sha256_file(slot / "results.jsonl")}, handle, indent=2)
        slot.rename(runs / cid)
        log(f"{cid}: complete ({run['wall_seconds']:.0f}s)")

    if failures:
        log(f"{len(failures)} condition(s) incomplete: {failures}")
        return 1
    done = {e["condition_id"]: sha256_file(runs / e["condition_id"] / "results.jsonl") for e in plan}
    marker = runs / "BATCH_COMPLETE.json"
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf-8"))["results_sha256"] != done:
            raise RuntimeError(f"{marker} disagrees with the verified runs")
    else:
        with marker.open("x", encoding="utf-8") as handle:
            json.dump({"completed_utc": utc_now(), "n_conditions": len(plan),
                       "inference_identity": identity, "results_sha256": done}, handle, indent=2)
    log(f"batch complete: {len(plan)} conditions in {runs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
