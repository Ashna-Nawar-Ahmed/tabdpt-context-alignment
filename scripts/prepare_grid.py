"""Prepare the extension grid on a CPU compute node; no model inference."""
import argparse
import json
from pathlib import Path

from tabdpt_ext.preparation import planned_conditions, prepare_grid


def main(argv=None):
    """Print the planned conditions, then (unless --dry-run) prepare them all."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/preparation_grid.json")
    parser.add_argument("--output", default="results/prepared_grid_v1")
    parser.add_argument("--cache-dir", default="data/openml")
    parser.add_argument("--dry-run", action="store_true", help="Validate/count only; no downloads or writes")
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    count = len(planned_conditions(config))
    print(f"Planned: {count} data conditions; query split: {config['query_split']}; model_run=False", flush=True)
    if args.dry_run:
        return 0
    rows = prepare_grid(config, args.output, cache_dir=args.cache_dir,
                        progress=lambda message: print(message, flush=True))
    failed = sum(r["status"] != "ok" for r in rows)
    print(f"Finished: {len(rows) - failed} ok, {failed} failed; {args.output}/summary.csv", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
