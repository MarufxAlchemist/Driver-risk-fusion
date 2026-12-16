"""Write the data report (counts per class per driver) for the P1 gate.

Usage:
  uv run python scripts/data_report.py data/processed/uah data/processed/dmd \
      --splits data/processed/splits_both.json --out experiments/data_report.md

Each positional argument is a processed dataset folder holding `manifest.csv`. With `--splits`
the split of every driver comes from that split record (`scripts/make_splits.py`), else from
the manifests' `split` column. The report holds counts only: no file paths, no personal data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from driverisk.data.report import collect_trip_counts, render_report
from driverisk.utils.experiment import file_sha256
from driverisk.utils.paths import experiments_dir


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("dataset_dirs", nargs="+", type=Path)
    p.add_argument("--splits", type=Path, default=None, help="split record JSON (make_splits.py)")
    p.add_argument("--out", type=Path, default=None, help="default: experiments/data_report.md")
    args = p.parse_args(argv)
    out = args.out or experiments_dir() / "data_report.md"

    missing = [str(d) for d in args.dataset_dirs if not (d / "manifest.csv").is_file()]
    if missing:
        print(f"refused: no manifest.csv in {missing}")
        return 2
    record = None
    if args.splits is not None:
        if not args.splits.is_file():
            print(f"refused: split record {args.splits} not found")
            return 2
        record = json.loads(args.splits.read_text(encoding="utf-8"))

    trips = collect_trip_counts(args.dataset_dirs, record)
    dirs = " ".join(f"data/processed/{d.name}" for d in args.dataset_dirs)
    command = f"uv run python scripts/data_report.py {dirs}"
    if args.splits is not None:
        command += f" --splits data/processed/{args.splits.name}"
    text = render_report(
        trips,
        command=command,
        split_name=args.splits.name if args.splits is not None else "",
        split_sha256=file_sha256(args.splits) if args.splits is not None else "",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {out}: {len(trips)} trips, {trips['driver'].nunique()} drivers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
