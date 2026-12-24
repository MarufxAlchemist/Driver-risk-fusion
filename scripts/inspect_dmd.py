"""Inspect real DMD annotation vocabulary and interval validity.

This script does not modify annotations or the label map.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from driverisk.data.dmd import (
    load_label_map,
    load_openlabel,
    parse_openlabel,
)


def inspect_dataset(root: Path, label_map_path: Path) -> int:
    label_map = load_label_map(label_map_path)

    files = sorted(root.rglob("*_rgb_ann_*.json"))

    if not files:
        print(f"No DMD annotation files found under: {root}")
        return 1

    total_labels: Counter[str] = Counter()
    total_unknown: Counter[str] = Counter()
    total_problems = 0
    total_out_of_range = 0

    print("=" * 75)
    print("DMD ANNOTATION INSPECTION")
    print("=" * 75)
    print(f"Root: {root}")
    print(f"Annotation files: {len(files)}")
    print(f"Label map: {label_map_path}")

    for path in files:
        doc = load_openlabel(path)
        parsed = parse_openlabel(doc)

        counts = Counter(iv.label for iv in parsed.intervals)
        unknown = {
            label: count
            for label, count in counts.items()
            if label not in label_map.labels
        }

        n_frames = parsed.n_frames_hint
        out_of_range = []

        if n_frames is not None:
            out_of_range = [
                iv for iv in parsed.intervals
                if iv.frame_end >= n_frames
            ]

        total_labels.update(counts)
        total_unknown.update(unknown)
        total_problems += len(parsed.problems)
        total_out_of_range += len(out_of_range)

        print("\n" + "-" * 75)
        print("SESSION:", path.relative_to(root))
        print("Frame-count hint:", n_frames)
        print("Parsed intervals:", len(parsed.intervals))

        print("\nActual labels:")
        for label, count in sorted(counts.items()):
            status = "UNKNOWN" if label not in label_map.labels else "mapped"
            print(f"  {label}: {count} intervals [{status}]")

        print("\nMalformed actions:")
        if parsed.problems:
            for problem in parsed.problems:
                print(" ", problem)
        else:
            print("  None")

        print("Intervals beyond frame-count hint:", len(out_of_range))

    print("\n" + "=" * 75)
    print("OVERALL SUMMARY")
    print("=" * 75)

    print("\nComplete annotation vocabulary:")
    for label, count in sorted(total_labels.items()):
        status = "UNKNOWN" if label not in label_map.labels else "mapped"
        print(f"  {label}: {count} intervals [{status}]")

    print("\nUnknown labels:")
    if total_unknown:
        for label, count in sorted(total_unknown.items()):
            print(f"  {label}: {count} intervals")
    else:
        print("  None")

    print("\nTotal parsed intervals:", sum(total_labels.values()))
    print("Total unknown intervals:", sum(total_unknown.values()))
    print("Malformed action problems:", total_problems)
    print("Intervals beyond frame-count hint:", total_out_of_range)

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect DMD annotation labels and intervals."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/raw/dmd"),
        help="DMD annotation root directory.",
    )
    parser.add_argument(
        "--label-map",
        type=Path,
        default=Path("configs/label_map_dmd.yaml"),
        help="DMD label-map YAML file.",
    )

    args = parser.parse_args()

    return inspect_dataset(args.root, args.label_map)


if __name__ == "__main__":
    raise SystemExit(main())
