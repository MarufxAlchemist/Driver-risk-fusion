"""Replay a processed trip parquet as a JSONL stream of contract-valid WsMessages (P3-D1).

Example:
    uv run python scripts/replay_trip.py path/to/trip.parquet --speed 10
    uv run python scripts/replay_trip.py path/to/trip.parquet --speed inf --alerts-only
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path

from driverisk.inference import (
    CheckpointLoadError,
    ReplayConfig,
    ReplayEngine,
    load_predictor,
)
from driverisk.serving import schemas as M


def _parse_speed(raw: str) -> float:
    if raw.lower() == "inf":
        return math.inf
    val = float(raw)
    if val <= 0:
        raise argparse.ArgumentTypeError("speed must be > 0 (or 'inf')")
    return val


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, help="Path to a processed trip parquet file.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional model checkpoint.")
    parser.add_argument("--speed", type=_parse_speed, default=1.0, help="Playback speed (or inf).")
    parser.add_argument("--driver-id", default="drv_demo", help="Driver ID for emitted alerts.")
    parser.add_argument("--trip-id", default=None, help="Trip ID override (default: file stem).")
    parser.add_argument("--threshold", type=float, default=0.5, help="Alert class prob threshold.")
    parser.add_argument("--alerts-only", action="store_true", help="Emit only Alert JSON lines.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)
    try:
        predictor = load_predictor(
            args.checkpoint,
            fallback_to_stub=(args.checkpoint is None),
        )
    except (FileNotFoundError, CheckpointLoadError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    config = ReplayConfig(
        speed=args.speed,
        alert_threshold=args.threshold,
        driver_id=args.driver_id,
        trip_id=args.trip_id,
    )
    engine = ReplayEngine(predictor=predictor, config=config)

    for msg in engine.replay(args.parquet):
        if args.alerts_only:
            if isinstance(msg, M.AlertMessage):
                print(msg.alert.model_dump_json(), flush=True)
        else:
            print(msg.model_dump_json(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
