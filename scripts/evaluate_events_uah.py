"""Evaluate UAH motion-event detections against logged inertial annotations."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from driverisk.data import schema as S
from driverisk.features.events import detect_events, load_event_config
from driverisk.utils.paths import data_dir

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = data_dir() / "processed" / "uah"

EVENT_TYPES = ("harsh_brake", "harsh_accel", "sharp_turn")

SEVERE_LEVELS = {2, 3}
MIN_SEVERE_ACCEL_ANNOTATIONS = 10

THRESHOLD_CANDIDATES = {
    "harsh_brake": [
        -0.8,
        -0.9,
        -1.0,
        -1.1,
        -1.2,
        -1.3,
        -1.4,
        -1.5,
        -1.6,
        -1.7,
        -1.8,
        -1.9,
        -2.0,
    ],
    "harsh_accel": [
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        1.0,
        1.1,
        1.2,
    ],
    "sharp_turn": [
        0.25,
        0.5,
        0.75,
        1.0,
        1.25,
        1.5,
        2.0,
        2.5,
    ],
}

MIN_SPEED_MPS = 50.0 / 3.6
MATCH_TOLERANCE_S = 1.0


def load_uah_trips() -> list[dict[str, Any]]:
    """Load UAH motion frames, annotations and metadata."""
    manifest = pd.read_csv(
        DATA_DIR / "manifest.csv",
        dtype={"trip_id": str, "driver_id": str},
    )

    trips = []

    for _, row in manifest.iterrows():
        if row["dataset"] != "uah":
            continue

        trip_id = str(row["trip_id"])
        files = S.trip_files(trip_id)

        frame = pd.read_parquet(DATA_DIR / files["parquet"])

        events = json.loads((DATA_DIR / files["events"]).read_text(encoding="utf-8"))

        meta = json.loads((DATA_DIR / files["meta"]).read_text(encoding="utf-8"))

        trips.append(
            {
                "trip_id": trip_id,
                "driver_id": str(row["driver_id"]),
                "behavior_tag": str(row["behavior_tag"]).lower(),
                "frame": frame,
                "annotations": events,
                "meta": meta,
            }
        )

    return trips


def eligible_segments(
    frame: pd.DataFrame,
    logged_segments: list[list[float]],
) -> list[pd.DataFrame]:
    """Return contiguous eligible segments without merging unobserved periods."""
    t = frame[S.COL_T].to_numpy(dtype=float)
    speed = frame[S.MOTION_PREFIX + "speed"].to_numpy(dtype=float)
    mask = frame[S.COL_MASK_M].to_numpy(dtype=bool)

    eligible = mask & np.isfinite(speed) & (speed >= MIN_SPEED_MPS)

    in_logged_period = np.zeros(len(frame), dtype=bool)

    for start, end in logged_segments:
        in_logged_period |= (t >= start) & (t <= end)

    eligible &= in_logged_period
    indices = np.flatnonzero(eligible)

    if not len(indices):
        return []

    breaks = np.flatnonzero((np.diff(indices) != 1) | (np.diff(t[indices]) > 1.5 * S.STEP_S)) + 1

    return [frame.iloc[group].copy() for group in np.split(indices, breaks) if len(group)]


def detect_trip_events(
    trip: dict[str, Any],
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run the existing detector separately on eligible segments."""
    segments = trip["meta"].get("inertial_events", {}).get("logged_segments_s", [])

    detections = []

    for segment in eligible_segments(trip["frame"], segments):
        detections.extend(detect_events(segment, cfg))

    return sorted(
        detections,
        key=lambda event: (event["onset_s"], event["type"]),
    )


def _maximum_matching(
    detections: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
) -> list[tuple[int, int]]:
    """Maximum-cardinality one-to-one matching within onset tolerance."""
    edges = [
        [
            j
            for j, annotation in enumerate(annotations)
            if abs(float(detection["onset_s"]) - float(annotation["onset_s"])) <= MATCH_TOLERANCE_S
        ]
        for detection in detections
    ]

    annotation_owner: dict[int, int] = {}

    def assign(
        detection_index: int,
        visited: set[int],
    ) -> bool:
        for annotation_index in edges[detection_index]:
            if annotation_index in visited:
                continue

            visited.add(annotation_index)

            if annotation_index not in annotation_owner or assign(
                annotation_owner[annotation_index], visited
            ):
                annotation_owner[annotation_index] = detection_index
                return True

        return False

    for detection_index in range(len(detections)):
        assign(detection_index, set())

    return sorted(
        (detection_index, annotation_index)
        for annotation_index, detection_index in annotation_owner.items()
    )


def score_events(
    detections: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    levels_to_score: set[int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Score event types, optionally restricting annotations to selected levels."""
    results = {}

    for kind in EVENT_TYPES:
        predicted = [event for event in detections if event["type"] == kind]

        actual = [
            event
            for event in annotations
            if event["type"] == kind
            and float(event.get("speed_kmh", 0.0)) >= 50.0
            and (levels_to_score is None or int(event.get("uah_level", 1)) in levels_to_score)
        ]

        matches = _maximum_matching(predicted, actual)
        matched_annotations = {j for _, j in matches}

        levels = {}

        for level in (1, 2, 3):
            level_indices = [
                j for j, event in enumerate(actual) if int(event.get("uah_level", 1)) == level
            ]

            found = sum(j in matched_annotations for j in level_indices)

            total = len(level_indices)

            levels[level] = {
                "found": found,
                "missed": total - found,
                "total": total,
                "recall": found / total if total else None,
            }

        extra = len(predicted) - len(matches)
        found_total = len(matches)

        precision = found_total / (found_total + extra) if found_total + extra else 0.0

        recall = found_total / len(actual) if actual else 0.0

        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

        results[kind] = {
            "found": found_total,
            "missed": len(actual) - found_total,
            "extra": extra,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "levels": levels,
        }

    return results


def evaluate_all(
    trips: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Evaluate and match events separately within each trip."""
    totals = {
        kind: {
            "found": 0,
            "missed": 0,
            "extra": 0,
            "levels": {
                level: {
                    "found": 0,
                    "missed": 0,
                    "total": 0,
                }
                for level in (1, 2, 3)
            },
        }
        for kind in EVENT_TYPES
    }

    for trip in trips:
        detections = detect_trip_events(trip, cfg)
        result = score_events(detections, trip["annotations"])

        for kind in EVENT_TYPES:
            for key in ("found", "missed", "extra"):
                totals[kind][key] += result[kind][key]

            for level in (1, 2, 3):
                for key in ("found", "missed", "total"):
                    totals[kind]["levels"][level][key] += result[kind]["levels"][level][key]

    for result in totals.values():
        found = result["found"]
        missed = result["missed"]
        extra = result["extra"]

        result["precision"] = found / (found + extra) if found + extra else 0.0

        result["recall"] = found / (found + missed) if found + missed else 0.0

        p = result["precision"]
        r = result["recall"]

        result["f1"] = 2 * p * r / (p + r) if p + r else 0.0

        for values in result["levels"].values():
            values["recall"] = values["found"] / values["total"] if values["total"] else None

    return totals


def aggregate_kind(
    trips: list[dict[str, Any]],
    cfg: dict[str, Any],
    kind: str,
    levels_to_score: set[int] | None = None,
) -> dict[str, Any]:
    """Aggregate one event type across trips without cross-trip matching."""
    totals = {
        "found": 0,
        "missed": 0,
        "extra": 0,
    }

    level_totals = {
        level: {
            "found": 0,
            "missed": 0,
            "total": 0,
        }
        for level in (1, 2, 3)
    }

    for trip in trips:
        detections = detect_trip_events(trip, cfg)

        result = score_events(
            detections,
            trip["annotations"],
            levels_to_score=levels_to_score,
        )[kind]

        for key in totals:
            totals[key] += result[key]

        for level in (1, 2, 3):
            for key in ("found", "missed", "total"):
                level_totals[level][key] += result["levels"][level][key]

    found = totals["found"]
    missed = totals["missed"]
    extra = totals["extra"]

    precision = found / (found + extra) if found + extra else 0.0

    recall = found / (found + missed) if found + missed else 0.0

    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    for level in (1, 2, 3):
        level_found = level_totals[level]["found"]
        level_total = level_totals[level]["total"]

        level_totals[level]["recall"] = level_found / level_total if level_total else None

    return {
        **totals,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "levels": level_totals,
    }


def set_threshold(
    cfg: dict[str, Any],
    kind: str,
    value: float,
) -> None:
    """Change only the selected event type's amplitude threshold."""
    if kind == "harsh_brake":
        cfg[kind]["acc_long_max_mps2"] = value

    elif kind == "harsh_accel":
        cfg[kind]["acc_long_min_mps2"] = value

    elif kind == "sharp_turn":
        cfg[kind]["abs_acc_lat_min_mps2"] = value

    else:
        raise ValueError(f"Unsupported event type: {kind}")


def tune_threshold(
    train_trips: list[dict[str, Any]],
    base_cfg: dict[str, Any],
    kind: str,
    levels_to_score: set[int] | None = None,
) -> tuple[float, dict[str, Any]]:
    """Choose the threshold with the best pooled training F1."""
    candidates = []

    for value in THRESHOLD_CANDIDATES[kind]:
        cfg = copy.deepcopy(base_cfg)
        set_threshold(cfg, kind, value)

        score = aggregate_kind(
            train_trips,
            cfg,
            kind,
            levels_to_score=levels_to_score,
        )

        candidates.append((value, score))

    best_value, best_score = max(
        candidates,
        key=lambda item: (
            item[1]["f1"],
            item[1]["precision"],
            abs(item[0]),
        ),
    )

    return best_value, best_score


def event_rates_by_behavior(
    trips: list[dict[str, Any]],
    cfg: dict[str, Any],
    kind: str,
) -> dict[str, dict[str, float]]:
    """Calculate detected events per eligible driving hour by behavior."""
    totals: dict[str, dict[str, float]] = {}

    for trip in trips:
        behavior = str(trip["behavior_tag"]).lower()

        if behavior not in {"aggressive", "normal"}:
            continue

        logged_segments = trip["meta"]["inertial_events"]["logged_segments_s"]

        segments = eligible_segments(
            trip["frame"],
            logged_segments,
        )

        exposure_seconds = sum(len(segment) * S.STEP_S for segment in segments)

        detections = detect_trip_events(trip, cfg)

        event_count = sum(event["type"] == kind for event in detections)

        if behavior not in totals:
            totals[behavior] = {
                "events": 0.0,
                "hours": 0.0,
            }

        totals[behavior]["events"] += event_count
        totals[behavior]["hours"] += exposure_seconds / 3600.0

    for values in totals.values():
        values["events_per_hour"] = values["events"] / values["hours"] if values["hours"] else 0.0

    return totals


def count_annotations(
    trips: list[dict[str, Any]],
    kind: str,
    levels: set[int] | None = None,
) -> int:
    """Count eligible annotations for an event type."""
    return sum(
        1
        for trip in trips
        for event in trip["annotations"]
        if event["type"] == kind
        and float(event.get("speed_kmh", 0.0)) >= 50.0
        and (levels is None or int(event.get("uah_level", 1)) in levels)
    )


def pooled_f1(
    found: int,
    missed: int,
    extra: int,
) -> float:
    """Calculate F1 from pooled event counts."""
    precision = found / (found + extra) if found + extra else 0.0
    recall = found / (found + missed) if found + missed else 0.0

    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def run_lodo(
    trips: list[dict[str, Any]],
    base_cfg: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Tune on five drivers and evaluate on each held-out driver."""
    drivers = sorted({trip["driver_id"] for trip in trips})
    results = {}

    for kind in EVENT_TYPES:
        print(f"\n{'=' * 60}\nTUNING {kind}\n{'=' * 60}")

        results[kind] = []

        severe_annotation_count = count_annotations(
            trips,
            kind,
            levels=SEVERE_LEVELS,
        )

        for held_out in drivers:
            train = [trip for trip in trips if trip["driver_id"] != held_out]

            test = [trip for trip in trips if trip["driver_id"] == held_out]

            # Existing all-severity evaluation.
            threshold, train_score = tune_threshold(
                train,
                base_cfg,
                kind,
            )

            test_cfg = copy.deepcopy(base_cfg)
            set_threshold(test_cfg, kind, threshold)

            test_score = aggregate_kind(
                test,
                test_cfg,
                kind,
            )

            rates = event_rates_by_behavior(
                test,
                test_cfg,
                kind,
            )

            # Separate severity-focused evaluation.
            severe_result = None

            if kind != "harsh_accel" and severe_annotation_count > 0:
                severe_threshold, severe_train_score = tune_threshold(
                    train,
                    base_cfg,
                    kind,
                    levels_to_score=SEVERE_LEVELS,
                )

                severe_cfg = copy.deepcopy(base_cfg)
                set_threshold(
                    severe_cfg,
                    kind,
                    severe_threshold,
                )

                severe_test_score = aggregate_kind(
                    test,
                    severe_cfg,
                    kind,
                    levels_to_score=SEVERE_LEVELS,
                )

                severe_result = {
                    "threshold": severe_threshold,
                    "train": severe_train_score,
                    "test": severe_test_score,
                }

            fold = {
                "held_out_driver": held_out,
                "threshold": threshold,
                "train": train_score,
                "test": test_score,
                "event_rates": rates,
                "levels_2_3": severe_result,
            }

            results[kind].append(fold)

            print(
                f"{held_out}: threshold={threshold:.2f} | "
                f"train F1={train_score['f1']:.3f} | "
                f"test F1={test_score['f1']:.3f} | "
                f"found={test_score['found']} | "
                f"missed={test_score['missed']} | "
                f"extra={test_score['extra']}"
            )

            for level in (1, 2, 3):
                level_score = test_score["levels"][level]

                print(
                    f"    Level {level}: "
                    f"found={level_score['found']} | "
                    f"missed={level_score['missed']} | "
                    f"total={level_score['total']} | "
                    f"recall={level_score['recall']}"
                )

            for behavior, values in sorted(rates.items()):
                print(
                    f"    {behavior}: "
                    f"{values['events']:.0f} events / "
                    f"{values['hours']:.2f} hours = "
                    f"{values['events_per_hour']:.2f} events/hour"
                )

        # Pooled all-level event rates.
        pooled = {
            "aggressive": {
                "events": 0.0,
                "hours": 0.0,
            },
            "normal": {
                "events": 0.0,
                "hours": 0.0,
            },
        }

        for fold in results[kind]:
            for behavior, values in fold["event_rates"].items():
                pooled[behavior]["events"] += values["events"]
                pooled[behavior]["hours"] += values["hours"]

        print(f"\nPOOLED {kind.upper()} EVENTS PER HOUR")

        for behavior, values in pooled.items():
            rate = values["events"] / values["hours"] if values["hours"] > 0 else 0.0

            print(
                f"{behavior}: {values['events']:.0f} events / "
                f"{values['hours']:.4f} hours = "
                f"{rate:.2f} events/hour"
            )

        # Separate pooled L2-L3 table.
        print(f"\nLODO SEVERITY RESULTS: {kind.upper()} (LEVELS 2-3 ONLY)")

        if kind == "harsh_accel":
            print(
                f"Insufficient data: only "
                f"{severe_annotation_count} eligible L2-L3 "
                "annotations across all drivers."
            )
            continue

        if severe_annotation_count == 0:
            print("No eligible L2-L3 annotations.")
            continue

        pooled_severe = {
            "found": 0,
            "missed": 0,
            "extra": 0,
        }

        selected_thresholds = []

        for fold in results[kind]:
            severe = fold["levels_2_3"]

            if severe is None:
                continue

            score = severe["test"]

            for key in pooled_severe:
                pooled_severe[key] += score[key]

            selected_thresholds.append(severe["threshold"])

            print(
                f"{fold['held_out_driver']}: "
                f"threshold={severe['threshold']:.2f} | "
                f"F1={score['f1']:.3f} | "
                f"found={score['found']} | "
                f"missed={score['missed']} | "
                f"extra={score['extra']}"
            )

        pooled_severe["f1"] = pooled_f1(
            pooled_severe["found"],
            pooled_severe["missed"],
            pooled_severe["extra"],
        )

        print("\nPOOLED L2-L3 RESULTS")

        print(
            f"Found={pooled_severe['found']} | "
            f"Missed={pooled_severe['missed']} | "
            f"Extra={pooled_severe['extra']} | "
            f"F1={pooled_severe['f1']:.3f}"
        )

        if selected_thresholds:
            print(
                "Selected thresholds by fold: "
                + ", ".join(f"{value:.2f}" for value in selected_thresholds)
            )

    return results


def main(argv: list[str] | None = None) -> None:
    """Run baseline evaluation and leave-one-driver-out tuning."""
    parser = argparse.ArgumentParser(description="Evaluate UAH motion-event detector thresholds.")

    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=("Event threshold YAML configuration. Defaults to configs/events.yaml."),
    )

    args = parser.parse_args(argv)

    trips = load_uah_trips()
    cfg = load_event_config(args.config)

    print(f"Loaded {len(trips)} UAH trips")
    print(f"Drivers: {sorted({trip['driver_id'] for trip in trips})}")

    print(f"Configuration: {args.config if args.config else 'default configs/events.yaml'}")

    print("\nCURRENT THRESHOLD BASELINE")

    baseline = evaluate_all(trips, cfg)

    for kind, result in baseline.items():
        print(
            f"{kind}: found={result['found']}, "
            f"missed={result['missed']}, "
            f"extra={result['extra']}, "
            f"F1={result['f1']:.3f}"
        )

    print("\nLEAVE-ONE-DRIVER-OUT TUNING")

    run_lodo(trips, cfg)


if __name__ == "__main__":
    main()
