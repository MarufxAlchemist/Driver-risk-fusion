"""Unit tests for UAH motion-event evaluation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from driverisk.data import schema as S

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluate_events_uah.py"

SPEC = importlib.util.spec_from_file_location("evaluate_events_uah", SCRIPT_PATH)
assert SPEC is not None
assert SPEC.loader is not None

EVALUATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EVALUATOR)

MIN_SPEED_MPS = EVALUATOR.MIN_SPEED_MPS
_maximum_matching = EVALUATOR._maximum_matching
eligible_segments = EVALUATOR.eligible_segments
score_events = EVALUATOR.score_events
tune_threshold = EVALUATOR.tune_threshold


def _event(kind: str, onset: float, **extra) -> dict:
    return {"type": kind, "onset_s": onset, **extra}


def test_matching_is_one_to_one() -> None:
    detections = [
        _event("harsh_brake", 0.0),
        _event("harsh_brake", 1.0),
    ]
    annotations = [
        _event("harsh_brake", -0.5),
        _event("harsh_brake", 0.5),
    ]

    matches = _maximum_matching(detections, annotations)

    assert len(matches) == 2
    assert matches == [(0, 0), (1, 1)]


def test_matching_accepts_exactly_one_second() -> None:
    detections = [_event("harsh_brake", 10.0)]
    annotations = [_event("harsh_brake", 11.0)]

    assert _maximum_matching(detections, annotations) == [(0, 0)]


def test_matching_rejects_events_outside_tolerance() -> None:
    detections = [_event("harsh_brake", 10.0)]
    annotations = [_event("harsh_brake", 11.01)]

    assert _maximum_matching(detections, annotations) == []


def test_score_events_counts_found_missed_and_extra() -> None:
    detections = [
        _event("harsh_brake", 10.0),
        _event("harsh_accel", 20.0),
        _event("harsh_accel", 40.0),
        _event("sharp_turn", 30.0),
    ]

    annotations = [
        _event("harsh_brake", 11.0, speed_kmh=60, uah_level=2),
        _event("harsh_brake", 15.0, speed_kmh=60, uah_level=1),
        _event("harsh_accel", 20.0, speed_kmh=60, uah_level=1),
        _event("harsh_accel", 50.0, speed_kmh=60, uah_level=2),
        _event("sharp_turn", 31.0, speed_kmh=60, uah_level=3),
    ]

    result = score_events(detections, annotations)

    assert result["harsh_brake"]["found"] == 1
    assert result["harsh_brake"]["missed"] == 1
    assert result["harsh_brake"]["extra"] == 0

    assert result["harsh_accel"]["found"] == 1
    assert result["harsh_accel"]["missed"] == 1
    assert result["harsh_accel"]["extra"] == 1

    assert result["sharp_turn"]["found"] == 1
    assert result["sharp_turn"]["missed"] == 0
    assert result["sharp_turn"]["extra"] == 0


def test_score_events_reports_annotation_levels() -> None:
    detections = [
        _event("harsh_brake", 10.0),
        _event("harsh_brake", 20.0),
    ]

    annotations = [
        _event("harsh_brake", 10.5, speed_kmh=60, uah_level=1),
        _event("harsh_brake", 20.5, speed_kmh=60, uah_level=2),
        _event("harsh_brake", 30.0, speed_kmh=60, uah_level=3),
    ]

    result = score_events(detections, annotations)["harsh_brake"]

    assert result["levels"][1] == {
        "found": 1,
        "missed": 0,
        "total": 1,
        "recall": 1.0,
    }
    assert result["levels"][2]["found"] == 1
    assert result["levels"][3]["missed"] == 1
    assert result["levels"][3]["recall"] == 0.0


def test_annotations_below_50_kmh_are_excluded() -> None:
    annotations = [
        _event("harsh_brake", 10.0, speed_kmh=60, uah_level=1),
        _event("harsh_brake", 20.0, speed_kmh=40, uah_level=1),
    ]

    result = score_events([], annotations)["harsh_brake"]

    assert result["found"] == 0
    assert result["missed"] == 1
    assert result["levels"][1]["total"] == 1


def test_eligible_segments_apply_speed_mask_and_logged_period() -> None:
    n = 10
    frame = pd.DataFrame(
        {
            S.COL_T: np.arange(n, dtype=float) * S.STEP_S,
            S.MOTION_PREFIX + "speed": np.full(n, MIN_SPEED_MPS + 1),
            S.COL_MASK_M: np.ones(n, dtype=bool),
        }
    )

    # One low-speed sample and one masked sample must be excluded.
    frame.loc[3, S.MOTION_PREFIX + "speed"] = MIN_SPEED_MPS - 1
    frame.loc[7, S.COL_MASK_M] = False

    segments = eligible_segments(frame, [[0.0, 0.5]])

    selected = [len(segment) for segment in segments]

    assert sum(selected) == 5
    assert all(segment[S.MOTION_PREFIX + "speed"].min() >= MIN_SPEED_MPS for segment in segments)


def test_no_logged_period_returns_no_segments() -> None:
    frame = pd.DataFrame(
        {
            S.COL_T: np.arange(10, dtype=float) * S.STEP_S,
            S.MOTION_PREFIX + "speed": np.full(10, 15.0),
            S.COL_MASK_M: np.ones(10, dtype=bool),
        }
    )

    assert eligible_segments(frame, []) == []


def test_tune_threshold_selects_best_candidate_and_passes_levels(
    monkeypatch,
) -> None:
    candidates = EVALUATOR.THRESHOLD_CANDIDATES["harsh_brake"]
    evaluated = []
    levels = {2, 3}

    def fake_set_threshold(cfg, kind, value):
        cfg["test_threshold"] = value

    def fake_aggregate_kind(
        trips,
        cfg,
        kind,
        levels_to_score=None,
    ):
        value = cfg["test_threshold"]
        evaluated.append((value, levels_to_score))

        f1 = 0.9 if value == candidates[-1] else 0.1

        return {
            "f1": f1,
            "precision": 0.5,
        }

    monkeypatch.setattr(EVALUATOR, "set_threshold", fake_set_threshold)
    monkeypatch.setattr(EVALUATOR, "aggregate_kind", fake_aggregate_kind)

    best_value, best_score = tune_threshold(
        train_trips=[],
        base_cfg={},
        kind="harsh_brake",
        levels_to_score=levels,
    )

    assert len(evaluated) == len(candidates)
    assert [value for value, _ in evaluated] == candidates
    assert all(scored_levels == levels for _, scored_levels in evaluated)

    assert best_value == candidates[-1]
    assert best_score["f1"] == 0.9
