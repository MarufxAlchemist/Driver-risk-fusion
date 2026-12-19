"""Regression tests on the REAL UAH-DriveSet and DMD files. Skipped unless the data is on disk.

The datasets are not in git (licences), so CI skips these; they run on a machine that has
`data/raw/uah_driveset` and `data/raw/dmd`. Every expected number below was measured on the real
files on 2026-11-18 (docs/PROGRESS.md) and guards the quirks the loaders had to learn:
NORMAL1/NORMAL2 folder names, 12-column GPS, lane states 1 and 2, attitude in radians (checked
2026-12-04), repeated start-up timestamps, one exact duplicated block, unsorted and empty event
files, editor backup files.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from driverisk.data import dmd as D
from driverisk.data import schema as S
from driverisk.data import uah as U
from driverisk.utils.paths import data_dir

UAH_ROOT = data_dir() / "raw" / "uah_driveset"
DMD_ROOT = data_dir() / "raw" / "dmd"

needs_uah = pytest.mark.skipif(not UAH_ROOT.is_dir(), reason="data/raw/uah_driveset not present")
needs_dmd = pytest.mark.skipif(not DMD_ROOT.is_dir(), reason="data/raw/dmd not present")


def _route(fragment: str) -> Path:
    hits = [p for p in U.find_route_folders(UAH_ROOT) if fragment in p.name]
    assert len(hits) == 1, (fragment, hits)
    return hits[0]


@needs_uah
def test_all_forty_routes_are_found_and_parse() -> None:
    folders = U.find_route_folders(UAH_ROOT)
    assert len(folders) == 40
    routes = [U.parse_route_folder(f) for f in folders]
    assert {r.behaviour for r in routes} == {"NORMAL", "DROWSY", "AGGRESSIVE"}
    assert sum(r.behaviour_raw in ("NORMAL1", "NORMAL2") for r in routes) == 10
    assert len({r.driver_id for r in routes}) == 6


@needs_uah
@pytest.mark.parametrize(
    ("fragment", "check"),
    [
        ("D1-NORMAL1-SECONDARY", "digit behaviour"),
        ("D6-DROWSY-MOTORWAY", "duplicated block"),
        ("D4-NORMAL2-SECONDARY", "empty events file"),
        ("D1-DROWSY-MOTORWAY", "unsorted events"),
        ("D5-DROWSY-MOTORWAY", "backup file"),
    ],
)
def test_the_quirky_real_routes_convert_and_validate(fragment: str, check: str) -> None:
    cfg, label_map = U.load_uah_config(), U.load_label_map()
    folder = _route(fragment)
    trip = U.convert_route(folder, "uah_d01_20151111_01", cfg, label_map)
    from driverisk.data.validate import validate_trip_frame

    assert validate_trip_frame(trip.frame, trip.meta) == [], check
    assert trip.frame["m_yaw_rate"].isna().all()  # yaw column is mis-scaled, never used
    # roll is about -1.56 rad in every real file, so in degrees it must be near -89
    assert trip.frame["m_roll"].median() == pytest.approx(-89.0, abs=3.0)
    assert np.isfinite(trip.frame["m_speed"]).mean() > 0.95
    assert trip.frame["m_acc_long"].abs().max() > 0.1  # not all zero: converted, not dropped


@needs_uah
def test_real_units_and_the_event_type_semantics() -> None:
    """Braking events must show negative acc_long, accelerations positive (Z axis, + forward)."""
    cfg, label_map = U.load_uah_config(), U.load_label_map()
    trip = U.convert_route(_route("D1-AGGRESSIVE-MOTORWAY"), "uah_d01_20151111_01", cfg, label_map)
    f = trip.frame
    t = f[S.COL_T].to_numpy(np.float64)
    peaks = {"harsh_brake": [], "harsh_accel": []}
    for e in trip.events:
        if e["type"] in peaks:
            w = (t >= e["onset_s"] - 1.5) & (t <= e["onset_s"] + 1.5)
            x = f["m_acc_long"].to_numpy(np.float64)[w]
            peaks[e["type"]].append(x[np.nanargmax(np.abs(x))])
    assert len(peaks["harsh_brake"]) >= 3
    assert np.mean(np.array(peaks["harsh_brake"]) < 0) > 0.9
    assert np.nanmax(np.abs(f["m_acc_long"])) < 4.0 * 9.80665  # sane m/s^2
    assert np.nanmedian(np.abs(f["m_acc_vert"])) < 0.5  # no gravity left in the vertical axis


@needs_uah
def test_aggressive_trips_have_more_events_than_normal_ones() -> None:
    cfg, label_map = U.load_uah_config(), U.load_label_map()
    rate = {}
    for key in ("D2-AGGRESSIVE-MOTORWAY", "D2-NORMAL-MOTORWAY"):
        trip = U.convert_route(_route(key), "uah_d02_20151120_01", cfg, label_map)
        segs = trip.meta["inertial_events"]["logged_segments_s"]
        hours = sum(b - a + S.STEP_S for a, b in segs) / 3600  # only time above 50 km/h counts
        rate[key] = len(trip.events) / hours
    assert rate["D2-AGGRESSIVE-MOTORWAY"] > 2 * rate["D2-NORMAL-MOTORWAY"]


DMD_EXPECTED = {  # session -> (frames in annotation, kept micro_sleep events), measured 2026-11-18
    "gA_1_s5": (5481, 6),
    "gA_5_s5": (5287, 4),
    "gB_6_s5": (5410, 1),
}


@needs_dmd
@pytest.mark.parametrize("session", sorted(DMD_EXPECTED))
def test_dmd_drowsiness_annotations_parse_with_no_unknown_label(session: str) -> None:
    path = next(DMD_ROOT.rglob(f"{session}_*_rgb_ann_drowsiness.json"))
    doc = D.load_openlabel(path)
    res = D.dmd_labels(doc, D.load_label_map(), fps=29.76)
    n_frames, n_micro = DMD_EXPECTED[session]
    assert res.report.n_frames == n_frames
    assert res.report.unknown_labels == {} and res.report.problems == []
    assert res.report.conflict_frames == 0
    assert sum(e["type"] == "micro_sleep" for e in res.events) == n_micro
    labelled = res.y_cls[res.y_cls != S.UNLABELED]
    assert set(labelled.tolist()) <= {S.CLASS_TO_ID["drowsy"]}  # these files carry no normal label


DISTRACTION_SESSIONS = sorted(DMD_ROOT.rglob("*_rgb_ann_distraction.json"))


@needs_dmd
@pytest.mark.skipif(not DISTRACTION_SESSIONS, reason="no DMD distraction files")
def test_dmd_distraction_annotations_parse_and_give_both_classes() -> None:
    label_map = D.load_label_map()
    found: set[int] = set()
    for path in DISTRACTION_SESSIONS:
        res = D.dmd_labels(D.load_openlabel(path), label_map, fps=29.76)
        assert res.report.unknown_labels == {} and res.report.problems == [], path.name[:7]
        found |= set(res.y_cls.tolist())
    assert found == {S.UNLABELED, S.CLASS_TO_ID["normal"], S.CLASS_TO_ID["distracted"]}


DMD_CACHE = data_dir() / "interim" / "dmd"
needs_dmd_cache = pytest.mark.skipif(
    not (DMD_ROOT.is_dir() and DMD_CACHE.is_dir() and any(DMD_CACHE.glob("*.npz"))),
    reason="no cached DMD landmarks (run scripts/process_dmd.py with the vision group)",
)


@needs_dmd_cache
def test_dmd_eye_closure_detection_matches_the_human_annotation() -> None:
    """Eye-closure from EAR vs the human eyes_state labels, pooled over every cached DMD session.

    Recalibrated 2026-12-18 for the drowsiness drivers: 16 sessions / 13 drivers now carry
    eyes_state labels (was 3). Measured F1 0.943 at the default threshold 0.15, which a sweep over
    0.10-0.22 confirms is the optimal single global threshold (peak 0.9428 at 0.15-0.155). The old
    0.98 was the 3-session figure; one global EAR threshold cannot reach 0.95 across 13 drivers
    because two of them (gB/7, gE/29) vary in opposite directions -- the per-person effect that
    B3-relative is meant to absorb. The 0.93 bar still catches any real EAR-pipeline regression.
    """
    from driverisk.data import dmd_trips as T
    from driverisk.features import vision as V

    cfg = V.load_vision_config()
    truth_all, pred_all = [], []
    for s in T.find_sessions(DMD_ROOT):
        path = T.cache_path(DMD_CACHE, s.stem)
        if not path.is_file():
            continue
        c = T.load_landmark_cache(path)
        n = len(c.t)
        closed = np.zeros(n, bool)
        open_ = np.zeros(n, bool)
        for iv in D.parse_openlabel(D.load_openlabel(s.annotation)).intervals:
            span = slice(iv.frame_start, min(iv.frame_end + 1, n))
            if iv.label == "eyes_state/close":
                closed[span] = True
            elif iv.label == "eyes_state/open":
                open_[span] = True
        aspect = c.size[1] / c.size[0]
        for i in np.flatnonzero(closed | open_):
            if np.isnan(c.landmarks[i, 0, 0]):
                continue
            mat = None if np.isnan(c.matrices[i]).any() else c.matrices[i]
            ear = V.frame_features(c.landmarks[i], mat, cfg, None, aspect)["ear_mean"]
            if np.isfinite(ear):
                truth_all.append(bool(closed[i]))
                pred_all.append(ear < cfg["ear_threshold"])
    truth, pred = np.array(truth_all), np.array(pred_all)
    assert len(truth) > 5000 and truth.mean() > 0.05
    tp, fp, fn = (pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum()
    assert 2 * tp / (2 * tp + fp + fn) > 0.93


DMD_PROCESSED = data_dir() / "processed" / "dmd"


@needs_dmd
@pytest.mark.skipif(
    not any(DMD_PROCESSED.glob("*_01_meta.json")) or not DISTRACTION_SESSIONS,
    reason="no processed DMD distraction trips",
)
def test_dmd_head_pose_signs_match_what_the_driver_does() -> None:
    """Contract 4.1: yaw + = driver's right, pitch + = up. Measured 2026-12-15: yaw -16 deg when
    texting left, +16 right, +42 towards the passenger; pitch falls in both texting cases."""
    median: dict[str, list[np.ndarray]] = {}
    annotations = {p.name: p for p in DISTRACTION_SESSIONS}
    for meta_path in sorted(DMD_PROCESSED.glob("*_meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ann = annotations.get(meta["dmd"]["annotation"])
        if ann is None:
            continue
        frame = pd.read_parquet(DMD_PROCESSED / f"{meta['trip_id']}.parquet")
        pose = frame[["v_head_yaw", "v_head_pitch"]].to_numpy()
        rate = meta["dmd"]["video_fps"] * S.STEP_S  # video frames per step
        steps: dict[str, list[np.ndarray]] = {}
        for iv in D.parse_openlabel(D.load_openlabel(ann)).intervals:
            span = slice(int(np.ceil(iv.frame_start / rate)), int(iv.frame_end / rate) + 1)
            steps.setdefault(iv.label.split("/")[1], []).append(pose[span])
        base = np.nanmedian(np.concatenate(steps["safe_drive"]), axis=0)
        for name in ("texting_left", "texting_right", "talking_to_passenger"):
            if name in steps:
                value = np.nanmedian(np.concatenate(steps[name]), axis=0) - base
                median.setdefault(name, []).append(value)
    mean = {k: np.mean(v, axis=0) for k, v in median.items()}
    assert mean["texting_left"][0] < -5 < 5 < mean["texting_right"][0]
    assert mean["talking_to_passenger"][0] > 20  # the passenger sits on the right (Spain)
    assert mean["texting_left"][1] < 0 and mean["texting_right"][1] < 0
