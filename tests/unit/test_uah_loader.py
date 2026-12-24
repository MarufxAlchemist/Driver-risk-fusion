"""UAH-DriveSet loader (P1-B1) on a synthetic UAH-like tree whose answers are known exactly.

The tree is modelled on the REAL download, which was inspected on 2026-11-18 (docs/PROGRESS.md):
folder names with a digit after the behaviour (NORMAL1), a 12-column RAW_GPS, lane-detector state
codes 1 and 2 = detected and 0, -1, -9 = not detected, and roll / pitch / yaw in radians (checked
2026-12-04; the yaw column turns with the car at only about half the GPS rate, so it is not
used). The values are synthetic, so these tests prove the conversion maths and the loud
failures, not the real file contents.

Every synthetic route lasts 60 s (raw timestamps start at 1000 s to test the t0 shift):
- accelerometer at 10 Hz, in G: braking of 0.3 G on Z for 20 <= t < 23 s, lateral 0.2 G on Y
  for 30 <= t < 32 s, vertical X = 0; roll 2 deg, pitch -1.5 deg, yaw constant 0.3 deg, all
  written in radians as in the real files
- GPS (12 columns) at 1 Hz at t = 0.5, 1.5, ...: 90 km/h before 40 s, 30 km/h after; course
  constant
- lane detection at 20 Hz: offset 0.3 sin(2 pi t / 10) m, detector state 2; state 0 (offset
  forced to 0) for 10-12 s, state 1 (low confidence, offset valid) for 14-16 s, state -9
  (offset -9) for 18-19 s
- inertial events: braking at 20.5 s (90 km/h), turning at 31 s (90 km/h), acceleration at
  45 s (30 km/h, below the 50 km/h logging limit, so it must be dropped)
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from driverisk.data import schema as S
from driverisk.data import uah as U
from driverisk.data.validate import validate_processed_dir
from driverisk.features import motion as F
from driverisk.utils.paths import repo_root

G = 9.80665
T0 = 1000.0
DURATION = 60.0
ROUTES = {
    # folder name: (driver id, trip id)
    "20151111123124-25km-D1-NORMAL-MOTORWAY": ("d01", "uah_d01_20151111_01"),
    "20151111134545-16km-D1-AGGRESSIVE-SECONDARY": ("d01", "uah_d01_20151111_02"),
    "20151120160000-25km-D2-NORMAL1-SECONDARY": ("d02", "uah_d02_20151120_01"),
    "20151121093000-25km-D2-AGGRESSIVE-MOTORWAY": ("d02", "uah_d02_20151121_01"),
}
EVENTS_AGGRESSIVE = [(20.5, 1, 2), (31.0, 2, 3), (45.0, 3, 1)]  # (t, type, level)
EVENTS_NORMAL = [(20.5, 1, 1)]


def _acc_table(n_cols: int = 11) -> np.ndarray:
    t = np.round(np.arange(0.0, DURATION, 0.1), 6)
    ax = np.zeros_like(t)
    ay = np.where((t >= 30) & (t < 32), 0.2, 0.0)
    az = np.where((t >= 20) & (t < 23), -0.3, 0.0)
    cols = [
        T0 + t, np.ones_like(t), ax, ay, az, ax, ay, az,
        *(np.full_like(t, np.radians(deg)) for deg in (2.0, -1.5, 0.3)),
    ]  # fmt: skip
    return np.column_stack(cols[:n_cols])


def _gps_table() -> np.ndarray:
    t = np.arange(0.5, DURATION, 1.0)
    speed = np.where(t < 40, 90.0, 30.0)
    z = np.zeros_like(t)
    # real file: t, speed, lat, lon, alt, vert acc, horiz acc, course, difcourse, then 0 0 0
    return np.column_stack([T0 + t, speed, z + 40.4, z - 3.6, z + 600, z + 5, z + 5, z + 90, z,
                            z, z, z])  # fmt: skip


def _lane_table() -> np.ndarray:
    t = np.round(np.arange(0.0, DURATION, 0.05), 6)
    x = 0.3 * np.sin(2 * np.pi * t / 10.0)
    state = np.full_like(t, 2.0)
    state[(t >= 10) & (t < 12)] = 0.0
    state[(t >= 14) & (t < 16)] = 1.0
    state[(t >= 18) & (t < 19)] = -9.0
    x = np.where(state == 0, 0.0, np.where(state == -9, -9.0, x))  # what the real file holds
    return np.column_stack([T0 + t, x, np.zeros_like(t), np.full_like(t, 3.5), state])


def _events_table(events: list[tuple[float, int, int]]) -> np.ndarray:
    rows = [[T0 + t, typ, lvl, 40.4, -3.6, 20151111123124] for t, typ, lvl in events]
    return np.array(rows, dtype=np.float64).reshape(-1, 6)


def _save(path: Path, table: np.ndarray) -> None:
    np.savetxt(path, table, fmt="%.6f")


def make_route(root: Path, name: str, *, acc_cols: int = 11) -> Path:
    driver = name.split("-")[2]
    folder = root / driver / name
    folder.mkdir(parents=True)
    _save(folder / "RAW_ACCELEROMETERS.txt", _acc_table(acc_cols))
    _save(folder / "RAW_GPS.txt", _gps_table())
    _save(folder / "PROC_LANE_DETECTION.txt", _lane_table())
    events = EVENTS_AGGRESSIVE if "AGGRESSIVE" in name else EVENTS_NORMAL
    _save(folder / "EVENTS_INERTIAL.txt", _events_table(events))
    (folder / "EVENTS_LIST_LANE_CHANGES.txt").write_text("", encoding="utf-8")  # not read
    return folder


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "raw"
    for name in ROUTES:
        make_route(root, name)
    return root


@pytest.fixture
def cfg() -> dict:
    return U.load_uah_config()


@pytest.fixture
def label_map() -> dict:
    return U.load_label_map()


@pytest.fixture
def aggressive(tree: Path, cfg: dict, label_map: dict) -> U.UAHTrip:
    folder = next(tree.rglob("20151111134545*"))
    return U.convert_route(folder, "uah_d01_20151111_02", cfg, label_map)


def _rows(frame: pd.DataFrame, lo: float, hi: float) -> pd.DataFrame:
    t = frame[S.COL_T].to_numpy(np.float64)
    return frame[(t > lo + 1e-6) & (t < hi - 1e-6)]


# --- folder names, ids, labels ---------------------------------------------------------------
def test_parse_route_folder_and_driver_token(tree: Path) -> None:
    r = U.parse_route_folder(next(tree.rglob("20151111134545*")))
    assert (r.driver_raw, r.driver_id, r.behaviour, r.road) == ("D1", "d01", "AGGRESSIVE",
                                                                "SECONDARY")  # fmt: skip
    assert r.day == "20151111" and r.timestamp == "20151111134545" and r.distance_km == 16.0


def test_digit_suffix_on_the_behaviour_is_the_same_behaviour(tree: Path) -> None:
    """Real folders are named ...-D2-NORMAL1-SECONDARY and ...-D2-NORMAL2-SECONDARY."""
    r = U.parse_route_folder(next(tree.rglob("20151120160000*")))
    assert r.behaviour == "NORMAL" and r.behaviour_raw == "NORMAL1" and r.road == "SECONDARY"
    r2 = U.parse_route_folder(Path("20151110180824-16km-D1-NORMAL2-SECONDARY"))
    assert (r2.behaviour, r2.behaviour_raw) == ("NORMAL", "NORMAL2")


def test_unparseable_folder_name_fails_loudly(tmp_path: Path) -> None:
    with pytest.raises(U.UAHFormatError, match="folder name"):
        U.parse_route_folder(tmp_path / "D1-normal-trip")


def test_trip_ids_number_trips_per_driver_and_day(tree: Path) -> None:
    routes = [U.parse_route_folder(f) for f in U.find_route_folders(tree)]
    ids = U.assign_trip_ids(routes)
    assert {r.folder.name: ids[r.folder] for r in routes} == {k: v[1] for k, v in ROUTES.items()}
    assert all(S.TRIP_ID_RE.match(v) for v in ids.values())


def test_label_map_maps_behaviours_to_contract_ids(label_map: dict) -> None:
    assert label_map == {
        "NORMAL": S.CLASS_TO_ID["normal"],
        "DROWSY": S.CLASS_TO_ID["drowsy"],
        "AGGRESSIVE": S.CLASS_TO_ID["aggressive"],
    }


def test_trip_label_is_trip_level(aggressive: U.UAHTrip, tree: Path, cfg, label_map) -> None:
    assert (aggressive.frame[S.COL_Y_CLS] == S.CLASS_TO_ID["aggressive"]).all()
    assert aggressive.frame[S.COL_Y_CLS].dtype == np.int8
    normal = U.convert_route(next(tree.rglob("20151111123124*")), "uah_d01_20151111_01", cfg,
                             label_map)  # fmt: skip
    assert (normal.frame[S.COL_Y_CLS] == S.CLASS_TO_ID["normal"]).all()
    assert normal.manifest_row["behavior_tag"] == "normal"
    assert normal.manifest_row["road_type"] == "motorway"


def test_unknown_behaviour_fails_loudly(tmp_path: Path, cfg: dict, label_map: dict) -> None:
    folder = make_route(tmp_path, "20151111123124-25km-D1-SLEEPY-MOTORWAY")
    with pytest.raises(U.UAHFormatError, match="SLEEPY"):
        U.convert_route(folder, "uah_d01_20151111_01", cfg, label_map)


# --- unit and axis conversion (contract 4.4) -------------------------------------------------
def test_braking_in_g_becomes_mps2_on_acc_long(aggressive: U.UAHTrip) -> None:
    f = aggressive.frame
    brake = _rows(f, 20.0 - 0.05, 23.0 - 0.05)["m_acc_long"].to_numpy()
    assert brake == pytest.approx(-0.3 * G, abs=1e-5)
    assert _rows(f, 5, 19.9)["m_acc_long"].to_numpy() == pytest.approx(0.0, abs=1e-6)
    turn = _rows(f, 30.0 - 0.05, 32.0 - 0.05)["m_acc_lat"].to_numpy()
    assert turn == pytest.approx(0.2 * G, abs=1e-5)
    assert np.nanmax(np.abs(f["m_acc_vert"].to_numpy())) == pytest.approx(0.0, abs=1e-6)


def test_step_k_covers_the_interval_ending_at_k(aggressive: U.UAHTrip) -> None:
    """Causal grid of motion.py: the raw sample at exactly 20.0 s lands in the step t = 20.0."""
    f = aggressive.frame.set_index(S.COL_T)
    t = f.index.to_numpy(np.float64)
    at = lambda s: f["m_acc_long"].to_numpy()[np.argmin(np.abs(t - s))]  # noqa: E731
    assert at(19.9) == pytest.approx(0.0, abs=1e-6)
    assert at(20.0) == pytest.approx(-0.3 * G, abs=1e-5)


def test_speed_kmh_to_mps_and_held_causally(aggressive: U.UAHTrip) -> None:
    f = aggressive.frame
    assert _rows(f, 1.0, 40.4)["m_speed"].to_numpy() == pytest.approx(25.0, abs=1e-5)
    assert _rows(f, 40.6, 59.9)["m_speed"].to_numpy() == pytest.approx(30 / 3.6, abs=1e-5)
    first = f[S.COL_T].to_numpy() < 0.5 - 1e-6  # before the first fix: no speed
    assert f.loc[first, "m_speed"].isna().all() and (f.loc[first, "m_gps_valid"] == 0).all()
    assert (_rows(f, 0.5, 59.9)["m_gps_valid"] == 1).all()


def test_yaw_rate_is_not_taken_from_the_yaw_column(aggressive: U.UAHTrip) -> None:
    """Real UAH: the yaw column turns with the car at only about half the GPS turn rate, with a
    route-dependent factor, so its derivative would be mis-scaled. yaw_rate is NaN (declared);
    the turn information is heading_rate from the GPS course."""
    assert aggressive.frame["m_yaw_rate"].isna().all()
    assert "m_yaw_rate" in aggressive.meta[S.META_ALL_NAN_KEY]
    assert "yaw" in json.dumps(aggressive.meta["notes"]).lower()


def test_roll_and_pitch_come_from_the_file_converted_from_radians(aggressive: U.UAHTrip) -> None:
    assert aggressive.frame["m_roll"].to_numpy() == pytest.approx(2.0, abs=1e-3)
    assert aggressive.frame["m_pitch"].to_numpy() == pytest.approx(-1.5, abs=1e-3)
    assert aggressive.meta["conversion"]["attitude"]["unit"] == "rad"


def test_attitude_beyond_two_pi_is_not_radians(tmp_path: Path, cfg: dict, label_map: dict) -> None:
    folder = make_route(tmp_path, "20151111134545-16km-D1-AGGRESSIVE-SECONDARY")
    table = _acc_table()
    table[:, 8] = 2.0 * 57.3  # roll written in degrees, config says radians
    _save(folder / "RAW_ACCELEROMETERS.txt", table)
    with pytest.raises(U.UAHFormatError, match="beyond 2 pi"):
        U.convert_route(folder, "uah_d01_20151111_02", cfg, label_map)


def test_attitude_in_degrees_is_passed_through(tree: Path, cfg: dict, label_map: dict) -> None:
    folder = next(tree.rglob("20151111134545*"))
    _save(folder / "RAW_ACCELEROMETERS.txt", np.column_stack([_acc_table()[:, :8],
          *(np.full(len(_acc_table()), d) for d in (2.0, -1.5, 0.3))]))  # fmt: skip
    deg_cfg = {**cfg, "attitude": {**cfg["attitude"], "unit": "deg"}}
    trip = U.convert_route(folder, "uah_d01_20151111_02", deg_cfg, label_map)
    assert trip.frame["m_roll"].to_numpy() == pytest.approx(2.0, abs=1e-5)
    bad_cfg = {**cfg, "attitude": {**cfg["attitude"], "unit": "grad"}}
    with pytest.raises(U.UAHFormatError, match="attitude.unit"):
        U.convert_route(folder, "uah_d01_20151111_02", bad_cfg, label_map)


def test_axis_signs_are_configurable(tree: Path, cfg: dict, label_map: dict) -> None:
    cfg["acceleration"]["axes"]["long"]["sign"] = -1
    trip = U.convert_route(next(tree.rglob("20151111134545*")), "uah_d01_20151111_02", cfg,
                           label_map)  # fmt: skip
    brake = _rows(trip.frame, 20.0 - 0.05, 23.0 - 0.05)["m_acc_long"].to_numpy()
    assert brake == pytest.approx(0.3 * G, abs=1e-5)


def test_lane_offset_and_drift_from_lane_detection(aggressive: U.UAHTrip) -> None:
    f = aggressive.frame
    t = f[S.COL_T].to_numpy(np.float64)
    lane = f["m_lane_offset"].to_numpy(np.float64)
    # state 0 (10.0-11.95 s) and state -9 (18.0-18.95 s) mean "no detection": NaN. The latest
    # sample of a step decides, so step t = 10.0 is already NaN and t = 12.0 is valid again.
    # State 1 (14-16 s) is a low-confidence DETECTION with a real offset: it must be kept.
    lost = ((t > 10.0 - 1e-6) & (t < 12.0 - 1e-6)) | ((t > 18.0 - 1e-6) & (t < 19.0 - 1e-6))
    assert np.isnan(lane[lost]).all() and np.isfinite(lane[np.isclose(t, 12.0)]).all()
    state1 = (t > 14.0) & (t < 16.0 - 1e-6)
    assert np.isfinite(lane[state1]).all()
    ok = (t > 0.05) & ~lost & (t < 59.9)
    # the last lane sample of step k is at t_k (20 Hz samples at k*0.1 - 0.05 and k*0.1)
    expected = 0.3 * np.sin(2 * np.pi * t[ok] / 10.0)
    assert lane[ok] == pytest.approx(expected, abs=1e-5)
    drift = pd.Series(lane).rolling(50, min_periods=10).std(ddof=0).to_numpy()
    got = f["m_lateral_drift_5s"].to_numpy(np.float64)
    both = np.isfinite(drift)
    assert np.isnan(got[~both]).all() and got[both] == pytest.approx(drift[both], abs=1e-5)


def test_vehicle_aligned_data_skips_alignment_estimation(aggressive: U.UAHTrip) -> None:
    align = aggressive.meta["alignment"]
    assert align["ok"] and align["R"] == np.eye(3).tolist()
    assert "not estimated" in align["reason"]


# --- vision side, pairing, meta --------------------------------------------------------------
def test_motion_only_trip_declares_all_vision_nan(aggressive: U.UAHTrip) -> None:
    f = aggressive.frame
    assert f[list(S.VISION_COLUMNS)].isna().all().all()
    assert not f[S.COL_MASK_V].any() and f[S.COL_MASK_M].all()
    assert set(S.VISION_COLUMNS) <= set(aggressive.meta[S.META_ALL_NAN_KEY])
    assert aggressive.manifest_row["pairing"] == "motion_only"
    assert aggressive.manifest_row["n_steps"] == len(f) == 600


# --- inertial events and the 50 km/h rule ----------------------------------------------------
def test_inertial_events_mapped_and_gated_at_50_kmh(aggressive: U.UAHTrip) -> None:
    ev = aggressive.events
    assert [(e["onset_s"], e["type"]) for e in ev] == [(20.5, "harsh_brake"), (31.0, "sharp_turn")]
    assert all(e["source"] == "uah_inertial" for e in ev)
    assert [e["uah_level"] for e in ev] == [2, 3]
    m = aggressive.meta["inertial_events"]
    assert m["min_speed_kmh"] == 50.0 and m["n_read"] == 3 and m["n_dropped_low_speed"] == 1
    assert "only above 50 km/h" in aggressive.meta["notes"]
    # where events can exist at all: held GPS speed above 50 km/h, from the first fix to 40.4 s
    assert m["logged_segments_s"] == [[0.5, 40.4]]


def test_min_level_filters_low_events(tree: Path, cfg: dict, label_map: dict) -> None:
    cfg["inertial_events"]["min_level"] = 3
    trip = U.convert_route(next(tree.rglob("20151111134545*")), "uah_d01_20151111_02", cfg,
                           label_map)  # fmt: skip
    assert [e["type"] for e in trip.events] == ["sharp_turn"]


# --- causality --------------------------------------------------------------------------------
def test_future_raw_samples_do_not_change_past_steps(tmp_path: Path, cfg, label_map) -> None:
    a = make_route(tmp_path / "a", "20151111134545-16km-D1-AGGRESSIVE-SECONDARY")
    b = make_route(tmp_path / "b", "20151111134545-16km-D1-AGGRESSIVE-SECONDARY")
    cut = T0 + 30.0
    for name, cols in (("RAW_ACCELEROMETERS.txt", [2, 3, 4, 8, 9, 10]), ("RAW_GPS.txt", [1]),
                       ("PROC_LANE_DETECTION.txt", [1])):  # fmt: skip
        tab = np.loadtxt(b / name)
        future = tab[:, 0] > cut + 1e-6
        tab[np.ix_(future, cols)] = tab[np.ix_(future, cols)] * 0.5 + 0.1
        _save(b / name, tab)
    fa = U.convert_route(a, "uah_d01_20151111_02", cfg, label_map).frame
    fb = U.convert_route(b, "uah_d01_20151111_02", cfg, label_map).frame
    past = fa[S.COL_T].to_numpy() <= 30.0 + 1e-6
    pd.testing.assert_frame_equal(fa[past], fb[past])
    assert not fa[~past].equals(fb[~past])


# --- loud failures ----------------------------------------------------------------------------
def test_wrong_column_count_fails_loudly(tmp_path: Path, cfg: dict, label_map: dict) -> None:
    folder = make_route(tmp_path, "20151111123124-25km-D1-NORMAL-MOTORWAY", acc_cols=10)
    with pytest.raises(U.UAHFormatError, match=r"RAW_ACCELEROMETERS.*10 columns.*expected 11"):
        U.convert_route(folder, "uah_d01_20151111_01", cfg, label_map)


def test_non_numeric_row_fails_loudly(tmp_path: Path) -> None:
    path = tmp_path / "RAW_GPS.txt"
    path.write_text("1.0 2.0 3.0\nfoo bar baz\n", encoding="utf-8")
    with pytest.raises(U.UAHFormatError, match="line 2"):
        U.read_numeric_table(path, 3)


def test_acceleration_not_in_g_fails_loudly(tmp_path: Path, cfg: dict, label_map: dict) -> None:
    folder = make_route(tmp_path, "20151111123124-25km-D1-NORMAL-MOTORWAY")
    tab = np.loadtxt(folder / "RAW_ACCELEROMETERS.txt")
    tab[:, 2:8] *= G
    tab[:, 2] += G  # looks like m/s^2 with gravity
    _save(folder / "RAW_ACCELEROMETERS.txt", tab)
    with pytest.raises(U.UAHFormatError, match="not in G"):
        U.convert_route(folder, "uah_d01_20151111_01", cfg, label_map)


def test_unexpected_gravity_on_vertical_fails_loudly(tmp_path: Path, cfg, label_map) -> None:
    folder = make_route(tmp_path, "20151111123124-25km-D1-NORMAL-MOTORWAY")
    tab = np.loadtxt(folder / "RAW_ACCELEROMETERS.txt")
    tab[:, [2, 5]] = 1.0  # X reads 1 G at rest: gravity is in the file
    _save(folder / "RAW_ACCELEROMETERS.txt", tab)
    with pytest.raises(U.UAHFormatError, match="gravity"):
        U.convert_route(folder, "uah_d01_20151111_01", cfg, label_map)
    cfg["acceleration"]["gravity_in_vertical"] = True
    trip = U.convert_route(folder, "uah_d01_20151111_01", cfg, label_map)
    assert trip.frame["m_acc_vert"].to_numpy() == pytest.approx(0.0, abs=1e-5)


def test_speed_out_of_range_fails_loudly(tmp_path: Path, cfg: dict, label_map: dict) -> None:
    folder = make_route(tmp_path, "20151111123124-25km-D1-NORMAL-MOTORWAY")
    tab = np.loadtxt(folder / "RAW_GPS.txt")
    tab[:, 1] *= 10.0
    _save(folder / "RAW_GPS.txt", tab)
    with pytest.raises(U.UAHFormatError, match="km/h"):
        U.convert_route(folder, "uah_d01_20151111_01", cfg, label_map)


def test_missing_required_file_fails_loudly(tmp_path: Path, cfg: dict, label_map: dict) -> None:
    folder = make_route(tmp_path, "20151111123124-25km-D1-NORMAL-MOTORWAY")
    (folder / "RAW_GPS.txt").unlink()
    with pytest.raises(U.UAHFormatError, match="RAW_GPS"):
        U.convert_route(folder, "uah_d01_20151111_01", cfg, label_map)


def test_ambiguous_file_prefix_fails_loudly(tmp_path: Path, cfg: dict, label_map: dict) -> None:
    folder = make_route(tmp_path, "20151111123124-25km-D1-NORMAL-MOTORWAY")
    _save(folder / "RAW_GPS_copy.txt", _gps_table())
    with pytest.raises(U.UAHFormatError, match="more than one"):
        U.convert_route(folder, "uah_d01_20151111_01", cfg, label_map)


def test_unknown_event_type_code_fails_loudly(tmp_path: Path, cfg, label_map) -> None:
    folder = make_route(tmp_path, "20151111123124-25km-D1-NORMAL-MOTORWAY")
    _save(folder / "EVENTS_INERTIAL.txt", _events_table([(20.5, 7, 1)]))
    with pytest.raises(U.UAHFormatError, match="type code 7"):
        U.convert_route(folder, "uah_d01_20151111_01", cfg, label_map)


def test_invalid_course_gives_nan_heading_rate(tmp_path: Path, cfg, label_map) -> None:
    folder = make_route(tmp_path, "20151111123124-25km-D1-NORMAL-MOTORWAY")
    tab = np.loadtxt(folder / "RAW_GPS.txt")
    tab[:, 7] = -1.0  # no valid course anywhere
    _save(folder / "RAW_GPS.txt", tab)
    trip = U.convert_route(folder, "uah_d01_20151111_01", cfg, label_map)
    assert trip.frame["m_heading_rate"].isna().all()
    assert "m_heading_rate" in trip.meta[S.META_ALL_NAN_KEY]
    assert trip.meta["conversion"]["gps_course_invalid_held"] == len(tab)


def test_missing_lane_file_gives_declared_nan_lane_columns(tmp_path, cfg, label_map) -> None:
    folder = make_route(tmp_path, "20151111123124-25km-D1-NORMAL-MOTORWAY")
    (folder / "PROC_LANE_DETECTION.txt").unlink()
    trip = U.convert_route(folder, "uah_d01_20151111_01", cfg, label_map)
    assert {"m_lane_offset", "m_lateral_drift_5s"} <= set(trip.meta[S.META_ALL_NAN_KEY])


# --- whole dataset, validator, script ---------------------------------------------------------
def test_process_dataset_passes_the_contract_validator(tree: Path, tmp_path: Path) -> None:
    out = tmp_path / "processed" / "uah"
    result = U.process_dataset(tree, out)
    assert not result.failures and len(result.trips) == 4
    report = validate_processed_dir(out)
    assert report.ok, report.errors
    assert report.n_trips == 4
    manifest = pd.read_csv(out / "manifest.csv", dtype={"driver_id": str})
    assert list(manifest.columns) == list(S.MANIFEST_COLUMNS)
    assert sorted(manifest["trip_id"]) == sorted(v[1] for v in ROUTES.values())
    assert set(manifest["dataset"]) == {"uah"} and set(manifest["pairing"]) == {"motion_only"}
    assert manifest["split"].isna().all()  # splits are assigned by the splits script
    events = json.loads((out / "uah_d02_20151121_01_events.json").read_text(encoding="utf-8"))
    assert len(events) == 2


def test_process_dataset_refuses_stale_output(tree: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    U.process_dataset(tree, out)
    with pytest.raises(FileExistsError):
        U.process_dataset(tree, out)
    assert not U.process_dataset(tree, out, overwrite=True).failures


def test_keep_going_collects_failures(tree: Path, tmp_path: Path) -> None:
    bad = next(tree.rglob("20151120160000*"))
    _save(bad / "RAW_ACCELEROMETERS.txt", _acc_table(10))
    with pytest.raises(U.UAHFormatError):
        U.process_dataset(tree, tmp_path / "strict")
    result = U.process_dataset(tree, tmp_path / "lenient", keep_going=True)
    assert len(result.trips) == 3 and [f[0].name for f in result.failures] == [bad.name]
    assert validate_processed_dir(tmp_path / "lenient").ok


def test_summary_per_behaviour(tree: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    U.process_dataset(tree, out)
    summary = U.summarize_by_behaviour(out)
    assert summary.loc["aggressive", "trips"] == 2 and summary.loc["normal", "trips"] == 2
    assert summary.loc["aggressive", "duration_min"] == pytest.approx(2.0)
    assert summary.loc["aggressive", "harsh_brake"] == 2 and summary.loc["normal", "harsh_brake"]
    assert summary.loc["aggressive", "sharp_turn"] == 2 and summary.loc["normal", "sharp_turn"] == 0
    assert summary.loc["aggressive", "events"] > summary.loc["normal", "events"]


def test_process_uah_script(tree: Path, tmp_path: Path, capsys) -> None:
    spec = importlib.util.spec_from_file_location(
        "process_uah", repo_root() / "scripts" / "process_uah.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / "out"
    assert module.main([str(tree), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "validator: OK" in text and "aggressive" in text and "UNVERIFIED" in text
    assert module.main([str(tmp_path / "nowhere"), "--out", str(out)]) == 2


# --- the additive helpers in features/motion.py ---------------------------------------------
def test_vehicle_frame_alignment_is_identity() -> None:
    a = F.vehicle_frame_alignment(gravity_included=False)
    assert a.ok and np.array_equal(a.R, np.eye(3)) and np.array_equal(a.g_dev, np.zeros(3))
    b = F.vehicle_frame_alignment(gravity_included=True)
    assert b.g_dev == pytest.approx([0.0, 0.0, G]) and b.up_dev == pytest.approx([0, 0, 1])


def test_resample_last_is_causal() -> None:
    t = np.array([0.0, 0.05, 0.1, 0.15, 0.31])
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    # step 0 = (-0.1, 0], step 1 = (0, 0.1], step 2 = (0.1, 0.2], step 3 = (0.2, 0.3]
    out = F.resample_last(t, x, 4)
    assert out[:3] == pytest.approx([1.0, 3.0, 4.0]) and np.isnan(out[3])
    x[2] = np.nan  # step 1's latest sample is NaN: skipped by default, kept with keep_nan
    assert F.resample_last(t, x, 4)[1] == pytest.approx(2.0)
    assert np.isnan(F.resample_last(t, x, 4, keep_nan=True)[1])


# --- found on the real download (2026-11-18) -------------------------------------------------
def _with_duplicate_start(folder: Path, n_dup: int = 4) -> None:
    """Real files start with a few samples that share a timestamp (system not yet active)."""
    tab = np.loadtxt(folder / "RAW_ACCELEROMETERS.txt")
    dup = np.repeat(tab[:1], n_dup, axis=0)
    dup[:, 1] = 0.0  # active flag 0
    dup[:, 2:5] += np.linspace(0.05, 0.2, n_dup)[:, None]  # unsettled values: must not be used
    _save(folder / "RAW_ACCELEROMETERS.txt", np.vstack([dup, tab]))


def test_repeated_timestamps_keep_the_last_row_and_are_counted(
    tmp_path: Path, cfg: dict, label_map: dict
) -> None:
    clean = make_route(tmp_path / "a", "20151111123124-25km-D1-NORMAL-MOTORWAY")
    dup = make_route(tmp_path / "b", "20151111123124-25km-D1-NORMAL-MOTORWAY")
    _with_duplicate_start(dup)
    ref = U.convert_route(clean, "uah_d01_20151111_01", cfg, label_map)
    got = U.convert_route(dup, "uah_d01_20151111_01", cfg, label_map)
    assert got.meta["timestamps"]["acc_rows_dropped_non_increasing"] == 4
    assert ref.meta["timestamps"]["acc_rows_dropped_non_increasing"] == 0
    pd.testing.assert_frame_equal(got.frame, ref.frame)  # the duplicates change nothing


def test_a_large_jump_back_in_time_fails_loudly(tmp_path: Path, cfg: dict, label_map: dict) -> None:
    folder = make_route(tmp_path, "20151111123124-25km-D1-NORMAL-MOTORWAY")
    tab = np.loadtxt(folder / "RAW_ACCELEROMETERS.txt")
    tab[300:, 0] -= 5.0  # the clock jumps back by 5 s half way
    _save(folder / "RAW_ACCELEROMETERS.txt", tab)
    with pytest.raises(U.UAHFormatError, match="back"):
        U.convert_route(folder, "uah_d01_20151111_01", cfg, label_map)


def test_too_many_repeated_timestamps_fail_loudly(
    tmp_path: Path, cfg: dict, label_map: dict
) -> None:
    folder = make_route(tmp_path, "20151111123124-25km-D1-NORMAL-MOTORWAY")
    _with_duplicate_start(folder, n_dup=100)  # 100 of 700 rows
    with pytest.raises(U.UAHFormatError, match="repeated"):
        U.convert_route(folder, "uah_d01_20151111_01", cfg, label_map)


def test_editor_backup_files_are_ignored(tmp_path: Path, cfg: dict, label_map: dict) -> None:
    """Some real folders hold EVENTS_INERTIAL.txt~ next to EVENTS_INERTIAL.txt."""
    folder = make_route(tmp_path, "20151111123124-25km-D1-NORMAL-MOTORWAY")
    _save(folder / "EVENTS_INERTIAL.txt~", _events_table(EVENTS_AGGRESSIVE))
    trip = U.convert_route(folder, "uah_d01_20151111_01", cfg, label_map)
    assert len(trip.events) == 1  # from EVENTS_INERTIAL.txt, not the backup


def test_config_matches_the_checked_real_format(cfg: dict) -> None:
    assert cfg["files"]["acc"]["n_cols"] == 11 and cfg["files"]["gps"]["n_cols"] == 12
    assert cfg["files"]["lane"]["n_cols"] == 5 and cfg["files"]["inertial"]["n_cols"] == 6
    assert cfg["lane"]["valid_states"] == [1, 2]
    assert cfg["attitude"]["yaw_source"] == "none" and cfg["attitude"]["unit"] == "rad"


def test_an_exact_copy_of_the_final_block_is_removed_and_counted(
    tmp_path: Path, cfg: dict, label_map: dict
) -> None:
    """Real D6 DROWSY-MOTORWAY: the last ~10 s of the accelerometer file appear twice."""
    clean = make_route(tmp_path / "a", "20151111123124-25km-D1-NORMAL-MOTORWAY")
    dup = make_route(tmp_path / "b", "20151111123124-25km-D1-NORMAL-MOTORWAY")
    tab = np.loadtxt(dup / "RAW_ACCELEROMETERS.txt")
    _save(dup / "RAW_ACCELEROMETERS.txt", np.vstack([tab, tab[-100:]]))  # 7 s copied again
    ref = U.convert_route(clean, "uah_d01_20151111_01", cfg, label_map)
    got = U.convert_route(dup, "uah_d01_20151111_01", cfg, label_map)
    assert got.meta["timestamps"]["acc_rows_dropped_exact_duplicates"] == 100
    pd.testing.assert_frame_equal(got.frame, ref.frame)


def test_a_copied_block_with_different_values_still_fails_loudly(
    tmp_path: Path, cfg: dict, label_map: dict
) -> None:
    folder = make_route(tmp_path, "20151111123124-25km-D1-NORMAL-MOTORWAY")
    tab = np.loadtxt(folder / "RAW_ACCELEROMETERS.txt")
    tail = tab[-100:].copy()
    tail[:, 4] += 0.01  # same timestamps, different values: not a harmless copy
    _save(folder / "RAW_ACCELEROMETERS.txt", np.vstack([tab, tail]))
    with pytest.raises(U.UAHFormatError, match="back"):
        U.convert_route(folder, "uah_d01_20151111_01", cfg, label_map)


def test_unsorted_event_rows_are_sorted_by_time(tmp_path: Path, cfg: dict, label_map: dict) -> None:
    """Real D1 DROWSY-MOTORWAY lists an event at 477.89 s before one at 474.05 s."""
    folder = make_route(tmp_path, "20151111134545-16km-D1-AGGRESSIVE-SECONDARY")
    _save(folder / "EVENTS_INERTIAL.txt", _events_table([(31.0, 2, 3), (20.5, 1, 2)]))
    trip = U.convert_route(folder, "uah_d01_20151111_02", cfg, label_map)
    assert [e["type"] for e in trip.events] == ["harsh_brake", "sharp_turn"]
    assert [e["onset_s"] for e in trip.events] == sorted(e["onset_s"] for e in trip.events)


def test_an_empty_events_file_means_no_events_not_an_error(
    tmp_path: Path, cfg: dict, label_map: dict
) -> None:
    """Real D4 NORMAL2-SECONDARY has a zero-byte EVENTS_INERTIAL.txt."""
    folder = make_route(tmp_path, "20151111123124-25km-D1-NORMAL-MOTORWAY")
    (folder / "EVENTS_INERTIAL.txt").write_text("", encoding="utf-8")
    trip = U.convert_route(folder, "uah_d01_20151111_01", cfg, label_map)
    assert trip.events == [] and trip.meta["events_annotated"] is True
  # imported; the dataset-level test below covers validation
def test_convert_route_applies_mid_trip_rotation(
    tree: Path,
    cfg: dict,
    label_map: dict,
) -> None:
    folder = next(tree.rglob("20151111134545*"))

    baseline = U.convert_route(
        folder,
        "uah_d01_20151111_02",
        cfg,
        label_map,
    )

    degraded = U.convert_route(
        folder,
        "uah_d01_20151111_02",
        cfg,
        label_map,
        degradation={
            "rotation_deg": (0, 0, 90),
            "rotation_start": 300,
        },
    )

    baseline_lat = baseline.frame["m_acc_lat"].to_numpy()
    degraded_lat = degraded.frame["m_acc_lat"].to_numpy()

    # Rotation must not change acceleration before sample 300.
    np.testing.assert_allclose(
        degraded_lat[:300],
        baseline_lat[:300],
        equal_nan=True,
    )

    # Rotation must change lateral acceleration after sample 300.
    assert not np.allclose(
        degraded_lat[300:],
        baseline_lat[300:],
        equal_nan=True,
    )


    # Timestamps and trip length must remain unchanged.
    assert len(degraded.frame) == len(baseline.frame)

    np.testing.assert_array_equal(
        degraded.frame[S.COL_T].to_numpy(),
        baseline.frame[S.COL_T].to_numpy(),
    )

    # Confirm degradation metadata.
    assert (
        degraded.meta["conversion"]["imu_degradation"]["rotation_start"]
        == 300
    )

    # Rotation starts at sample 300 (30 seconds at 10 Hz).
    # Confirm that conversion records the requested degradation.
    assert degraded.meta["conversion"]["imu_degradation"]["rotation_start"] == 300

    # Confirm that the conversion completed and produced valid trip data.
    assert len(degraded.frame) == len(baseline.frame)
    assert np.isfinite(degraded.frame[S.COL_T].to_numpy()).all()

def test_convert_route_applies_imu_noise(
    tree: Path,
    cfg: dict,
    label_map: dict,
) -> None:
    folder = next(tree.rglob("20151111134545*"))

    baseline = U.convert_route(
        folder, "uah_d01_20151111_02", cfg, label_map
    )

    noisy = U.convert_route(
        folder,
        "uah_d01_20151111_02",
        cfg,
        label_map,
        degradation={
            "snr_db": 10.0,
            "seed": 42,
        },
    )

    assert len(noisy.frame) == len(baseline.frame)

    np.testing.assert_array_equal(
        noisy.frame[S.COL_T].to_numpy(),
        baseline.frame[S.COL_T].to_numpy(),
    )

    assert not np.allclose(
        noisy.frame["m_acc_long"].to_numpy(),
        baseline.frame["m_acc_long"].to_numpy(),
        equal_nan=True,
    )

    assert noisy.meta["conversion"]["imu_degradation"]["snr_db"] == 10.0

def test_convert_route_applies_imu_dropout(
    tree: Path,
    cfg: dict,
    label_map: dict,
) -> None:
    folder = next(tree.rglob("20151111134545*"))

    baseline = U.convert_route(
        folder, "uah_d01_20151111_02", cfg, label_map
    )

    degraded = U.convert_route(
        folder,
        "uah_d01_20151111_02",
        cfg,
        label_map,
        degradation={
            "drop_fraction": 0.25,
            "seed": 42,
        },
    )

    base = baseline.frame
    changed = degraded.frame

    # Trip structure and timestamps must remain unchanged.
    assert len(changed) == len(base)

    np.testing.assert_array_equal(
        changed[S.COL_T].to_numpy(),
        base[S.COL_T].to_numpy(),
    )

    # Dropout should affect the extracted acceleration data.
    assert changed["m_acc_long"].isna().sum() > base["m_acc_long"].isna().sum()

    # Configuration must be recorded.
    assert degraded.meta["conversion"]["imu_degradation"]["drop_fraction"] == 0.25
