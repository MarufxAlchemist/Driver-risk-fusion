"""Data report (P1 gate): counts agree with `WindowDataset`, splits, Markdown, script."""

from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from driverisk.data import schema as S
from driverisk.data.datasets import WindowDataset
from driverisk.data.report import (
    EVENT_COLS,
    STEP_COLS,
    WINDOW_COLS,
    collect_trip_counts,
    render_report,
)
from driverisk.utils.paths import repo_root


@pytest.fixture(scope="module")
def trips(stub_dirs: list[Path]) -> pd.DataFrame:
    return collect_trip_counts(stub_dirs)


def _script():
    spec = importlib.util.spec_from_file_location(
        "data_report", repo_root() / "scripts" / "data_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_one_row_per_manifest_trip(trips: pd.DataFrame, stub_dirs: list[Path]) -> None:
    n = sum(len(pd.read_csv(d / "manifest.csv")) for d in stub_dirs)
    assert len(trips) == n and trips["trip_id"].is_unique


def test_window_counts_equal_what_the_dataset_yields(
    trips: pd.DataFrame, stub_dirs: list[Path]
) -> None:
    ds = WindowDataset(stub_dirs, None)
    want = Counter(int(ds[i]["y_cls"]) for i in range(len(ds)))
    for i, c in enumerate(S.CLASSES):
        assert trips[f"win_{c}"].sum() == want.get(i, 0), c
    assert trips["win_unlabelled"].sum() == want.get(S.UNLABELED, 0)
    assert trips[list(WINDOW_COLS)].to_numpy().sum() == len(ds)


def test_step_counts_cover_every_step(trips: pd.DataFrame, stub_dirs: list[Path]) -> None:
    for d in stub_dirs:
        manifest = pd.read_csv(d / "manifest.csv")
        for _, m in manifest.iterrows():
            row = trips.loc[trips["trip_id"] == m["trip_id"]].iloc[0]
            assert row[list(STEP_COLS)].sum() == m["n_steps"]
            assert row["hours"] == pytest.approx(m["n_steps"] * S.STEP_S / 3600.0)


def test_event_counts_match_the_events_files(trips: pd.DataFrame, stub_dirs: list[Path]) -> None:
    total = Counter()
    uncertain = 0
    for d in stub_dirs:
        for f in d.glob("*_events.json"):
            for e in json.loads(f.read_text(encoding="utf-8")):
                if e.get("uncertain", False):
                    uncertain += 1
                else:
                    total[e["type"]] += 1
    for col in EVENT_COLS:
        assert trips[col].sum() == total.get(col[3:], 0), col
    assert trips["ev_uncertain"].sum() == uncertain


def test_split_record_overrides_the_manifest(stub_dirs: list[Path]) -> None:
    base = collect_trip_counts(stub_dirs)
    drivers = {k: {"split": "test"} for k in base["driver"].unique()}
    moved = collect_trip_counts(stub_dirs, {"drivers": drivers})
    assert set(moved["split"]) == {"test"}
    one_missing = dict(list(drivers.items())[1:])
    with pytest.raises(KeyError, match="not in the split record"):
        collect_trip_counts(stub_dirs, {"drivers": one_missing})


def test_report_is_deterministic_and_has_no_paths(trips: pd.DataFrame, stub_root: Path) -> None:
    a = render_report(trips, command="cmd", split_name="s.json", split_sha256="ab" * 32)
    b = render_report(trips.sample(frac=1.0, random_state=1), command="cmd",
                      split_name="s.json", split_sha256="ab" * 32)  # fmt: skip
    assert a == b
    assert str(stub_root) not in a and str(stub_root.as_posix()) not in a
    for heading in ("## 1. Datasets", "## 3. Windows per class, per driver", "## 6. Gaps"):
        assert heading in a
    for driver in trips["driver"].unique():
        assert f"| {driver} |" in a


def test_gaps_name_absent_classes() -> None:
    row = {c: 0 for c in (*WINDOW_COLS, *STEP_COLS, *EVENT_COLS)}
    frame = pd.DataFrame(
        [
            {**row, "dataset": "uah", "driver": "uah:d01", "trip_id": "a", "split": "train",
             "pairing": "motion_only", "behavior_tag": "normal", "hours": 1.0,
             "mask_v_frac": 0.0, "mask_m_frac": 1.0, "ev_uncertain": 0,
             "win_normal": 5, "win_drowsy": 3},
            {**row, "dataset": "uah", "driver": "uah:d02", "trip_id": "b", "split": "test",
             "pairing": "motion_only", "behavior_tag": "normal", "hours": 1.0,
             "mask_v_frac": 0.0, "mask_m_frac": 1.0, "ev_uncertain": 0, "win_normal": 4},
        ]
    )  # fmt: skip
    text = render_report(frame, command="cmd")
    assert "none for ['aggressive', 'distracted']" in text
    assert "`uah` split `test` has no `drowsy` window." in text
    assert "No events in any trip." in text
    with pytest.raises(ValueError, match="no trips"):
        render_report(frame.iloc[:0], command="cmd")


def test_script_writes_the_report(stub_dirs: list[Path], tmp_path: Path) -> None:
    script = _script()
    out = tmp_path / "report.md"
    assert script.main([*map(str, stub_dirs), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# Data report") and "manifest `split` column" in text
    assert "\r\n" not in text
    assert script.main([str(tmp_path), "--out", str(out)]) == 2
    assert script.main([str(stub_dirs[0]), "--splits", str(tmp_path / "no.json")]) == 2
