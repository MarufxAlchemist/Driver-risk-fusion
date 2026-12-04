"""Data report: counts per class per driver (P1 gate, `07` P1 "Phase gate").

Counts come from the processed contract files only (manifest, parquet, events JSON), with the
same window rule the models see (`WindowDataset`: `WINDOW_STEPS` steps, stride `STRIDE_STEPS`,
label by `datasets.window_label`), so the numbers in the report are the numbers in training.

`collect_trip_counts` gives one row per trip; `render_report` turns the rows into Markdown.
The output has no timestamps or absolute paths, so the same data gives the same bytes.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from driverisk.data import schema as S
from driverisk.data.datasets import load_manifests, window_label

UNLABELLED = "unlabelled"
WINDOW_COLS: tuple[str, ...] = tuple(f"win_{c}" for c in (*S.CLASSES, UNLABELLED))
STEP_COLS: tuple[str, ...] = tuple(f"steps_{c}" for c in (*S.CLASSES, UNLABELLED))
EVENT_COLS: tuple[str, ...] = tuple(f"ev_{e}" for e in S.EVENT_TYPES)


def _window_labels(y: np.ndarray, window: int, stride: int) -> np.ndarray:
    starts = range(0, len(y) - window + 1, stride)
    return np.array([window_label(y[s : s + window]) for s in starts], dtype=np.int64)


def _class_counts(labels: np.ndarray, prefix: str) -> dict[str, int]:
    out = {f"{prefix}_{c}": int((labels == i).sum()) for i, c in enumerate(S.CLASSES)}
    out[f"{prefix}_{UNLABELLED}"] = int((labels == S.UNLABELED).sum())
    return out


def _split_of(key: str, manifest_split: str, record: Mapping[str, Any] | None) -> str:
    if record is not None:
        entry = record["drivers"].get(key)
        if entry is None:
            raise KeyError(f"driver {key} is not in the split record")
        return str(entry["split"])
    return manifest_split


def collect_trip_counts(
    dataset_dirs: Sequence[str | Path],
    split_record: Mapping[str, Any] | None = None,
    window_steps: int = S.WINDOW_STEPS,
    stride_steps: int = S.STRIDE_STEPS,
) -> pd.DataFrame:
    """One row per trip: identity, split, availability, step / window / event counts.

    The split comes from `split_record` when given, else from the manifest's `split` column
    (empty if the manifest has none).
    """
    manifest = load_manifests(dataset_dirs)
    rows = []
    for _, m in manifest.iterrows():
        root, tid = Path(m["_dir"]), str(m["trip_id"])
        files = S.trip_files(tid)
        df = pd.read_parquet(
            root / files["parquet"], columns=[S.COL_Y_CLS, S.COL_MASK_V, S.COL_MASK_M]
        )
        events = json.loads((root / files["events"]).read_text(encoding="utf-8"))
        y = df[S.COL_Y_CLS].to_numpy(np.int64)
        key = S.driver_key(str(m["dataset"]), str(m["driver_id"]))
        split = m.get("split", "")
        row: dict[str, Any] = {
            "dataset": str(m["dataset"]),
            "driver": key,
            "trip_id": tid,
            "split": _split_of(key, "" if pd.isna(split) else str(split), split_record),
            "pairing": str(m["pairing"]),
            "behavior_tag": str(m["behavior_tag"]),
            "hours": len(y) * S.STEP_S / 3600.0,
            "mask_v_frac": float(df[S.COL_MASK_V].mean()) if len(df) else 0.0,
            "mask_m_frac": float(df[S.COL_MASK_M].mean()) if len(df) else 0.0,
        }
        row.update(_class_counts(y, "steps"))
        row.update(_class_counts(_window_labels(y, window_steps, stride_steps), "win"))
        certain = [e for e in events if not e.get("uncertain", False)]
        for etype in S.EVENT_TYPES:
            row[f"ev_{etype}"] = sum(1 for e in certain if e["type"] == etype)
        row["ev_uncertain"] = len(events) - len(certain)
        rows.append(row)
    return pd.DataFrame(rows)


# --- Markdown ---------------------------------------------------------------------------------


def _md_table(frame: pd.DataFrame) -> list[str]:
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in frame.iterrows():
        cells = [f"{v:.2f}" if isinstance(v, float) else str(v) for v in r.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _short(col: str) -> str:
    return col.split("_", 1)[1]


def _window_table(trips: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    agg = trips.groupby(by, sort=True).agg(
        trips=("trip_id", "count"), hours=("hours", "sum"), **{c: (c, "sum") for c in WINDOW_COLS}
    )
    agg["windows"] = agg[list(WINDOW_COLS)].sum(axis=1)
    agg = agg.rename(columns={c: _short(c) for c in WINDOW_COLS}).reset_index()
    return agg


def _missing_classes(trips: pd.DataFrame) -> list[str]:
    """Plain statements about classes a dataset or split cannot teach or test."""
    notes = []
    for dataset, rows in trips.groupby("dataset", sort=True):
        present = [c for c in S.CLASSES if rows[f"win_{c}"].sum() > 0]
        absent = [c for c in S.CLASSES if c not in present]
        notes.append(
            f"`{dataset}`: labelled windows for {present or 'no class'}; "
            f"none for {absent or 'no class missing'}."
        )
        for split, srows in rows.groupby("split", sort=True):
            missing = [c for c in present if srows[f"win_{c}"].sum() == 0]
            if missing and split:
                notes.append(f"`{dataset}` split `{split}` has no `{', '.join(missing)}` window.")
    return notes


def render_report(
    trips: pd.DataFrame,
    *,
    command: str,
    split_name: str = "",
    split_sha256: str = "",
    window_steps: int = S.WINDOW_STEPS,
    stride_steps: int = S.STRIDE_STEPS,
) -> str:
    """The Markdown report. `command` is how to regenerate it (shown at the top)."""
    if trips.empty:
        raise ValueError("no trips to report")
    out: list[str] = [
        "# Data report",
        "",
        f"Generated by `{command}`. Do not edit by hand; regenerate after any data change.",
        "",
        f"- Contract version {S.CONTRACT_VERSION}; {S.STEP_HZ} Hz steps; windows of "
        f"{window_steps} steps ({window_steps * S.STEP_S:g} s), stride {stride_steps} steps, "
        "labelled by majority over labelled steps when at least half the window is labelled "
        "(`datasets.window_label`, assumption A5).",
        f"- Split: {f'`{split_name}` (sha256 `{split_sha256[:12]}`)' if split_name else 'manifest `split` column'}.",  # noqa: E501
        "- Classes: " + ", ".join(f"{i} `{c}`" for i, c in enumerate(S.CLASSES)) + ".",
        "",
        "## 1. Datasets",
        "",
    ]
    overview = trips.groupby("dataset", sort=True).agg(
        drivers=("driver", "nunique"),
        trips=("trip_id", "count"),
        hours=("hours", "sum"),
        pairing=("pairing", lambda s: ", ".join(sorted(set(s)))),
    )
    weights = trips["hours"]
    for name, col in (("motion_available", "mask_m_frac"), ("vision_available", "mask_v_frac")):
        overview[name] = (trips[col] * weights).groupby(trips["dataset"]).sum() / overview["hours"]
    out += _md_table(overview.reset_index())
    out += ["", "`*_available`: share of steps with the stream's mask true, weighted by time.", ""]

    out += ["## 2. Windows per class, per dataset and split", ""]
    out += _md_table(_window_table(trips, ["dataset", "split"]))
    out += ["", "## 3. Windows per class, per driver", ""]
    out += _md_table(_window_table(trips, ["dataset", "driver", "split"]))

    out += ["", "## 4. Hours per class (steps), per dataset", ""]
    hours = trips.groupby("dataset", sort=True)[list(STEP_COLS)].sum() * S.STEP_S / 3600.0
    out += _md_table(hours.rename(columns={c: _short(c) for c in STEP_COLS}).reset_index())

    out += ["", "## 5. Events (certain), per dataset and split", ""]
    ev = trips.groupby(["dataset", "split"], sort=True)[[*EVENT_COLS, "ev_uncertain"]].sum()
    ev = ev.loc[:, (ev != 0).any(axis=0)]
    if ev.shape[1]:
        out += _md_table(ev.rename(columns=lambda c: _short(c)).reset_index())
    else:
        out.append("No events in any trip.")

    out += ["", "## 6. Gaps", ""]
    out += [f"- {note}" for note in _missing_classes(trips)]
    out.append("")
    return "\n".join(out)
