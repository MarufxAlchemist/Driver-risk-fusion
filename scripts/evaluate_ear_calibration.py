"""Evaluate per-driver EAR calibration on cached DMD drowsiness sessions.

    uv run python scripts/evaluate_ear_calibration.py

Compares the global default EAR threshold (0.15) against unsupervised per-driver
calibration (`calibrate_driver_ear`) on strictly disjoint chronological splits
(20%, 30%, 50% enrollment) and a separate cross-session split for two-session drivers.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from driverisk.data import dmd as D
from driverisk.data import dmd_trips as T
from driverisk.features import vision as V
from driverisk.utils.paths import data_dir

_TS_RE = re.compile(r"_s\d+_(\d{4}-\d{2}-\d{2}T\d{2});(\d{2});(\d{2})([+-]\d{2});(\d{2})$")


@dataclass
class CachedSession:
    driver: str
    stem: str
    timestamp: datetime
    landmarks: np.ndarray  # [F, 478, 3]
    matrices: np.ndarray  # [F, 4, 4]
    size: tuple[int, int]
    ear: np.ndarray  # [F] float64, NaN where unreadable
    label: np.ndarray  # [F] int8: 1=closed, 0=open, -1=unlabelled/ambiguous
    overlap_frames: int


def parse_session_timestamp(stem: str) -> datetime:
    """Parse chronological recording timestamp from a DMD session stem."""
    m = _TS_RE.search(stem)
    if m is None:
        raise ValueError(f"Cannot parse recording timestamp from DMD stem: {stem!r}")
    date_hour, minute, second, tz_h, tz_m = m.groups()
    return datetime.fromisoformat(f"{date_hour}:{minute}:{second}{tz_h}:{tz_m}")


def load_cached_sessions(
    dmd_root: Path,
    dmd_cache: Path,
    cfg: dict[str, Any],
) -> list[CachedSession]:
    """Load all cached DMD sessions with per-frame EAR and ground-truth eye state."""
    sessions: list[CachedSession] = []
    for s in T.find_sessions(dmd_root):
        path = T.cache_path(dmd_cache, s.stem)
        if not path.is_file():
            continue
        c = T.load_landmark_cache(path)
        n = len(c.t)
        closed = np.zeros(n, dtype=bool)
        open_ = np.zeros(n, dtype=bool)
        for iv in D.parse_openlabel(D.load_openlabel(s.annotation)).intervals:
            span = slice(iv.frame_start, min(iv.frame_end + 1, n))
            if iv.label == "eyes_state/close":
                closed[span] = True
            elif iv.label == "eyes_state/open":
                open_[span] = True

        # Explicitly exclude frames annotated as both open and closed rather than guessing.
        both = open_ & closed
        overlap_frames = int(both.sum())
        if overlap_frames:
            print(
                f"WARNING: {s.stem} has {overlap_frames} frames with overlapping "
                "eyes_state/open and eyes_state/close annotations; excluding them."
            )

        ear = np.full(n, np.nan, dtype=np.float64)
        aspect = c.size[1] / c.size[0]
        for i in range(n):
            if np.isnan(c.landmarks[i, 0, 0]):
                continue
            mat = None if np.isnan(c.matrices[i]).any() else c.matrices[i]
            val = V.frame_features(c.landmarks[i], mat, cfg, None, aspect)["ear_mean"]
            if np.isfinite(val):
                ear[i] = val

        label = np.full(n, -1, dtype=np.int8)
        label[open_ & ~both] = 0
        label[closed & ~both] = 1

        sessions.append(
            CachedSession(
                driver=f"{s.group}/{s.subject}",
                stem=s.stem,
                timestamp=parse_session_timestamp(s.stem),
                landmarks=c.landmarks,
                matrices=c.matrices,
                size=c.size,
                ear=ear,
                label=label,
                overlap_frames=overlap_frames,
            )
        )
    return sessions


def compute_metrics(truth: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Binary classification metrics for eye-closed detection."""
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    return {
        "n": int(len(truth)),
        "closed": int(truth.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "prec": prec,
        "rec": rec,
        "f1": f1,
    }


def calibrate_from_sessions(
    enr_slices: list[tuple[CachedSession, np.ndarray]],
    cfg: dict[str, Any],
) -> V.EarCalibration:
    """Calibrate per-driver EAR threshold across one or more session enrollment slices.

    Uses `calibrate_driver_ear` directly when all slices share the same image size, and
    aggregates per-session `enrollment_ear_values` with each session's own `image_size`
    otherwise.
    """
    non_empty = [(s, idx) for s, idx in enr_slices if idx.size > 0]
    if not non_empty:
        return V.calibrate_ear_threshold(np.empty(0, dtype=np.float64), config=cfg)

    sizes = {s.size for s, _ in non_empty}
    if len(sizes) == 1:
        size = next(iter(sizes))
        lm = np.concatenate([s.landmarks[idx] for s, idx in non_empty], axis=0)
        mats = np.concatenate([s.matrices[idx] for s, idx in non_empty], axis=0)
        return V.calibrate_driver_ear(lm, mats, config=cfg, image_size=size)

    ears = np.concatenate(
        [
            V.enrollment_ear_values(
                s.landmarks[idx], s.matrices[idx], config=cfg, image_size=s.size
            )
            for s, idx in non_empty
        ]
    )
    return V.calibrate_ear_threshold(ears, config=cfg)


def evaluate_baseline(sessions: list[CachedSession], global_thr: float) -> dict[str, float]:
    """Reproduce the full-dataset global-threshold baseline across all labelled frames."""
    truths, preds = [], []
    for s in sessions:
        mask = (s.label >= 0) & np.isfinite(s.ear)
        if mask.any():
            truths.append(s.label[mask] == 1)
            preds.append(s.ear[mask] < global_thr)
    if not truths:
        return compute_metrics(np.empty(0, dtype=bool), np.empty(0, dtype=bool))
    return compute_metrics(np.concatenate(truths), np.concatenate(preds))


def evaluate_chronological_split(
    by_driver: dict[str, list[CachedSession]],
    cfg: dict[str, Any],
    enroll_frac: float,
) -> None:
    """Enroll on first `enroll_frac` of each driver's chronological timeline, eval on the rest."""
    global_thr = float(cfg["ear_threshold"])
    pct_enr = int(round(enroll_frac * 100))
    pct_ev = 100 - pct_enr
    print(f"\n=== Driver-Timeline Chronological Split: {pct_enr}% Enrollment / {pct_ev}% Eval ===")
    header = (
        f"{'Driver':<7} {'EnrF':>5} {'Valid':>5} {'EvF':>5} {'Clos':>5} "
        f"{'Thr':>6} {'Method':<16} {'Reason':<20} | "
        f"{'P_glb':>5} {'R_glb':>5} {'F1_glb':>6} | "
        f"{'P_cal':>5} {'R_cal':>5} {'F1_cal':>6} {'dF1':>7}"
    )
    print(header)
    print("-" * len(header))

    t_all, pg_all, pc_all = [], [], []
    f1_g_drivers: list[float] = []
    f1_c_drivers: list[float] = []
    n_calibrated = 0
    n_fallback = 0
    total_overlap = 0
    highlight: dict[str, tuple[V.EarCalibration, dict[str, float], dict[str, float]]] = {}

    for drv in sorted(by_driver):
        ds = sorted(by_driver[drv], key=lambda s: (s.timestamp, s.stem))
        assert all(ds[i].timestamp <= ds[i + 1].timestamp for i in range(len(ds) - 1)), (
            f"{drv}: sessions are not in chronological order"
        )

        n_total = sum(len(s.ear) for s in ds)
        cut = int(np.floor(n_total * enroll_frac))

        enr_slices: list[tuple[CachedSession, np.ndarray]] = []
        ev_ears, ev_truth = [], []
        enr_global: list[int] = []
        ev_global: list[int] = []
        offset = 0

        for s in ds:
            n_frames = len(s.ear)
            enr_end = max(0, min(n_frames, cut - offset))
            enr_idx = np.arange(0, enr_end, dtype=np.int64)
            ev_idx = np.arange(enr_end, n_frames, dtype=np.int64)

            assert enr_idx.size + ev_idx.size == n_frames
            enr_global.extend(range(offset, offset + enr_end))
            ev_global.extend(range(offset + enr_end, offset + n_frames))
            offset += n_frames

            enr_slices.append((s, enr_idx))
            ev_mask = (s.label[ev_idx] >= 0) & np.isfinite(s.ear[ev_idx])
            if ev_mask.any():
                ev_ears.append(s.ear[ev_idx][ev_mask])
                ev_truth.append(s.label[ev_idx][ev_mask] == 1)

        overlap = len(set(enr_global) & set(ev_global))
        total_overlap += overlap
        assert overlap == 0, f"Timeline overlap detected for {drv}"
        assert len(enr_global) + len(ev_global) == n_total
        if enr_global and ev_global:
            assert enr_global[-1] < ev_global[0], (
                f"{drv}: enrollment frames do not strictly precede evaluation frames"
            )

        n_enr_frames = len(enr_global)
        if n_enr_frames == 0:
            print(f"WARNING: {drv} has 0 enrollment frames; falling back to global default.")

        cal = calibrate_from_sessions(enr_slices, cfg)
        if cal.is_calibrated:
            n_calibrated += 1
        else:
            n_fallback += 1

        if not ev_ears:
            print(
                f"{drv:<7} {n_enr_frames:>5} {cal.n_valid:>5} {0:>5} {0:>5} "
                f"{cal.threshold:>6.3f} {cal.method:<16} {cal.reason:<20} | "
                f"(no labelled evaluation frames)"
            )
            continue

        ears_ev = np.concatenate(ev_ears)
        truth_ev = np.concatenate(ev_truth)
        pred_g = ears_ev < global_thr
        pred_c = ears_ev < cal.threshold
        assert pred_g.shape == pred_c.shape == truth_ev.shape

        mg = compute_metrics(truth_ev, pred_g)
        mc = compute_metrics(truth_ev, pred_c)
        t_all.append(truth_ev)
        pg_all.append(pred_g)
        pc_all.append(pred_c)
        if np.isfinite(mg["f1"]) and np.isfinite(mc["f1"]):
            f1_g_drivers.append(mg["f1"])
            f1_c_drivers.append(mc["f1"])

        if drv in ("gB/7", "gE/29"):
            highlight[drv] = (cal, mg, mc)

        df1 = mc["f1"] - mg["f1"]
        print(
            f"{drv:<7} {n_enr_frames:>5} {cal.n_valid:>5} {mc['n']:>5} {mc['closed']:>5} "
            f"{cal.threshold:>6.3f} {cal.method:<16} {cal.reason:<20} | "
            f"{mg['prec']:>5.3f} {mg['rec']:>5.3f} {mg['f1']:>6.3f} | "
            f"{mc['prec']:>5.3f} {mc['rec']:>5.3f} {mc['f1']:>6.3f} {df1:>+7.3f}"
        )

    if not t_all:
        print("WARNING: No labelled evaluation frames available for this split.")
        return

    mg_pool = compute_metrics(np.concatenate(t_all), np.concatenate(pg_all))
    mc_pool = compute_metrics(np.concatenate(t_all), np.concatenate(pc_all))
    assert mg_pool["n"] == mc_pool["n"] and mg_pool["closed"] == mc_pool["closed"]
    macro_g = float(np.mean(f1_g_drivers)) if f1_g_drivers else float("nan")
    macro_c = float(np.mean(f1_c_drivers)) if f1_c_drivers else float("nan")
    print("-" * len(header))
    print(
        f"{'POOLED':<7} {'':>5} {'':>5} {mc_pool['n']:>5} {mc_pool['closed']:>5} "
        f"{'':>6} {'':<16} {'':<20} | "
        f"{mg_pool['prec']:>5.3f} {mg_pool['rec']:>5.3f} {mg_pool['f1']:>6.4f} | "
        f"{mc_pool['prec']:>5.3f} {mc_pool['rec']:>5.3f} {mc_pool['f1']:>6.4f} "
        f"{mc_pool['f1'] - mg_pool['f1']:>+7.4f}"
    )
    print(
        f"{'MACRO':<7} {'':>5} {'':>5} {len(f1_c_drivers):>3}dr {'':>5} "
        f"{'':>6} {'':<16} {'':<20} | "
        f"{'':>5} {'':>5} {macro_g:>6.4f} | "
        f"{'':>5} {'':>5} {macro_c:>6.4f} {macro_c - macro_g:>+7.4f}"
    )
    print(
        f"Threshold sources: {n_calibrated} driver_calibrated, "
        f"{n_fallback} global_default fallback | "
        f"Frame overlap: {total_overlap} | Identical eval frames compared: N={mc_pool['n']}"
    )
    print("Focus drivers:")
    for drv in ("gB/7", "gE/29"):
        if drv in highlight:
            cal, mg, mc = highlight[drv]
            print(
                f"  {drv}: thr={cal.threshold:.3f} ({cal.method}, {cal.reason}), "
                f"global F1={mg['f1']:.4f} (P={mg['prec']:.3f}, R={mg['rec']:.3f}) -> "
                f"calibrated F1={mc['f1']:.4f} (P={mc['prec']:.3f}, R={mc['rec']:.3f}) "
                f"[{mc['f1'] - mg['f1']:+.4f}]"
            )


def evaluate_cross_session(
    by_driver: dict[str, list[CachedSession]],
    cfg: dict[str, Any],
) -> None:
    """For two-session drivers, calibrate on session 1 and evaluate on session 2."""
    global_thr = float(cfg["ear_threshold"])
    print("\n=== Cross-Session Split (2-Session Drivers: Enroll Session 1 -> Eval Session 2) ===")
    header = (
        f"{'Driver':<7} {'EnrF':>5} {'Valid':>5} {'EvF':>5} {'Clos':>5} "
        f"{'Thr':>6} {'Method':<16} {'Reason':<20} | "
        f"{'P_glb':>5} {'R_glb':>5} {'F1_glb':>6} | "
        f"{'P_cal':>5} {'R_cal':>5} {'F1_cal':>6} {'dF1':>7}"
    )
    print(header)
    print("-" * len(header))

    t_all, pg_all, pc_all = [], [], []
    n_calibrated = 0
    n_fallback = 0
    for drv in sorted(by_driver):
        ds = sorted(by_driver[drv], key=lambda s: (s.timestamp, s.stem))
        if len(ds) < 2:
            continue
        s_enr, s_ev = ds[0], ds[1]
        assert s_enr.stem != s_ev.stem, f"{drv}: enrollment and evaluation session are identical"
        assert s_enr.timestamp <= s_ev.timestamp, (
            f"{drv}: enrollment session is later than evaluation session"
        )

        if len(s_enr.ear) == 0:
            print(f"WARNING: {drv} enrollment session {s_enr.stem} is empty.")
        cal = V.calibrate_driver_ear(
            s_enr.landmarks,
            s_enr.matrices,
            config=cfg,
            image_size=s_enr.size,
        )
        if cal.is_calibrated:
            n_calibrated += 1
        else:
            n_fallback += 1

        ev_mask = (s_ev.label >= 0) & np.isfinite(s_ev.ear)
        if not ev_mask.any():
            print(
                f"{drv:<7} {len(s_enr.ear):>5} {cal.n_valid:>5} {0:>5} {0:>5} "
                f"{cal.threshold:>6.3f} {cal.method:<16} {cal.reason:<20} | "
                f"(no labelled evaluation frames)"
            )
            continue

        ears_ev = s_ev.ear[ev_mask]
        truth_ev = s_ev.label[ev_mask] == 1
        pred_g = ears_ev < global_thr
        pred_c = ears_ev < cal.threshold
        assert pred_g.shape == pred_c.shape == truth_ev.shape

        mg = compute_metrics(truth_ev, pred_g)
        mc = compute_metrics(truth_ev, pred_c)
        t_all.append(truth_ev)
        pg_all.append(pred_g)
        pc_all.append(pred_c)

        df1 = mc["f1"] - mg["f1"]
        print(
            f"{drv:<7} {len(s_enr.ear):>5} {cal.n_valid:>5} {mc['n']:>5} {mc['closed']:>5} "
            f"{cal.threshold:>6.3f} {cal.method:<16} {cal.reason:<20} | "
            f"{mg['prec']:>5.3f} {mg['rec']:>5.3f} {mg['f1']:>6.3f} | "
            f"{mc['prec']:>5.3f} {mc['rec']:>5.3f} {mc['f1']:>6.3f} {df1:>+7.3f}"
        )

    if not t_all:
        print("WARNING: No two-session drivers with labelled evaluation frames.")
        return

    mg_pool = compute_metrics(np.concatenate(t_all), np.concatenate(pg_all))
    mc_pool = compute_metrics(np.concatenate(t_all), np.concatenate(pc_all))
    assert mg_pool["n"] == mc_pool["n"] and mg_pool["closed"] == mc_pool["closed"]
    print("-" * len(header))
    print(
        f"{'POOLED':<7} {'':>5} {'':>5} {mc_pool['n']:>5} {mc_pool['closed']:>5} "
        f"{'':>6} {'':<16} {'':<20} | "
        f"{mg_pool['prec']:>5.3f} {mg_pool['rec']:>5.3f} {mg_pool['f1']:>6.4f} | "
        f"{mc_pool['prec']:>5.3f} {mc_pool['rec']:>5.3f} {mc_pool['f1']:>6.4f} "
        f"{mc_pool['f1'] - mg_pool['f1']:>+7.4f}"
    )
    print(
        f"Threshold sources: {n_calibrated} driver_calibrated, "
        f"{n_fallback} global_default fallback | "
        f"Identical eval frames compared: N={mc_pool['n']}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dmd-root", type=Path, default=data_dir() / "raw" / "dmd")
    ap.add_argument("--dmd-cache", type=Path, default=data_dir() / "interim" / "dmd")
    args = ap.parse_args(argv)

    if not args.dmd_root.is_dir() or not args.dmd_cache.is_dir():
        print(f"DMD data not found under {args.dmd_root} / {args.dmd_cache}")
        return 1

    cfg = V.load_vision_config()
    sessions = load_cached_sessions(args.dmd_root, args.dmd_cache, cfg)
    if not sessions:
        print(f"No cached DMD sessions found in {args.dmd_cache}")
        return 1

    by_driver: dict[str, list[CachedSession]] = defaultdict(list)
    for s in sessions:
        by_driver[s.driver].append(s)

    total_overlap_ann = sum(s.overlap_frames for s in sessions)
    print(
        f"Loaded {len(sessions)} cached DMD sessions across {len(by_driver)} drivers "
        f"(overlapping open/close annotations excluded: {total_overlap_ann} frames)"
    )
    base = evaluate_baseline(sessions, float(cfg["ear_threshold"]))
    print(
        f"Full-dataset baseline (thr={cfg['ear_threshold']}): "
        f"N={base['n']}, closed={base['closed']}, "
        f"P={base['prec']:.3f}, R={base['rec']:.3f}, F1={base['f1']:.4f}"
    )

    for frac in (0.20, 0.30, 0.50):
        evaluate_chronological_split(by_driver, cfg, frac)

    evaluate_cross_session(by_driver, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
