"""Evaluate B3 camera-only LSTM robustness to low-light and random occlusion on DMD.

Usage:
  python scripts/evaluate_b3_camera_robustness.py
  python scripts/evaluate_b3_camera_robustness.py --folds 0 1 --seeds 0 --epochs 2

Reuses `configs/baselines_dmd.yaml`, `L.fold_windows()`, and validation-only candidate
selection from `scripts/train_b3_dmd.py` without modifying `train_b3_dmd.py`. For each fold
and seed, the selected trained model is retained and evaluated across clean, low-light, and
random-occlusion test datasets (both original and training-mean confidence-adjusted).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from driverisk.data import schema as S
from driverisk.data.datasets import WindowDataset
from driverisk.training import lodo as L
from driverisk.utils.config import deep_merge, load_config
from driverisk.utils.experiment import file_sha256
from driverisk.utils.paths import data_dir, experiments_dir

CLEAN_CONDITION = "dmd"
DEGRADED_CONDITIONS: tuple[tuple[str, str], ...] = (
    ("dmd_lowlight_mild", "low-light mild"),
    ("dmd_lowlight_medium", "low-light medium"),
    ("dmd_lowlight_severe", "low-light severe"),
    ("dmd_occ_random10", "random occlusion 10%"),
    ("dmd_occ_random25", "random occlusion 25%"),
    ("dmd_occ_random50", "random occlusion 50%"),
)
B3_CLEAN_REFERENCE_F1 = 0.680


def _fmt(values: Sequence[float]) -> str:
    a = np.asarray(values, dtype=np.float64)
    return f"{a.mean():.3f} ± {a.std(ddof=1):.3f}" if len(a) > 1 else f"{a.mean():.3f}"


def verify_dataset_alignment(
    processed_root: Path,
    clean_name: str,
    condition_names: Sequence[str],
) -> dict[str, int]:
    """Verify all degraded datasets match clean `manifest.csv` in trip IDs and step counts."""
    import pandas as pd

    clean_manifest = processed_root / clean_name / "manifest.csv"
    if not clean_manifest.is_file():
        raise FileNotFoundError(f"Clean manifest not found: {clean_manifest}")
    base = pd.read_csv(clean_manifest, dtype={"trip_id": str, "driver_id": str})
    base = base.sort_values("trip_id").reset_index(drop=True)

    counts: dict[str, int] = {clean_name: len(base)}
    for name in condition_names:
        m_path = processed_root / name / "manifest.csv"
        if not m_path.is_file():
            raise FileNotFoundError(f"Degraded manifest not found: {m_path}")
        cur = pd.read_csv(m_path, dtype={"trip_id": str, "driver_id": str})
        cur = cur.sort_values("trip_id").reset_index(drop=True)
        if len(cur) != len(base):
            raise ValueError(
                f"Alignment error in {name}: {len(cur)} trips vs {len(base)} in {clean_name}"
            )
        if not (cur["trip_id"] == base["trip_id"]).all():
            raise ValueError(f"Alignment error in {name}: trip_id mismatch against {clean_name}")
        if not (cur["n_steps"] == base["n_steps"]).all():
            raise ValueError(f"Alignment error in {name}: n_steps mismatch against {clean_name}")
        counts[name] = len(cur)
    return counts


def compute_train_face_conf_mean(trips: Sequence[Any]) -> float:
    """Mean raw `face_conf` over unique clean training-trip steps where `face_conf > 0`."""
    conf_idx = S.VISION_NAMES.index("face_conf")
    pos_chunks: list[np.ndarray] = []
    for trip in trips:
        vals = np.asarray(trip.x_v[:, conf_idx], dtype=np.float64)
        valid = np.isfinite(vals) & (vals > 0.0)
        if valid.any():
            pos_chunks.append(vals[valid])
    if not pos_chunks:
        raise ValueError("No positive face_conf steps found in clean training trips")
    return float(np.mean(np.concatenate(pos_chunks)))


def adjust_face_conf(win: L.Windows, target_conf: float) -> L.Windows:
    """Return a copy of `win` with positive `face_conf` replaced by `target_conf`.

    Preserves zero values, NaNs, `mask_v`, labels, trip IDs, and window ordering.
    Does not mutate `win`.
    """
    if not np.isfinite(target_conf) or not 0.0 <= target_conf <= 1.0:
        raise ValueError(f"target_conf must be in [0, 1], got {target_conf}")
    conf_idx = S.VISION_NAMES.index("face_conf")
    x_adj = win.x.copy()
    conf_col = x_adj[:, :, conf_idx]
    pos = np.isfinite(conf_col) & (conf_col > 0.0)
    x_adj[:, :, conf_idx] = np.where(pos, np.float32(target_conf), conf_col)
    return L.Windows(
        x=x_adj,
        mask=win.mask.copy(),
        y=win.y.copy(),
        trip_id=win.trip_id.copy(),
        norm=win.norm,
        stream=win.stream,
    )


def checkpoint_fingerprint(
    candidates: dict[str, dict[str, Any]],
    epochs: int,
    seeds: Sequence[int],
    classes: Sequence[int],
    split_sha: str,
) -> str:
    """Deterministic SHA-256 prefix for checkpoint isolation across configs and splits."""
    payload = {
        "candidates": candidates,
        "epochs": int(epochs),
        "seeds": [int(s) for s in seeds],
        "classes": [int(c) for c in classes],
        "split_sha": str(split_sha),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def face_visible_stats(trips: Sequence[Any]) -> tuple[float, int]:
    """Mean of `v_face_visible` and step count across raw test-trip steps."""
    vis_idx = S.VISION_NAMES.index("face_visible")
    chunks = [
        np.asarray(trip.x_v[:, vis_idx], dtype=np.float64) for trip in trips if len(trip.x_v) > 0
    ]
    if not chunks:
        raise ValueError("No raw test-trip steps found to compute face_visible share")
    joined = np.concatenate(chunks)
    return float(np.mean(joined)), int(joined.size)


def face_visible_share(trips: Sequence[Any]) -> float:
    """Mean of `v_face_visible` across raw test-trip steps (not overlapping windows)."""
    mean_vis, _ = face_visible_stats(trips)
    return mean_vis


def load_test_condition(
    cond_dir: Path,
    fold: dict[str, Any],
    norm: Any,
    clean_test: L.Windows,
) -> tuple[L.Windows, list[Any]]:
    """Load test windows and raw trips for `fold`, verifying alignment with `clean_test`."""
    ds = WindowDataset([cond_dir], "test", norm_stats=norm, drivers=[fold["test"]])
    win = L.stack_windows(ds, "vision")
    if win.x.shape != clean_test.x.shape:
        raise ValueError(
            f"Test shape mismatch in {cond_dir.name} fold {fold['fold']}: "
            f"{win.x.shape} vs {clean_test.x.shape}"
        )
    if not np.array_equal(win.trip_id, clean_test.trip_id):
        raise ValueError(f"Test trip_id mismatch in {cond_dir.name} fold {fold['fold']}")
    if not np.array_equal(win.y, clean_test.y):
        raise ValueError(f"Test label mismatch in {cond_dir.name} fold {fold['fold']}")
    return win, list(ds.trips)


def select_and_train_fold(
    train: L.Windows,
    val: L.Windows,
    classes: Sequence[int],
    candidates: dict[str, dict[str, Any]],
    seeds: Sequence[int],
    checkpoint_dir: Path | None = None,
) -> tuple[str, dict[str, float], dict[int, tuple[Any, dict[str, Any]]]]:
    """Run validation-only candidate selection and return `(chosen, val_scores, models)`."""
    if not candidates:
        raise ValueError("no candidates to choose from")
    trained: dict[tuple[str, int], tuple[Any, dict[str, Any]]] = {}
    val_scores: dict[str, float] = {}
    for name, c_cfg in candidates.items():
        for s in seeds:
            ckpt = checkpoint_dir / f"{name}_s{s}.pt" if checkpoint_dir is not None else None
            trained[(name, s)] = L._train_or_resume(train, val, classes, c_cfg, s, ckpt)
        val_scores[name] = float(
            np.mean([trained[(name, s)][1]["best_val_macro_f1"] for s in seeds])
        )
    chosen = max(val_scores, key=lambda n: val_scores[n])
    models = {s: trained[(chosen, s)] for s in seeds}
    return chosen, val_scores, models


def evaluate_fold_conditions(
    processed_root: Path,
    fold: dict[str, Any],
    train: L.Windows,
    clean_test: L.Windows,
    clean_test_trips: Sequence[Any],
    models: dict[int, tuple[Any, dict[str, Any]]],
    classes: Sequence[int],
    seeds: Sequence[int],
    train_face_conf_mean: float,
) -> dict[str, dict[str, Any]]:
    """Evaluate retained fold models across clean and all degraded conditions."""
    cond_inputs: dict[str, tuple[L.Windows, L.Windows | None, Sequence[Any]]] = {
        CLEAN_CONDITION: (clean_test, None, clean_test_trips)
    }
    for cond_name, _ in DEGRADED_CONDITIONS:
        orig, trips = load_test_condition(processed_root / cond_name, fold, train.norm, clean_test)
        adj = adjust_face_conf(orig, train_face_conf_mean)
        cond_inputs[cond_name] = (orig, adj, trips)

    results: dict[str, dict[str, Any]] = {}
    for cond_name, (orig, adj, trips) in cond_inputs.items():
        vis, n_steps = face_visible_stats(trips)
        orig_seed: dict[int, dict[str, Any]] = {}
        adj_seed: dict[int, dict[str, Any]] = {}
        for s in seeds:
            model, hist = models[s]
            orig_seed[s] = L._test_result(model, hist, orig, classes)
            if adj is not None:
                adj_seed[s] = L._test_result(model, hist, adj, classes)
        results[cond_name] = {
            "face_visible": vis,
            "n_steps": n_steps,
            "n_windows": orig_seed[seeds[0]]["n_windows"],
            "orig": orig_seed,
            "adj": adj_seed if adj is not None else None,
        }
    return results


def build_report(
    cfg: dict[str, Any],
    folds: list[dict[str, Any]],
    fold_records: list[dict[str, Any]],
    seeds: list[int],
    split_name: str,
    split_sha: str,
    alignment_counts: dict[str, int],
) -> str:
    """Render detailed Markdown report for `experiments/baselines/b3_camera_robustness.md`."""
    lines = [
        "# B3 Camera-Only Robustness Evaluation on DMD",
        "",
        "Generated by `scripts/evaluate_b3_camera_robustness.py` using "
        "`configs/baselines_dmd.yaml` "
        f"and split record `{split_name}` (sha256 `{split_sha[:12]}`).",
        "",
        "## 1. Methodology",
        "",
        "- **Model & training:** Identical B3 LSTM architecture, candidate settings, seeds "
        f"(`{seeds}`), classes (`{cfg['classes']}`), and {len(folds)} DMD LODO folds as "
        "`scripts/train_b3_dmd.py`.",
        "- **Validation-only selection:** For each fold, all 4 candidates are trained on clean "
        "training windows and selected by mean validation macro-F1. The selected trained model "
        "(per fold and seed) is retained and evaluated across all test conditions without "
        "retraining.",
        "- **Confidence-mean adjustment:** For each fold, the mean of raw `face_conf > 0` values "
        "is computed over unique clean training-trip steps (`train_ds.trips`). On each degraded "
        "test `Windows` copy, positive `face_conf` values are replaced by that fold's training "
        "mean while preserving `0.0` values, NaNs, and `mask_v`.",
        "- **Face-visible share (`FaceVis`):** Computed as the mean of raw `v_face_visible` "
        "across un-windowed test-trip steps (`trip.x_v`, matching "
        "`scripts/evaluate_vision_degradation.py`), rather than over overlapping windows, for "
        "both clean and degraded conditions.",
        "- **Aggregation:** Fold metrics are averaged per seed, then reported as `mean ± std` "
        "across seeds (`ddof=1`).",
        "",
        "## 2. Dataset Alignment Checks",
        "",
        "Verified identical `trip_id` ordering and `n_steps` across all 7 processed DMD folders:",
        "",
        "| dataset | trips | alignment |",
        "|---|---:|---|",
    ]
    for name, n_trips in alignment_counts.items():
        lines.append(f"| `{name}` | {n_trips} | verified (`trip_id` and `n_steps` match) |")

    def _agg(cond: str, key: str, metric: str) -> list[float]:
        return [
            float(np.mean([fr["conditions"][cond][key][s][metric] for fr in fold_records]))
            for s in seeds
        ]

    def _agg_vis(cond: str) -> float:
        total_steps = sum(fr["conditions"][cond]["n_steps"] for fr in fold_records)
        return float(
            sum(
                fr["conditions"][cond]["face_visible"] * fr["conditions"][cond]["n_steps"]
                for fr in fold_records
            )
            / total_steps
        )

    clean_f1_seeds = _agg(CLEAN_CONDITION, "orig", "macro_f1")
    clean_ba_seeds = _agg(CLEAN_CONDITION, "orig", "balanced_accuracy")
    clean_vis = _agg_vis(CLEAN_CONDITION)
    clean_n = int(sum(fr["conditions"][CLEAN_CONDITION]["n_windows"] for fr in fold_records))

    lines += [
        "",
        "## 3. Clean Baseline",
        "",
        f"- **Evaluated windows:** {clean_n} across {len(folds)} folds",
        f"- **Face-visible share:** {clean_vis:.4f}",
        f"- **Clean macro-F1:** {_fmt(clean_f1_seeds)} "
        f"(guide reference: {B3_CLEAN_REFERENCE_F1:.3f}; "
        f"difference: {np.mean(clean_f1_seeds) - B3_CLEAN_REFERENCE_F1:+.3f})",
        f"- **Clean balanced accuracy:** {_fmt(clean_ba_seeds)}",
        "",
        "## 4. Overall Original vs. Confidence-Adjusted Results",
        "",
        "| condition | dataset | windows | face_visible | orig macro-F1 | orig bal acc | "
        "adj macro-F1 | adj bal acc | dF1 (adj - orig) |",
        "|---|---|---:|---:|---|---|---|---|---:|",
        f"| clean | `{CLEAN_CONDITION}` | {clean_n} | {clean_vis:.4f} | {_fmt(clean_f1_seeds)} | "
        f"{_fmt(clean_ba_seeds)} | -- | -- | -- |",
    ]

    for cond_name, label in DEGRADED_CONDITIONS:
        vis = _agg_vis(cond_name)
        n_win = int(sum(fr["conditions"][cond_name]["n_windows"] for fr in fold_records))
        orig_f1 = _agg(cond_name, "orig", "macro_f1")
        orig_ba = _agg(cond_name, "orig", "balanced_accuracy")
        adj_f1 = _agg(cond_name, "adj", "macro_f1")
        adj_ba = _agg(cond_name, "adj", "balanced_accuracy")
        df1 = float(np.mean(adj_f1) - np.mean(orig_f1))
        lines.append(
            f"| {label} | `{cond_name}` | {n_win} | {vis:.4f} | {_fmt(orig_f1)} | "
            f"{_fmt(orig_ba)} | {_fmt(adj_f1)} | {_fmt(adj_ba)} | {df1:+.3f} |"
        )

    lines += [
        "",
        "## 5. Fold-Level Results (Macro-F1, Mean ± Std Across Seeds)",
        "",
        "*(Individual driver scores are compared across conditions, not against the pooled 0.680 "
        "reference.)*",
        "",
    ]

    hdr_cols = ["fold", "test driver", "chosen", "train face_conf", "windows", "clean"]
    for _cond_name, label in DEGRADED_CONDITIONS:
        hdr_cols.append(f"{label} (orig)")
        hdr_cols.append(f"{label} (adj)")
    lines.append("| " + " | ".join(hdr_cols) + " |")
    lines.append("|" + "---|" * len(hdr_cols))

    for fr in fold_records:
        c_vals = [fr["conditions"][CLEAN_CONDITION]["orig"][s]["macro_f1"] for s in seeds]
        row = [
            str(fr["fold"]),
            fr["test"],
            f"`{fr['chosen']}`",
            f"{fr['train_face_conf_mean']:.4f}",
            str(fr["conditions"][CLEAN_CONDITION]["n_windows"]),
            _fmt(c_vals),
        ]
        for cond_name, _ in DEGRADED_CONDITIONS:
            o_vals = [fr["conditions"][cond_name]["orig"][s]["macro_f1"] for s in seeds]
            a_vals = [fr["conditions"][cond_name]["adj"][s]["macro_f1"] for s in seeds]
            row.append(_fmt(o_vals))
            row.append(_fmt(a_vals))
        lines.append("| " + " | ".join(row) + " |")

    lines += [
        "",
        "## 6. Limitations and Interpretation",
        "",
        "- **Low-light confidence scaling vs. `mask_v`:** Because `dmd_lowlight_*` scales "
        "`face_conf` and recomputes `mask_v` (`face_conf >= 0.5`), `dmd_lowlight_severe` marks "
        "all steps masked (`mask_v = False`), which zeros normalized inputs in `window_tensors()` "
        "regardless of `face_conf` adjustment.",
        "- **Confidence-mean adjustment scope:** Replacing positive `face_conf` values with the "
        "clean training mean isolates the effect of `face_conf` distribution shift from `mask_v` "
        "loss and missing-face occlusion (`face_conf == 0.0` remains zero).",
        "- **Single-modality baseline:** B3 is a camera-only LSTM trained on 12 drivers per fold; "
        "cross-attention fusion with motion (P3) is required for graceful modality fallback.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="baselines_dmd")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--processed-root", type=Path, default=data_dir() / "processed")
    ap.add_argument("--splits", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override epochs (smoke runs)")
    ap.add_argument("--experiments-root", type=Path, default=None)
    ap.add_argument("--checkpoint-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["b3"]["epochs"] = args.epochs
    candidates = {n: deep_merge(cfg["b3"], o or {}) for n, o in cfg["candidates"].items()}
    split_path = args.splits or args.processed_root / cfg["data"]["splits"]
    if not split_path.is_file():
        print(f"refused: split record {split_path} not found")
        return 2

    lodo = json.loads(split_path.read_text(encoding="utf-8")).get("lodo", {})
    lodo_key = cfg["data"]["lodo_dataset"]
    if lodo_key not in lodo:
        print(f"refused: no lodo folds for {lodo_key!r} in {split_path.name}")
        return 2

    folds = [f for f in lodo[lodo_key]["folds"] if args.folds is None or f["fold"] in args.folds]
    if not folds:
        print("refused: no folds selected")
        return 2

    seeds = list(args.seeds if args.seeds is not None else cfg["seed_list"])
    if not seeds:
        print("refused: no seeds selected")
        return 2
    classes = [S.CLASS_TO_ID[c] for c in cfg["classes"]]
    split_sha = file_sha256(split_path)
    fp = checkpoint_fingerprint(candidates, int(cfg["b3"]["epochs"]), seeds, classes, split_sha)
    exp_root = args.experiments_root or experiments_dir()
    base_ckpt_root = args.checkpoint_dir or (exp_root / "runs" / "b3_camera_robustness_ckpts")
    ckpt_root = base_ckpt_root / fp

    alignment = verify_dataset_alignment(
        args.processed_root, CLEAN_CONDITION, [c[0] for c in DEGRADED_CONDITIONS]
    )

    fold_records: list[dict[str, Any]] = []
    clean_dir = args.processed_root / CLEAN_CONDITION
    for fold in folds:
        train_ds = WindowDataset([clean_dir], "train", drivers=fold["train"])
        train_conf_mean = compute_train_face_conf_mean(train_ds.trips)
        clean_test_ds = WindowDataset([clean_dir], "test", drivers=[fold["test"]])
        train, val, clean_test = L.fold_windows([clean_dir], fold, "vision")

        fold_ckpt = ckpt_root / f"fold_{fold['fold']}"
        chosen, val_scores, models = select_and_train_fold(
            train, val, classes, candidates, seeds, fold_ckpt
        )
        cond_res = evaluate_fold_conditions(
            args.processed_root,
            fold,
            train,
            clean_test,
            clean_test_ds.trips,
            models,
            classes,
            seeds,
            train_conf_mean,
        )
        fold_records.append(
            {
                "fold": fold["fold"],
                "test": fold["test"],
                "chosen": chosen,
                "val_scores": val_scores,
                "train_face_conf_mean": train_conf_mean,
                "conditions": cond_res,
            }
        )
        c_f1 = [cond_res[CLEAN_CONDITION]["orig"][s]["macro_f1"] for s in seeds]
        print(
            f"fold {fold['fold']:>2} ({fold['test']}): chose {chosen:<5} | "
            f"train_conf={train_conf_mean:.4f} | clean F1={_fmt(c_f1)}",
            flush=True,
        )

    out_path = exp_root / "baselines" / "b3_camera_robustness.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = build_report(cfg, folds, fold_records, seeds, split_path.name, split_sha, alignment)
    out_path.write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
