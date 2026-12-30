"""Evaluate global and personalized driver baselines on UAH."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from driverisk.data import schema as S
from driverisk.data.datasets import WindowDataset
from driverisk.evaluation.metrics import alerts_from_scores
from driverisk.personalization.baseline import PersonalBaseline
from driverisk.training import autoencoder as AE
from driverisk.training import lodo as L
from driverisk.utils.seed import set_seed


def load_splits(path: Path) -> dict[str, Any]:
    """Load LODO and personalization split definitions."""
    return json.loads(path.read_text(encoding="utf-8"))


def timestamps_for(ds: WindowDataset) -> np.ndarray:
    """Return the starting timestamp for every window in dataset order."""
    return np.asarray(
        [ds.trips[k].t[s] for k, s in ds.index],
        dtype=np.float64,
    )


def fit_global(values: np.ndarray) -> tuple[float, float]:
    """Calculate global normal-score statistics."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if not len(values):
        raise ValueError("No finite normal training scores available")

    return float(values.mean()), max(float(values.std()), 1e-6)


def make_personal_baseline(
    global_mean: float,
    global_std: float,
    calibration_scores: np.ndarray,
    driver_id: str,
    cfg: dict[str, Any],
) -> PersonalBaseline:
    """Fit one driver's calibration baseline with global shrinkage."""
    baseline = PersonalBaseline(
        global_mean=global_mean,
        global_std=global_std,
        n0=float(cfg["baseline"]["n0"]),
        update_rate=float(cfg["baseline"]["update_rate"]),
        min_std=float(cfg["baseline"]["min_std"]),
    )
    baseline.calibrate(driver_id, calibration_scores)
    return baseline


def target_threshold(
    scores: np.ndarray,
    target: float = 0.70,
) -> float:
    """Choose a threshold giving approximately the requested detection rate."""
    values = np.asarray(scores, dtype=float)
    values = values[np.isfinite(values)]

    if not len(values):
        return float("nan")

    if not 0 < target <= 1:
        raise ValueError("target must be in (0, 1]")

    return float(np.quantile(values, 1.0 - target, method="lower"))


def detection_rate(scores: np.ndarray, threshold: float) -> float:
    """Share of finite scores at or above threshold."""
    values = np.asarray(scores, dtype=float)
    values = values[np.isfinite(values)]

    if not len(values) or not np.isfinite(threshold):
        return float("nan")

    return float(np.mean(values >= threshold))


def score_windows(
    model: Any,
    windows: L.Windows,
    score_name: str,
) -> np.ndarray:
    """Calculate autoencoder or reference scores for selected windows."""
    if score_name == "autoencoder":
        return AE.score_windows(model, windows)

    if score_name == "max_abs_acc":
        return AE.reference_scores(windows)["max_abs_acc"]

    raise ValueError(f"Unknown score type: {score_name}")


def prepare_fold(
    data_dirs: list[str],
    fold: dict[str, Any],
) -> tuple[L.Windows, L.Windows, L.Windows, WindowDataset, WindowDataset]:
    """Load train, validation and test windows with training-only normalization."""
    train_ds = WindowDataset(data_dirs, "train", drivers=fold["train"])
    norm = train_ds.fit_norm_stats()
    train = L.stack_windows(train_ds)

    val_ds = WindowDataset(
        data_dirs,
        "val",
        norm_stats=norm,
        drivers=[fold["val"]],
    )
    test_ds = WindowDataset(
        data_dirs,
        "test",
        norm_stats=norm,
        drivers=[fold["test"]],
    )

    val = L.stack_windows(val_ds)
    test = L.stack_windows(test_ds)

    return train, val, test, val_ds, test_ds


def score_fold(
    train: L.Windows,
    val: L.Windows,
    test: L.Windows,
    ae_cfg: dict[str, Any],
    seed: int,
) -> dict[str, dict[str, np.ndarray]]:
    """Train the autoencoder and calculate both score types."""
    model, _ = AE.train_autoencoder(train, val, ae_cfg, seed)

    return {
        "train": {
            "autoencoder": score_windows(model, train, "autoencoder"),
            "max_abs_acc": score_windows(model, train, "max_abs_acc"),
        },
        "val": {
            "autoencoder": score_windows(model, val, "autoencoder"),
            "max_abs_acc": score_windows(model, val, "max_abs_acc"),
        },
        "test": {
            "autoencoder": score_windows(model, test, "autoencoder"),
            "max_abs_acc": score_windows(model, test, "max_abs_acc"),
        },
    }


def personal_scores(
    raw_scores: np.ndarray,
    labels: np.ndarray,
    trip_ids: np.ndarray,
    calibration_trips: list[str],
    driver_id: str,
    global_mean: float,
    global_std: float,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Normalize scores using only normal calibration windows."""
    calibration = np.isin(trip_ids, calibration_trips)
    normal = calibration & (labels == S.CLASS_TO_ID["normal"])
    values = raw_scores[normal & np.isfinite(raw_scores)]

    if not len(values):
        raise ValueError(f"No normal calibration scores for {driver_id}")

    baseline = make_personal_baseline(
        global_mean,
        global_std,
        values,
        driver_id,
        cfg,
    )
    return baseline.score(driver_id, raw_scores)


def false_alarms_per_hour(
    scores: np.ndarray,
    labels: np.ndarray,
    trip_ids: np.ndarray,
    timestamps: np.ndarray,
    threshold: float,
    trip_durations: dict[str, float],
    refractory_s: float = 5.0,
) -> float:
    """Count alerts on normal evaluation trips per normal driving hour."""
    if not np.isfinite(threshold):
        return float("nan")

    normal = labels == S.CLASS_TO_ID["normal"]
    normal_trips = sorted(set(trip_ids[normal].tolist()))

    if not normal_trips:
        return float("nan")

    false_alarms = 0
    normal_seconds = 0.0

    for trip_id in normal_trips:
        selected = normal & (trip_ids == trip_id)
        order = np.argsort(timestamps[selected])

        trip_scores = scores[selected][order]
        trip_times = timestamps[selected][order]

        finite = np.isfinite(trip_scores) & np.isfinite(trip_times)

        alerts = alerts_from_scores(
            trip_times[finite],
            trip_scores[finite],
            threshold,
            refractory_s,
        )

        false_alarms += len(alerts)
        normal_seconds += trip_durations[trip_id]

    if normal_seconds <= 0:
        return float("nan")

    return float(false_alarms / (normal_seconds / 3600.0))


def evaluate_driver_scores(
    scores: np.ndarray,
    labels: np.ndarray,
    trip_ids: np.ndarray,
    timestamps: np.ndarray,
    threshold: float,
    trip_durations: dict[str, float],
) -> dict[str, float]:
    """Calculate aggressive/drowsy detection and normal-trip false alarms."""
    aggressive = labels == S.CLASS_TO_ID["aggressive"]
    drowsy = labels == S.CLASS_TO_ID["drowsy"]

    return {
        "aggressive_detection": detection_rate(
            scores[aggressive],
            threshold,
        ),
        "drowsy_detection": detection_rate(
            scores[drowsy],
            threshold,
        ),
        "false_alarms_per_hour": false_alarms_per_hour(
            scores,
            labels,
            trip_ids,
            timestamps,
            threshold,
            trip_durations,
        ),
    }


def trip_duration_map(ds: WindowDataset) -> dict[str, float]:
    """Map trip IDs to their recorded durations."""
    return {trip.trip_id: trip.duration_s for trip in ds.trips}


def evaluate_one_fold(
    data_dirs: list[str],
    fold: dict[str, Any],
    personalization: dict[str, Any],
    ae_cfg: dict[str, Any],
    baseline_cfg: dict[str, Any],
    seed: int,
    pooled_data: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate global and personal scoring for one held-out driver."""
    train, val, test, val_ds, test_ds = prepare_fold(data_dirs, fold)

    raw = score_fold(train, val, test, ae_cfg, seed)

    val_info = personalization["drivers"][fold["val"]]
    test_info = personalization["drivers"][fold["test"]]

    val_cal = val_info["calibration"]
    val_eval = set(val_info["evaluation"])

    test_cal = test_info["calibration"]
    test_eval = set(test_info["evaluation"])

    test_times = timestamps_for(test_ds)

    test_durations = trip_duration_map(test_ds)

    results = []

    for score_name in ("autoencoder", "max_abs_acc"):
        train_raw = raw["train"][score_name]
        val_raw = raw["val"][score_name]
        test_raw = raw["test"][score_name]

        train_normal = (train.y == S.CLASS_TO_ID["normal"]) & np.isfinite(train_raw)
        global_mean, global_std = fit_global(train_raw[train_normal])

        val_global = (val_raw - global_mean) / global_std
        test_global = (test_raw - global_mean) / global_std

        val_personal = personal_scores(
            val_raw,
            val.y,
            val.trip_id,
            val_cal,
            fold["val"],
            global_mean,
            global_std,
            baseline_cfg,
        )

        test_personal = personal_scores(
            test_raw,
            test.y,
            test.trip_id,
            test_cal,
            fold["test"],
            global_mean,
            global_std,
            baseline_cfg,
        )

        val_keep = np.isin(val.trip_id, list(val_eval))
        test_keep = np.isin(test.trip_id, list(test_eval))

        val_labels = val.y[val_keep]
        test_labels = test.y[test_keep]

        val_global_eval = val_global[val_keep]
        test_global_eval = test_global[test_keep]

        val_personal_eval = val_personal[val_keep]
        test_personal_eval = test_personal[test_keep]

        test_trip_ids = test.trip_id[test_keep]
        test_timestamps = test_times[test_keep]

        for method, val_scores, test_scores in (
            ("global", val_global_eval, test_global_eval),
            ("personal", val_personal_eval, test_personal_eval),
        ):
            aggressive = val_labels == S.CLASS_TO_ID["aggressive"]
            threshold = target_threshold(
                val_scores[aggressive],
                0.70,
            )

            validation_detection = detection_rate(
                val_scores[aggressive],
                threshold,
            )

            metrics = evaluate_driver_scores(
                test_scores,
                test_labels,
                test_trip_ids,
                test_timestamps,
                threshold,
                test_durations,
            )

            results.append(
                {
                    "seed": seed,
                    "fold": fold["fold"],
                    "driver": fold["test"],
                    "validation_driver": fold["val"],
                    "score": score_name,
                    "method": method,
                    "threshold": threshold,
                    "validation_aggressive_detection": validation_detection,
                    **metrics,
                }
            )

            # Save each held-out driver's test data for the pooled analysis.
            if pooled_data is not None:
                pooled_data.append(
                    {
                        "seed": seed,
                        "driver": fold["test"],
                        "score": score_name,
                        "method": method,
                        "scores": test_scores.copy(),
                        "labels": test_labels.copy(),
                        "trip_ids": test_trip_ids.copy(),
                        "timestamps": test_timestamps.copy(),
                        "durations": test_durations.copy(),
                    }
                )

    return results


def evaluate_pooled(
    pooled_data: list[dict[str, Any]],
    targets: tuple[float, ...] = (0.50, 0.70, 0.80),
) -> list[dict[str, Any]]:
    """Evaluate shared thresholds across drivers d01-d05.

    Thresholds are selected using pooled evaluation labels, so these
    results are analysis-only and must not be treated as held-out results.
    """
    results = []

    groups: dict[tuple[int, str, str], list[dict[str, Any]]] = {}

    for item in pooled_data:
        if item["driver"] == "uah:d06":
            continue

        key = (item["seed"], item["score"], item["method"])
        groups.setdefault(key, []).append(item)

    aggressive_id = S.CLASS_TO_ID["aggressive"]

    for (seed, score_name, method), items in groups.items():
        scores = np.concatenate([item["scores"] for item in items])
        labels = np.concatenate([item["labels"] for item in items])
        trip_ids = np.concatenate([item["trip_ids"] for item in items])
        timestamps = np.concatenate([item["timestamps"] for item in items])

        durations: dict[str, float] = {}
        for item in items:
            durations.update(item["durations"])

        aggressive = labels == aggressive_id

        for target in targets:
            threshold = target_threshold(scores[aggressive], target)

            metrics = evaluate_driver_scores(
                scores,
                labels,
                trip_ids,
                timestamps,
                threshold,
                durations,
            )

            results.append(
                {
                    "seed": seed,
                    "score": score_name,
                    "method": method,
                    "target_detection": target,
                    "threshold": threshold,
                    "analysis_only": True,
                    **metrics,
                }
            )

    return results


def main() -> None:
    """Run per-driver and pooled personal-baseline evaluations."""
    parser = argparse.ArgumentParser(
        description="Evaluate global and personalized baselines on UAH."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/baselines_uah.yaml"),
    )
    parser.add_argument(
        "--personalization-config",
        type=Path,
        default=Path("configs/personalization.yaml"),
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("data/processed/uah_splits_candidate.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/ablations"),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--folds",
        nargs="*",
        type=int,
        default=None,
        help="Optional fold numbers to run; default runs all folds.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional AE epoch override for smoke testing.",
    )

    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    baseline_cfg = yaml.safe_load(args.personalization_config.read_text(encoding="utf-8"))
    split_record = load_splits(args.splits)

    seeds = args.seeds if args.seeds is not None else config["seed_list"]

    ae_cfg = dict(config["ae"])
    if args.epochs is not None:
        ae_cfg["epochs"] = args.epochs
        ae_cfg["patience"] = min(
            int(ae_cfg.get("patience", args.epochs)),
            args.epochs,
        )

    data_dirs = [str(Path("data/processed") / name) for name in config["data"]["dirs"]]

    folds = split_record["lodo"]["uah"]["folds"]
    if args.folds is not None:
        selected = set(args.folds)
        folds = [fold for fold in folds if fold["fold"] in selected]

        if not folds:
            raise ValueError("No matching fold numbers found.")

    personalization = split_record["personalization"]

    per_driver_rows: list[dict[str, Any]] = []
    pooled_data: list[dict[str, Any]] = []

    for seed in seeds:
        print(f"\nRunning seed {seed}")

        for fold in folds:
            print(f"  Fold {fold['fold']}: validation={fold['val']}, test={fold['test']}")

            set_seed(seed)

            rows = evaluate_one_fold(
                data_dirs=data_dirs,
                fold=fold,
                personalization=personalization,
                ae_cfg=ae_cfg,
                baseline_cfg=baseline_cfg,
                seed=seed,
                pooled_data=pooled_data,
            )
            per_driver_rows.extend(rows)

    pooled_rows = evaluate_pooled(pooled_data)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    per_driver_path = args.output_dir / "A4_per_driver.csv"
    pooled_path = args.output_dir / "A4_pooled.csv"

    pd.DataFrame(per_driver_rows).to_csv(
        per_driver_path,
        index=False,
    )
    pd.DataFrame(pooled_rows).to_csv(
        pooled_path,
        index=False,
    )

    print("\nEvaluation complete.")
    print(f"Per-driver results: {per_driver_path}")
    print(f"Pooled results:     {pooled_path}")


if __name__ == "__main__":
    main()
