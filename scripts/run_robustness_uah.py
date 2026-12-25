"""A3: Motion-only B2 robustness experiments on UAH-DriveSet."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from driverisk.data import schema as S
from driverisk.data.datasets import WindowDataset
from driverisk.evaluation.robustness import robustness_curve
from driverisk.training import lodo as L
from driverisk.utils.config import load_config
from driverisk.utils.paths import data_dir, experiments_dir

log = logging.getLogger(__name__)


def make_predictor(model: torch.nn.Module, classes: list[int]):
    """Create a predictor that returns original class IDs."""

    def predict(batch: dict) -> np.ndarray:
        model.eval()

        with torch.no_grad():
            logits = model(
                batch["x_m"],
                batch["nan_m"],
                batch["mask_m"],
            )

            predictions = logits.argmax(dim=1).cpu().numpy()

        return np.asarray(classes)[predictions]

    return predict


def load_degraded_test(
    dataset_dir: Path,
    fold: dict[str, Any],
    train_norm: Any,
):
    """Load degraded test windows using clean training normalization."""

    dataset = WindowDataset(
        [dataset_dir],
        "test",
        norm_stats=train_norm,
        drivers=[fold["test"]],
    )

    return L.stack_windows(dataset, "motion")


def evaluate_raw_degradation(
    model: torch.nn.Module,
    hist: Any,
    train: Any,
    fold: dict[str, Any],
    classes: list[int],
    dataset_dir: Path,
) -> dict[str, Any]:
    """Evaluate the model on a pre-generated degraded dataset."""

    degraded_test = load_degraded_test(
        dataset_dir,
        fold,
        train.norm,
    )

    return L._test_result(
        model,
        hist,
        degraded_test,
        classes,
    )


def evaluate_missing_steps(
    model: torch.nn.Module,
    train: Any,
    fold: dict[str, Any],
    classes: list[int],
    clean_dirs: list[Path],
    batch_size: int,
    fractions: list[float],
    seed: int,
) -> dict[float, float]:
    """Evaluate missing motion steps at configured fractions."""

    dataset = WindowDataset(
        clean_dirs,
        "test",
        norm_stats=train.norm,
        drivers=[fold["test"]],
    )

    batches = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    return robustness_curve(
        predict=make_predictor(model, classes),
        batches=batches,
        modality="motion",
        fractions=fractions,
        seed=seed,
    )


def append_result(
    rows: list[dict[str, Any]],
    seed: int,
    fold: int,
    condition: str,
    macro_f1: float,
    fraction: float | None = None,
    degradation: str | None = None,
    level: float | None = None,
    axis: str | None = None,
) -> None:
    """Append one experiment result."""

    rows.append(
        {
            "seed": seed,
            "fold": fold,
            "condition": condition,
            "fraction": fraction,
            "degradation": degradation,
            "level": level,
            "axis": axis,
            "macro_f1": macro_f1,
        }
    )


def summarize_results(
    rows: list[dict[str, Any]],
) -> dict[tuple[str, float | None], dict[str, float]]:
    """Calculate mean and standard deviation across seed averages."""

    grouped: dict[
        tuple[str, float | None],
        dict[int, list[float]],
    ] = {}

    for row in rows:
        key = (row["condition"], row["fraction"])
        seed = int(row["seed"])

        grouped.setdefault(key, {}).setdefault(seed, []).append(float(row["macro_f1"]))

    summary = {}

    for key, seed_groups in grouped.items():
        seed_means = [float(np.mean(scores)) for scores in seed_groups.values()]

        summary[key] = {
            "mean": float(np.mean(seed_means)),
            "std": (float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0),
        }

    return summary


def save_results_csv(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Save every fold and seed result to CSV."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "seed",
        "fold",
        "condition",
        "fraction",
        "degradation",
        "level",
        "axis",
        "macro_f1",
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_summary_csv(
    rows: list[dict[str, Any]],
    summary: dict[tuple[str, float | None], dict[str, float]],
    output_path: Path,
) -> None:
    """Save aggregated results using the A3 summary CSV schema."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "Condition",
        "Degradation",
        "Level",
        "Axis",
        "Fraction",
        "Seeds",
        "FoldsPerSeed",
        "Mean",
        "Std",
    ]

    summary_rows = []

    for (condition, fraction), stats in summary.items():
        matching = [
            row for row in rows if (row["condition"], row["fraction"]) == (condition, fraction)
        ]

        seeds = sorted({int(row["seed"]) for row in matching})
        first_seed = seeds[0]
        folds_per_seed = len(
            {int(row["fold"]) for row in matching if int(row["seed"]) == first_seed}
        )

        metadata = matching[0]

        summary_rows.append(
            {
                "Condition": condition,
                "Degradation": metadata["degradation"] or "",
                "Level": metadata["level"] if metadata["level"] is not None else "",
                "Axis": metadata["axis"] or "",
                "Fraction": fraction if fraction is not None else "",
                "Seeds": len(seeds),
                "FoldsPerSeed": folds_per_seed,
                "Mean": f"{stats['mean']:.4f}".rstrip("0").rstrip("."),
                "Std": f"{stats['std']:.4f}".rstrip("0").rstrip("."),
            }
        )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)


def plot_missing_steps(
    rows: list[dict[str, Any]],
    output_path: Path,
    fractions: list[float],
) -> None:
    """Plot missing-step macro-F1 across configured fractions."""

    x_values = []
    means = []
    stds = []

    for fraction in fractions:
        seed_groups: dict[int, list[float]] = {}

        for row in rows:
            if (
                row["condition"] == "missing_steps"
                and row["fraction"] is not None
                and float(row["fraction"]) == fraction
            ):
                seed = int(row["seed"])
                seed_groups.setdefault(seed, []).append(float(row["macro_f1"]))

        if not seed_groups:
            continue

        seed_means = [float(np.mean(scores)) for scores in seed_groups.values()]

        x_values.append(fraction)
        means.append(float(np.mean(seed_means)))
        stds.append(float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0)

    if not x_values:
        raise ValueError("No missing-step results found.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        x_values,
        means,
        yerr=stds,
        marker="o",
        capsize=4,
    )
    plt.xlabel("Fraction of missing motion steps")
    plt.ylabel("Macro-F1")
    plt.title("B2 Motion Robustness: Missing Steps")
    plt.xticks(fractions)
    plt.ylim(0.0, 1.0)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def get_level_value(
    category: str,
    level_cfg: dict[str, Any],
) -> tuple[float | None, str | None]:
    """Extract the numeric degradation level and optional rotation axis."""

    if category == "noise":
        return float(level_cfg["snr_db"]), None

    if category in (
        "random_sample_loss",
        "contiguous_sample_loss",
    ):
        return float(level_cfg["fraction"]), None

    if category == "phone_rotation":
        angles = level_cfg["rotation_deg"]
        axis_names = ("x", "y", "z")

        if len(angles) != 3:
            raise ValueError(f"Rotation must contain three angles: {level_cfg['name']}")

        nonzero = [
            (axis_names[index], float(angle))
            for index, angle in enumerate(angles)
            if float(angle) != 0.0
        ]

        if len(nonzero) != 1:
            raise ValueError(
                f"Each rotation level must rotate exactly one axis: {level_cfg['name']}"
            )

        axis, angle = nonzero[0]
        return angle, axis

    raise ValueError(f"Unknown degradation category: {category}")


def plot_raw_degradation(
    rows: list[dict[str, Any]],
    condition: str,
    output_path: Path,
    axis: str | None = None,
) -> None:
    """Plot a degradation curve with clean baseline reference."""

    grouped: dict[float, dict[int, list[float]]] = {}
    clean_by_seed: dict[int, list[float]] = {}

    for row in rows:
        seed = int(row["seed"])

        if row["condition"] == "clean":
            clean_by_seed.setdefault(seed, []).append(float(row["macro_f1"]))

        if row.get("degradation") != condition:
            continue

        # Keep X, Y, and Z rotation results separate.
        if condition == "phone_rotation":
            if row.get("axis") != axis:
                continue

        level = row.get("level")

        if level is None:
            continue

        level = float(level)

        grouped.setdefault(level, {}).setdefault(
            seed,
            [],
        ).append(float(row["macro_f1"]))

    if not grouped:
        raise ValueError(f"No results found for degradation: {condition}, axis: {axis}")

    x_values = []
    means = []
    stds = []

    for level in sorted(grouped):
        seed_means = [float(np.mean(scores)) for scores in grouped[level].values()]

        x_values.append(level)
        means.append(float(np.mean(seed_means)))
        stds.append(float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0)

    clean_means = [float(np.mean(scores)) for scores in clean_by_seed.values()]

    clean_mean = float(np.mean(clean_means)) if clean_means else None

    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))

    label = condition.replace("_", " ").title()

    if axis is not None:
        label = f"{label} - {axis.upper()} axis"

    plt.errorbar(
        x_values,
        means,
        yerr=stds,
        marker="o",
        capsize=4,
        label=label,
    )

    if clean_mean is not None:
        plt.axhline(
            clean_mean,
            linestyle="--",
            label="Clean baseline",
        )

    if condition == "phone_rotation":
        plt.xlabel(f"Rotation angle ({axis.upper()} axis, degrees)")
        title = f"Phone Rotation - {axis.upper()} Axis"

    elif condition == "noise":
        plt.xlabel("Noise level (SNR in dB)")
        title = "Noise Robustness"

    else:
        plt.xlabel("Fraction of lost samples")
        title = condition.replace("_", " ").title()

    plt.ylabel("Macro-F1")
    plt.title(f"B2 Motion Robustness: {title}")
    plt.ylim(0.0, 1.0)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def load_experiment_configs(
    config_name: str = "robustness_uah",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load A3 settings and the original B2 baseline configuration."""

    robustness_cfg = load_config(config_name)

    baseline_name = robustness_cfg["baseline"]["config"]
    baseline_cfg = load_config(baseline_name)

    if baseline_cfg["data"]["lodo_dataset"] != robustness_cfg["data"]["lodo_dataset"]:
        raise ValueError("A3 and baseline configurations must use the same LODO dataset.")

    if baseline_cfg["data"]["splits"] != robustness_cfg["data"]["splits"]:
        raise ValueError("A3 and baseline configurations must use the same split file.")

    return robustness_cfg, baseline_cfg


def load_lodo_folds(
    robustness_cfg: dict[str, Any],
) -> tuple[list[Path], Path, list[dict[str, Any]]]:
    """Load clean UAH data, split file, and all LODO folds."""

    processed_dir = data_dir() / "processed"

    clean_dirs = [processed_dir / robustness_cfg["data"]["clean_dir"]]

    split_path = processed_dir / robustness_cfg["data"]["splits"]

    if not split_path.exists():
        raise FileNotFoundError(f"LODO split file not found: {split_path}")

    for directory in clean_dirs:
        if not (directory / "manifest.csv").exists():
            raise FileNotFoundError(f"Clean dataset manifest not found: {directory}")

    with split_path.open(encoding="utf-8") as file:
        split_record = json.load(file)

    dataset_name = robustness_cfg["data"]["lodo_dataset"]

    if dataset_name not in split_record["lodo"]:
        raise KeyError(f"Dataset {dataset_name!r} missing from split record.")

    folds = split_record["lodo"][dataset_name]["folds"]

    if len(folds) != 6:
        raise ValueError(f"Expected 6 LODO folds, found {len(folds)}.")

    return clean_dirs, split_path, folds


def validate_degradation_directories(
    robustness_cfg: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Validate every dataset directory for every degradation level."""

    processed_dir = data_dir() / "processed"
    degradation_dirs = {}

    for category, settings in robustness_cfg["degradations"].items():
        levels = settings.get("levels")

        if not isinstance(levels, list) or not levels:
            raise ValueError(f"Degradation {category!r} must contain a non-empty levels list.")

        validated_levels = []

        for level_cfg in levels:
            name = level_cfg["name"]
            directory_name = level_cfg["directory"]
            directory = processed_dir / directory_name

            if not directory.exists():
                raise FileNotFoundError(f"Degraded dataset {name!r} not found: {directory}")

            if not (directory / "manifest.csv").exists():
                raise FileNotFoundError(f"Manifest not found in: {directory}")

            level_value, axis = get_level_value(
                category,
                level_cfg,
            )

            validated_levels.append(
                {
                    "name": name,
                    "directory": directory,
                    "level": level_value,
                    "axis": axis,
                }
            )

        degradation_dirs[category] = validated_levels

    return degradation_dirs


def run_one_fold(
    seed: int,
    fold: dict[str, Any],
    clean_dirs: list[Path],
    degradation_dirs: dict[str, list[dict[str, Any]]],
    robustness_cfg: dict[str, Any],
    baseline_cfg: dict[str, Any],
    classes: list[int],
) -> list[dict[str, Any]]:
    """Train B2 on clean data and evaluate all robustness conditions."""

    rows: list[dict[str, Any]] = []

    train, val, clean_test = L.fold_windows(
        clean_dirs,
        fold,
    )

    model, hist = L.train_sensor_lstm(
        train,
        val,
        classes,
        baseline_cfg["b2"],
        seed,
    )

    clean_result = L._test_result(
        model,
        hist,
        clean_test,
        classes,
    )

    fold_number = int(fold["fold"])

    append_result(
        rows,
        seed,
        fold_number,
        "clean",
        float(clean_result["macro_f1"]),
    )

    missing_cfg = robustness_cfg["missing_steps"]

    missing_results = evaluate_missing_steps(
        model,
        train,
        fold,
        classes,
        clean_dirs,
        baseline_cfg["b2"]["batch_size"],
        [float(value) for value in missing_cfg["fractions"]],
        int(missing_cfg["seed"]),
    )

    for fraction, score in missing_results.items():
        append_result(
            rows,
            seed,
            fold_number,
            "missing_steps",
            float(score),
            fraction=float(fraction),
        )

    for category, levels in degradation_dirs.items():
        for level_cfg in levels:
            result = evaluate_raw_degradation(
                model,
                hist,
                train,
                fold,
                classes,
                level_cfg["directory"],
            )

            append_result(
                rows,
                seed,
                fold_number,
                level_cfg["name"],
                float(result["macro_f1"]),
                degradation=category,
                level=level_cfg["level"],
                axis=level_cfg["axis"],
            )

    return rows


def run_experiment(
    robustness_cfg: dict[str, Any],
    baseline_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run the complete motion-only B2 robustness experiment."""

    clean_dirs, _, folds = load_lodo_folds(robustness_cfg)

    degradation_dirs = validate_degradation_directories(robustness_cfg)

    classes = [S.CLASS_TO_ID[name] for name in baseline_cfg["classes"]]

    seeds = robustness_cfg["training"]["seeds"]
    all_rows: list[dict[str, Any]] = []

    for seed in seeds:
        log.info("Starting experiment with seed %s", seed)

        for fold in folds:
            fold_number = fold["fold"]

            log.info(
                "Training seed %s, fold %s",
                seed,
                fold_number,
            )

            fold_rows = run_one_fold(
                seed,
                fold,
                clean_dirs,
                degradation_dirs,
                robustness_cfg,
                baseline_cfg,
                classes,
            )

            all_rows.extend(fold_rows)

    return all_rows


def main() -> None:
    """Load configuration, run experiments, and save results."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    robustness_cfg, baseline_cfg = load_experiment_configs()

    rows = run_experiment(
        robustness_cfg,
        baseline_cfg,
    )

    output_dir = experiments_dir() / "ablations"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save individual fold and seed results.
    results_path = output_dir / "A3_results.csv"
    save_results_csv(rows, results_path)

    # Save aggregated summary results.
    summary = summarize_results(rows)
    summary_path = output_dir / "A3_summary.csv"
    save_summary_csv(rows, summary, summary_path)

    # Plot missing-step robustness.
    missing_cfg = robustness_cfg["missing_steps"]
    plot_missing_steps(
        rows,
        output_dir / "A3_missing_steps.png",
        [float(value) for value in missing_cfg["fractions"]],
    )

    # Generate separate plots for X, Y, and Z phone rotations.
    for category in robustness_cfg["degradations"]:
        if category == "phone_rotation":
            for axis in ("x", "y", "z"):
                plot_raw_degradation(
                    rows,
                    category,
                    output_dir / f"A3_phone_rotation_{axis}.png",
                    axis=axis,
                )
        else:
            plot_raw_degradation(
                rows,
                category,
                output_dir / f"A3_{category}.png",
            )

    log.info("Experiment completed.")
    log.info("Results saved to %s", results_path)
    log.info("Summary saved to %s", summary_path)


if __name__ == "__main__":
    main()
