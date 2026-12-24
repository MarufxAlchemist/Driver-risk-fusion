"""A3: Motion-only B2 robustness experiments on UAH-DriveSet."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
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

MISSING_FRACTIONS = [0.0, 0.1, 0.25, 0.5, 1.0]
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
    seed: int,
) -> dict[float, float]:
    """Evaluate missing motion steps at different fractions."""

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
        fractions=MISSING_FRACTIONS,
        seed=seed,
    )


def append_result(
    rows: list[dict[str, Any]],
    seed: int,
    fold: int,
    condition: str,
    macro_f1: float,
    fraction: float | None = None,
) -> None:
    """Append one experiment result."""

    rows.append(
        {
            "seed": seed,
            "fold": fold,
            "condition": condition,
            "fraction": fraction,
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

        grouped.setdefault(key, {}).setdefault(seed, []).append(
            float(row["macro_f1"])
        )

    summary = {}

    for key, seed_groups in grouped.items():
        seed_means = [
            float(np.mean(scores))
            for scores in seed_groups.values()
        ]

        summary[key] = {
            "mean": float(np.mean(seed_means)),
            "std": (
                float(np.std(seed_means, ddof=1))
                if len(seed_means) > 1
                else 0.0
            ),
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
        "macro_f1",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_missing_steps(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Plot missing-step macro-F1 with mean and standard deviation across seeds."""

    fractions = []
    means = []
    stds = []

    for fraction in MISSING_FRACTIONS:
        seed_groups: dict[int, list[float]] = {}

        for row in rows:
            if (
                row["condition"] == "missing_steps"
                and row["fraction"] is not None
                and float(row["fraction"]) == fraction
            ):
                seed = int(row["seed"])
                seed_groups.setdefault(seed, []).append(
                    float(row["macro_f1"])
                )

        if not seed_groups:
            continue

        seed_means = [
            float(np.mean(scores))
            for scores in seed_groups.values()
        ]

        fractions.append(fraction)
        means.append(float(np.mean(seed_means)))
        stds.append(
            float(np.std(seed_means, ddof=1))
            if len(seed_means) > 1
            else 0.0
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        fractions,
        means,
        yerr=stds,
        marker="o",
        capsize=4,
    )
    plt.xlabel("Fraction of missing motion steps")
    plt.ylabel("Macro-F1")
    plt.title("B2 Motion Robustness: Missing Steps")
    plt.xticks(MISSING_FRACTIONS)
    plt.ylim(0.0, 1.0)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_raw_degradation(
    rows: list[dict[str, Any]],
    condition: str,
    output_path: Path,
) -> None:
    """Compare clean and degraded macro-F1 across seeds."""

    seed_scores: dict[int, dict[str, list[float]]] = {}

    for row in rows:
        label = row["condition"]

        if label not in ("clean", condition):
            continue

        seed = int(row["seed"])

        seed_scores.setdefault(
            seed,
            {"clean": [], condition: []},
        )[label].append(float(row["macro_f1"]))

    clean_means = []
    degraded_means = []

    for seed in sorted(seed_scores):
        values = seed_scores[seed]

        if values["clean"] and values[condition]:
            clean_means.append(float(np.mean(values["clean"])))
            degraded_means.append(float(np.mean(values[condition])))

    if not clean_means:
        raise ValueError(
            f"No paired clean/degraded results for {condition}"
        )

    labels = ["Clean", condition.replace("_", " ").title()]

    means = [
        float(np.mean(clean_means)),
        float(np.mean(degraded_means)),
    ]

    stds = [
        float(np.std(clean_means, ddof=1))
        if len(clean_means) > 1 else 0.0,
        float(np.std(degraded_means, ddof=1))
        if len(degraded_means) > 1 else 0.0,
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 5))
    plt.bar(labels, means, yerr=stds, capsize=5)
    plt.ylabel("Macro-F1")
    plt.title(f"B2 Motion Robustness: {labels[1]}")
    plt.ylim(0.0, 1.0)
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
        raise ValueError(
            "A3 and baseline configurations must use the same LODO dataset."
        )

    if baseline_cfg["data"]["splits"] != robustness_cfg["data"]["splits"]:
        raise ValueError(
            "A3 and baseline configurations must use the same split file."
        )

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
) -> dict[str, Path]:
    """Check that every degraded UAH dataset exists."""

    processed_dir = data_dir() / "processed"
    degradation_dirs = {}

    for name, settings in robustness_cfg["degradations"].items():
        directory = processed_dir / settings["directory"]

        if not directory.exists():
            raise FileNotFoundError(
                f"Degraded dataset not found: {directory}"
            )

        if not (directory / "manifest.csv").exists():
            raise FileNotFoundError(
                f"Manifest not found in: {directory}"
            )

        degradation_dirs[name] = directory

    return degradation_dirs
def run_one_fold(
    seed: int,
    fold: dict[str, Any],
    clean_dirs: list[Path],
    degradation_dirs: dict[str, Path],
    robustness_cfg: dict[str, Any],
    baseline_cfg: dict[str, Any],
    classes: list[int],
) -> list[dict[str, Any]]:
    """Train B2 on clean data and evaluate all robustness conditions."""

    rows: list[dict[str, Any]] = []

    # Train and validation data come only from clean UAH trips.
    train, val, clean_test = L.fold_windows(clean_dirs, fold)

    model, hist = L.train_sensor_lstm(
        train,
        val,
        classes,
        baseline_cfg["b2"],
        seed,
    )

    # Evaluate the clean test data.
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

    # Evaluate missing-step conditions.
    missing_results = evaluate_missing_steps(
        model,
        train,
        fold,
        classes,
        clean_dirs,
        baseline_cfg["b2"]["batch_size"],
        seed,
    )

    for fraction, score in missing_results.items():
        append_result(
            rows,
            seed,
            fold_number,
            "missing_steps",
            float(score),
            float(fraction),
        )

    # Evaluate each pre-generated raw-sensor degradation.
    for condition, directory in degradation_dirs.items():
        result = evaluate_raw_degradation(
            model,
            hist,
            train,
            fold,
            classes,
            directory,
        )

        append_result(
            rows,
            seed,
            fold_number,
            condition,
            float(result["macro_f1"]),
        )

    return rows
def run_experiment(
    robustness_cfg: dict[str, Any],
    baseline_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run the complete motion-only B2 robustness experiment."""

    clean_dirs, _, folds = load_lodo_folds(robustness_cfg)

    degradation_dirs = validate_degradation_directories(
        robustness_cfg
    )

    classes = [
        S.CLASS_TO_ID[name]
        for name in baseline_cfg["classes"]
    ]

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

    # Save every fold and seed result.
    results_path = output_dir / "A3_results.csv"
    save_results_csv(rows, results_path)

    # Save the missing-steps plot.
    plot_missing_steps(
        rows,
        output_dir / "A3_missing_steps.png",
    )

    # Save one plot for each raw-sensor degradation.
    for condition in robustness_cfg["degradations"]:
        plot_raw_degradation(
            rows,
            condition,
            output_dir / f"A3_{condition}.png",
        )

    log.info("Experiment completed.")
    log.info("Results saved to %s", results_path)


if __name__ == "__main__":
    main()
