import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from driverisk.data import schema as S

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "run_robustness_uah.py"

SPEC = importlib.util.spec_from_file_location(
    "run_robustness_uah",
    SCRIPT_PATH,
)
A3 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(A3)


# --------------------------------------------------
# Existing tests
# --------------------------------------------------


def test_summarize_results():
    rows = [
        {
            "seed": 0,
            "fold": 1,
            "condition": "clean",
            "fraction": None,
            "macro_f1": 0.6,
        },
        {
            "seed": 0,
            "fold": 2,
            "condition": "clean",
            "fraction": None,
            "macro_f1": 0.8,
        },
        {
            "seed": 1,
            "fold": 1,
            "condition": "clean",
            "fraction": None,
            "macro_f1": 0.7,
        },
        {
            "seed": 1,
            "fold": 2,
            "condition": "clean",
            "fraction": None,
            "macro_f1": 0.9,
        },
    ]

    result = A3.summarize_results(rows)[("clean", None)]

    assert result["mean"] == pytest.approx(0.75)
    assert result["std"] == pytest.approx(np.std([0.7, 0.8], ddof=1))


def test_save_results_csv(tmp_path):
    rows = [
        {
            "seed": 0,
            "fold": 1,
            "condition": "clean",
            "fraction": None,
            "macro_f1": 0.65,
        }
    ]

    output = tmp_path / "results" / "results.csv"

    A3.save_results_csv(rows, output)

    assert output.exists()

    content = output.read_text(encoding="utf-8")

    assert "macro_f1" in content
    assert "0.65" in content
    assert "clean" in content


def test_load_experiment_configs(monkeypatch):
    robustness = {
        "baseline": {"config": "baselines_uah.yaml"},
        "data": {
            "lodo_dataset": "uah",
            "splits": "uah_splits.json",
        },
    }

    baseline = {
        "data": {
            "lodo_dataset": "uah",
            "splits": "uah_splits.json",
        }
    }

    def fake_load_config(name):
        if name == "robustness_uah":
            return robustness
        return baseline

    monkeypatch.setattr(A3, "load_config", fake_load_config)

    result, base = A3.load_experiment_configs()

    assert result == robustness
    assert base == baseline


def test_load_experiment_configs_rejects_mismatched_dataset(monkeypatch):
    robustness = {
        "baseline": {"config": "baselines_uah.yaml"},
        "data": {
            "lodo_dataset": "uah",
            "splits": "uah_splits.json",
        },
    }

    baseline = {
        "data": {
            "lodo_dataset": "different",
            "splits": "uah_splits.json",
        }
    }

    def fake_load_config(name):
        return robustness if name == "robustness_uah" else baseline

    monkeypatch.setattr(A3, "load_config", fake_load_config)

    with pytest.raises(ValueError, match="LODO dataset"):
        A3.load_experiment_configs()


# --------------------------------------------------
# Synthetic dataset and real end-to-end test
# --------------------------------------------------


def _create_tiny_dataset(root: Path, degraded: bool = False) -> None:
    """Create synthetic trips for real LODO training and evaluation."""

    root.mkdir(parents=True, exist_ok=True)
    manifest_rows = []

    for split, driver_id in [
        ("train", "d01"),
        ("val", "d02"),
        ("test", "d03"),
    ]:
        trip_id = f"own_{driver_id}_20261225_01"
        n_steps = 100

        t = np.arange(n_steps, dtype=np.float32) * S.STEP_S

        y_cls = np.zeros(n_steps, dtype=np.int8)
        y_cls[50:] = 1

        x_v = np.zeros((n_steps, S.DV), dtype=np.float32)
        x_m = np.zeros((n_steps, S.DM), dtype=np.float32)

        for feature in range(S.DM):
            x_m[:, feature] = np.sin(t * (feature + 1) * 0.2) + y_cls.astype(np.float32) * 0.5

        if degraded:
            x_m[:, 0] += 0.25

        data = {
            S.COL_T: t,
            **{column: x_v[:, index] for index, column in enumerate(S.VISION_COLUMNS)},
            **{column: x_m[:, index] for index, column in enumerate(S.MOTION_COLUMNS)},
            S.COL_MASK_V: np.ones(n_steps, dtype=bool),
            S.COL_MASK_M: np.ones(n_steps, dtype=bool),
            S.COL_Y_CLS: y_cls,
            S.COL_CONTRACT: [S.CONTRACT_VERSION] * n_steps,
        }

        files = S.trip_files(trip_id)

        pd.DataFrame(data).to_parquet(
            root / files["parquet"],
            index=False,
        )

        (root / files["events"]).write_text(
            "[]",
            encoding="utf-8",
        )

        (root / files["meta"]).write_text(
            json.dumps({"events_annotated": False}),
            encoding="utf-8",
        )

        manifest_rows.append(
            {
                "trip_id": trip_id,
                "dataset": "own",
                "driver_id": driver_id,
                "pairing": "motion_only",
                "duration_s": float(n_steps * S.STEP_S),
                "n_steps": n_steps,
                "behavior_tag": "synthetic",
                "road_type": "synthetic",
                "vehicle_id": "synthetic",
                "split": split,
                "source_version": "test",
                "contract_version": S.CONTRACT_VERSION,
            }
        )

    pd.DataFrame(manifest_rows).to_csv(
        root / "manifest.csv",
        index=False,
    )


def test_tiny_end_to_end_run(tmp_path):
    """Run actual B2 training and robustness evaluation on synthetic trips."""

    clean_dir = tmp_path / "clean"
    degraded_dir = tmp_path / "degraded"

    _create_tiny_dataset(clean_dir)
    _create_tiny_dataset(degraded_dir, degraded=True)

    fold = {
        "fold": 0,
        "train": ["own:d01"],
        "val": "own:d02",
        "test": "own:d03",
    }

    robustness_cfg = {
        "missing_steps": {
            "fractions": [0.0],
            "seed": 42,
        },
    }

    baseline_cfg = {
        "b2": {
            "hidden": 4,
            "layers": 1,
            "dropout": 0.0,
            "epochs": 1,
            "patience": 1,
            "batch_size": 4,
            "lr": 0.001,
            "weight_decay": 0.0,
        },
    }

    rows = A3.run_one_fold(
        seed=42,
        fold=fold,
        clean_dirs=[clean_dir],
        degradation_dirs={
            "synthetic": [
                {
                    "name": "synthetic_degraded",
                    "directory": degraded_dir,
                    "level": 0.25,
                    "axis": None,
                }
            ],
        },
        robustness_cfg=robustness_cfg,
        baseline_cfg=baseline_cfg,
        classes=[0, 1],
    )

    conditions = {row["condition"] for row in rows}

    assert conditions == {
        "clean",
        "missing_steps",
        "synthetic_degraded",
    }
    assert len(rows) == 3

    for row in rows:
        assert 0.0 <= row["macro_f1"] <= 1.0

    clean_score = next(row["macro_f1"] for row in rows if row["condition"] == "clean")

    zero_missing_score = next(
        row["macro_f1"] for row in rows if row["condition"] == "missing_steps"
    )

    assert zero_missing_score == pytest.approx(
        clean_score,
        abs=1e-7,
    )


# --------------------------------------------------
# Summary CSV regression test
# --------------------------------------------------


def test_save_summary_csv_preserves_existing_a3_results(tmp_path):
    """Verify summary generation against the existing A3 summary."""

    repo_root = Path(__file__).resolve().parents[2]
    results_path = repo_root / "experiments" / "ablations" / "A3_results.csv"
    expected_path = repo_root / "experiments" / "ablations" / "A3_summary.csv"

    with results_path.open(encoding="utf-8", newline="") as file:
        raw_rows = list(csv.DictReader(file))

    rows = []
    for raw in raw_rows:
        rows.append(
            {
                "seed": int(raw["seed"]),
                "fold": int(raw["fold"]),
                "condition": raw["condition"],
                "fraction": float(raw["fraction"]) if raw["fraction"] else None,
                "degradation": raw["degradation"] or None,
                "level": float(raw["level"]) if raw["level"] else None,
                "axis": raw["axis"] or None,
                "macro_f1": float(raw["macro_f1"]),
            }
        )

    summary = A3.summarize_results(rows)
    generated_path = tmp_path / "A3_summary.csv"
    A3.save_summary_csv(rows, summary, generated_path)

    with expected_path.open(encoding="utf-8", newline="") as file:
        expected = list(csv.DictReader(file))

    with generated_path.open(encoding="utf-8", newline="") as file:
        generated = list(csv.DictReader(file))

    assert len(expected) == 24
    assert len(generated) == 24

    def sort_key(row):
        return (row["Condition"], row["Fraction"])

    generated_sorted = sorted(generated, key=sort_key)
    expected_sorted = sorted(expected, key=sort_key)

    assert generated_sorted == expected_sorted


# --------------------------------------------------
# Degradation level tests
# --------------------------------------------------


def test_get_noise_level_value():
    value, axis = A3.get_level_value(
        "noise",
        {"name": "noise_20db", "snr_db": 20},
    )

    assert value == 20.0
    assert axis is None


def test_get_random_sample_loss_level_value():
    value, axis = A3.get_level_value(
        "random_sample_loss",
        {"name": "random_loss_25", "fraction": 0.25},
    )

    assert value == 0.25
    assert axis is None


def test_get_contiguous_sample_loss_level_value():
    value, axis = A3.get_level_value(
        "contiguous_sample_loss",
        {"name": "contiguous_loss_50", "fraction": 0.5},
    )

    assert value == 0.5
    assert axis is None


@pytest.mark.parametrize(
    ("angles", "expected_angle", "expected_axis"),
    [
        ([15, 0, 0], 15.0, "x"),
        ([0, 30, 0], 30.0, "y"),
        ([0, 0, 60], 60.0, "z"),
    ],
)
def test_get_phone_rotation_level_value(
    angles,
    expected_angle,
    expected_axis,
):
    value, axis = A3.get_level_value(
        "phone_rotation",
        {
            "name": "test_rotation",
            "rotation_deg": angles,
        },
    )

    assert value == expected_angle
    assert axis == expected_axis


def test_rotation_rejects_multiple_axes():
    with pytest.raises(ValueError, match="exactly one axis"):
        A3.get_level_value(
            "phone_rotation",
            {
                "name": "invalid_rotation",
                "rotation_deg": [15, 30, 0],
            },
        )


def test_rotation_rejects_zero_rotation():
    with pytest.raises(ValueError, match="exactly one axis"):
        A3.get_level_value(
            "phone_rotation",
            {
                "name": "zero_rotation",
                "rotation_deg": [0, 0, 0],
            },
        )


def test_rotation_rejects_wrong_number_of_angles():
    with pytest.raises(ValueError, match="three angles"):
        A3.get_level_value(
            "phone_rotation",
            {
                "name": "invalid_rotation",
                "rotation_deg": [15, 30],
            },
        )


def test_unknown_degradation_category():
    with pytest.raises(ValueError, match="Unknown degradation category"):
        A3.get_level_value(
            "unknown",
            {"name": "test"},
        )


# --------------------------------------------------
# Degradation directory validation tests
# --------------------------------------------------


def test_validate_degradation_directories_success(
    tmp_path,
    monkeypatch,
):
    processed_dir = tmp_path / "processed"

    noise_dir = processed_dir / "uah_noise20"
    noise_dir.mkdir(parents=True)

    (noise_dir / "manifest.csv").write_text(
        "trip_id\ntrip_001\n",
        encoding="utf-8",
    )

    rotation_dir = processed_dir / "uah_rot_x15"
    rotation_dir.mkdir(parents=True)

    (rotation_dir / "manifest.csv").write_text(
        "trip_id\ntrip_001\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        A3,
        "data_dir",
        lambda: tmp_path,
    )

    config = {
        "degradations": {
            "noise": {
                "levels": [
                    {
                        "name": "noise_20db",
                        "directory": "uah_noise20",
                        "snr_db": 20,
                    }
                ]
            },
            "phone_rotation": {
                "levels": [
                    {
                        "name": "rotation_x_15",
                        "directory": "uah_rot_x15",
                        "rotation_deg": [15, 0, 0],
                    }
                ]
            },
        }
    }

    result = A3.validate_degradation_directories(config)

    assert "noise" in result
    assert "phone_rotation" in result

    assert result["noise"][0]["name"] == "noise_20db"
    assert result["noise"][0]["level"] == 20.0

    assert result["phone_rotation"][0]["axis"] == "x"
    assert result["phone_rotation"][0]["level"] == 15.0


def test_validate_rejects_empty_levels():
    config = {
        "degradations": {
            "noise": {
                "levels": [],
            }
        }
    }

    with pytest.raises(ValueError, match="non-empty levels list"):
        A3.validate_degradation_directories(config)


def test_validate_rejects_missing_dataset_directory(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        A3,
        "data_dir",
        lambda: tmp_path,
    )

    config = {
        "degradations": {
            "noise": {
                "levels": [
                    {
                        "name": "noise_20db",
                        "directory": "missing_dataset",
                        "snr_db": 20,
                    }
                ]
            }
        }
    }

    with pytest.raises(FileNotFoundError, match="noise_20db"):
        A3.validate_degradation_directories(config)


def test_validate_rejects_missing_manifest(
    tmp_path,
    monkeypatch,
):
    dataset_dir = tmp_path / "processed" / "uah_noise20"
    dataset_dir.mkdir(parents=True)

    monkeypatch.setattr(
        A3,
        "data_dir",
        lambda: tmp_path,
    )

    config = {
        "degradations": {
            "noise": {
                "levels": [
                    {
                        "name": "noise_20db",
                        "directory": "uah_noise20",
                        "snr_db": 20,
                    }
                ]
            }
        }
    }

    with pytest.raises(FileNotFoundError, match="Manifest not found"):
        A3.validate_degradation_directories(config)
