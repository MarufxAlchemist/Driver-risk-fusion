import importlib.util
from pathlib import Path

import numpy as np
import pytest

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
        {"seed": 0, "fold": 1, "condition": "clean", "fraction": None, "macro_f1": 0.6},
        {"seed": 0, "fold": 2, "condition": "clean", "fraction": None, "macro_f1": 0.8},
        {"seed": 1, "fold": 1, "condition": "clean", "fraction": None, "macro_f1": 0.7},
        {"seed": 1, "fold": 2, "condition": "clean", "fraction": None, "macro_f1": 0.9},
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


def test_tiny_end_to_end_run(monkeypatch):
    """Exercise experiment orchestration using artificial data."""

    fake_fold = {"fold": 1, "test": "D1"}

    monkeypatch.setattr(
        A3,
        "load_lodo_folds",
        lambda cfg: ([Path("fake_clean")], Path("fake_splits.json"), [fake_fold]),
    )

    monkeypatch.setattr(
        A3,
        "validate_degradation_directories",
        lambda cfg: {"noise": Path("fake_noise")},
    )

    def fake_run_one_fold(*args, **kwargs):
        return [
            {
                "seed": 0,
                "fold": 1,
                "condition": "clean",
                "fraction": None,
                "macro_f1": 0.7,
            },
            {
                "seed": 0,
                "fold": 1,
                "condition": "noise",
                "fraction": None,
                "macro_f1": 0.65,
            },
        ]

    monkeypatch.setattr(A3, "run_one_fold", fake_run_one_fold)

    robustness_cfg = {
        "training": {"seeds": [0]},
    }

    baseline_cfg = {
        "classes": ["normal"],
    }

    monkeypatch.setattr(
        A3.S,
        "CLASS_TO_ID",
        {"normal": 0},
    )

    rows = A3.run_experiment(robustness_cfg, baseline_cfg)

    assert len(rows) == 2
    assert rows[0]["condition"] == "clean"
    assert rows[1]["condition"] == "noise"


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
