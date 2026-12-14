"""B3 camera-only baseline: vision stream through the leave-one-driver-out code and the script."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from driverisk.data import schema as S
from driverisk.data import splits as SP
from driverisk.data.datasets import WindowDataset
from driverisk.data.relative import RELATIVE_FEATURES, relative_vision
from driverisk.training import lodo as L
from driverisk.utils.paths import repo_root

CLASSES = [S.CLASS_TO_ID[c] for c in ("normal", "drowsy", "distracted")]
TINY = {"hidden": 4, "layers": 1, "dropout": 0.0, "epochs": 1, "patience": 1,
        "batch_size": 64, "lr": 1e-3, "weight_decay": 0.0}  # fmt: skip


def _script():
    path = repo_root() / "scripts" / "train_b3_dmd.py"
    spec = importlib.util.spec_from_file_location("train_b3_dmd", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def split_file(stub_dirs: list[Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    manifests = {"dmd/manifest.csv": pd.read_csv(stub_dirs[1] / "manifest.csv", dtype=str)}
    record = SP.build_split_record(
        manifests, seed=0, fractions={"train": 0.5, "val": 0.25, "test": 0.25},
        lodo_datasets=["dmd"],
    )  # fmt: skip
    path = tmp_path_factory.mktemp("splits") / "splits.json"
    path.write_text(SP.dump_split_record(record), encoding="utf-8")
    return path


def test_vision_windows_match_the_dataset(stub_dirs: list[Path], split_file: Path) -> None:
    fold = json.loads(split_file.read_text(encoding="utf-8"))["lodo"]["dmd"]["folds"][0]
    train, _, test = L.fold_windows([stub_dirs[1]], fold, "vision")
    assert test.stream == "vision" and test.x.shape[1:] == (S.WINDOW_STEPS, S.DV)
    ds = WindowDataset([stub_dirs[1]], "test", norm_stats=train.norm, drivers=[fold["test"]])
    x, nan, mask = L.window_tensors(test)
    for i in (0, len(ds) - 1):
        item = ds[i]
        np.testing.assert_allclose(x[i], item["x_v"], atol=1e-5)
        assert (nan[i] == item["nan_v"]).all() and (mask[i] == item["mask_v"]).all()
        assert test.y[i] == int(item["y_cls"])
    with pytest.raises(ValueError, match="stream"):
        L.stack_windows(ds, "audio")
    with pytest.raises(ValueError, match="motion operations only"):
        L.train_sensor_lstm(train, test, CLASSES, {**TINY, "augment": {"jitter_sigma": 0.1}}, 0)


def test_window_actions_pick_the_action_filling_the_window(tmp_path: Path) -> None:
    n = 4  # windows start at steps 0, 10, 20, 30; video at 10 fps so one frame = one step
    win = L.Windows(np.zeros((n, 50, S.DV)), np.ones((n, 50), bool), np.zeros(n),
                    np.array(["t1"] * n, dtype=object), None, "vision")  # fmt: skip
    name = "gA_1_s1_x_rgb_ann_distraction.json"
    (tmp_path / "t1_meta.json").write_text(
        json.dumps({"dmd": {"annotation": name, "video_fps": 10.0}}), encoding="utf-8"
    )

    def action(label: str, a: int, b: int) -> dict:
        return {"type": label, "frame_intervals": [{"frame_start": a, "frame_end": b}]}

    raw = tmp_path / "raw"
    raw.mkdir()
    doc = {"openlabel": {"actions": {
        "0": action("driver_actions/safe_drive", 0, 34),
        "1": action("driver_actions/radio", 55, 79),
        "2": action("gaze_on_road/looking_road", 0, 79),
    }}}  # fmt: skip
    (raw / name).write_text(json.dumps(doc), encoding="utf-8")
    script = _script()
    # safe_drive covers 35, 25, 15, 5 steps of the windows; radio 0, 5, 15, 25
    assert script.window_actions(win, tmp_path, raw).tolist() == [
        "safe_drive", "safe_drive", "", "radio",
    ]  # fmt: skip
    assert script.window_actions(win, tmp_path, tmp_path / "missing") is None


def test_script_end_to_end_on_stub(stub_dirs: list[Path], split_file: Path, tmp_path: Path) -> None:
    argv = ["--seeds", "0", "--folds", "0", "--epochs", "1", "--data-dir", str(stub_dirs[1]),
            "--splits", str(split_file), "--experiments-root", str(tmp_path)]  # fmt: skip
    script = _script()
    assert script.main(argv) == 0
    rows = list(csv.DictReader((tmp_path / "results.csv").open(encoding="utf-8")))
    assert rows[0]["name"] == "b3-dmd-lodo" and rows[0]["status"] == "ok"
    text = (tmp_path / "baselines" / "b3_dmd.md").read_text(encoding="utf-8")
    assert "always distracted" in text and "| distracted |" in text
    metrics = json.loads(next((tmp_path / "runs").glob("*/metrics.json")).read_text("utf-8"))
    assert "pred" not in metrics["folds"][0]
    assert script.main([*argv, "--splits", str(tmp_path / "none.json")]) == 2


def test_relative_vision_is_causal_and_removes_a_camera_offset() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, S.DV)).astype(np.float32)
    mask = np.ones(60, bool)
    mask[20:25] = False
    x[30, S.VISION_NAMES.index("ear_left")] = np.nan
    cols = [S.VISION_NAMES.index(n) for n in RELATIVE_FEATURES]
    rest = [i for i in range(S.DV) if i not in cols]
    out = relative_vision(x, mask)
    np.testing.assert_array_equal(out[:, rest], x[:, rest])
    np.testing.assert_array_equal(np.isnan(out), np.isnan(x))
    used = x[:11][:, cols]  # by hand at step 10: the median of steps 0..10
    np.testing.assert_allclose(out[10, cols], x[10, cols] - np.median(used, 0), atol=1e-6)
    np.testing.assert_array_equal(relative_vision(x[:40], mask[:40]), out[:40])  # no future
    shifted = x.copy()
    shifted[:, cols] += 15.0
    np.testing.assert_allclose(relative_vision(shifted, mask), out, atol=1e-4)
    hidden = x.copy()
    hidden[20:25] = 99.0  # values where the face is not available never enter the baseline
    np.testing.assert_allclose(relative_vision(hidden, mask)[25:], out[25:], atol=1e-6)


def test_relative_fold_normalizes_the_relative_features(
    stub_dirs: list[Path], split_file: Path
) -> None:
    fold = json.loads(split_file.read_text(encoding="utf-8"))["lodo"]["dmd"]["folds"][0]
    raw, _, _ = L.fold_windows([stub_dirs[1]], fold, "vision")
    rel, _, _ = L.fold_windows([stub_dirs[1]], fold, "vision", relative=True)
    i = S.VISION_NAMES.index("ear_mean")
    assert abs(rel.norm.mean_v[i]) < abs(raw.norm.mean_v[i])
    with pytest.raises(ValueError, match="vision stream only"):
        L.fold_windows([stub_dirs[0]], fold, "motion", relative=True)
