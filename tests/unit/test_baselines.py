"""Motion baselines B1 / B2 and the leave-one-driver-out runner (P2-B1), on synthetic data."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from driverisk.data import schema as S
from driverisk.data import splits as SP
from driverisk.data.datasets import WindowDataset
from driverisk.models.baselines import RuleBaseline, SensorLSTM, fit_rule_baseline, rule_features
from driverisk.training import lodo as L
from driverisk.utils.paths import repo_root

N, A, D = S.CLASS_TO_ID["normal"], S.CLASS_TO_ID["aggressive"], S.CLASS_TO_ID["drowsy"]
CLASSES = [N, A, D]
I_LONG, I_LAT = S.MOTION_NAMES.index("acc_long"), S.MOTION_NAMES.index("acc_lat")
I_DRIFT = S.MOTION_NAMES.index("lateral_drift_5s")


def _uah_keys(stub_dirs: list[Path]) -> list[str]:
    m = pd.read_csv(stub_dirs[0] / "manifest.csv", dtype=str)
    return sorted({S.driver_key("uah", d) for d in m["driver_id"]})


# --- WindowDataset driver selection ---
def test_driver_selection_overrides_the_split_column(stub_dirs: list[Path]) -> None:
    keys = _uah_keys(stub_dirs)
    ds = WindowDataset(stub_dirs, "train", drivers=keys[:2])
    assert {t.driver_key for t in ds.trips} == set(keys[:2])
    assert ds.fit_norm_stats().source == "train"
    with pytest.raises(ValueError, match="not in the manifests"):
        WindowDataset(stub_dirs, "train", drivers=["uah:d99"])


# --- B1 ---
def test_rule_features_ignore_unavailable_steps() -> None:
    x = np.zeros((2, 4, S.DM), np.float32)
    x[0, :, I_LONG] = [0.5, -3.0, 9.0, 0.1]  # 9.0 at a masked step must be ignored
    x[0, :, I_DRIFT] = [0.2, 0.4, 5.0, np.nan]
    x[1, :, I_DRIFT] = np.nan
    mask = np.array([[True, True, False, True], [False] * 4])
    f = rule_features(x, mask)
    assert f[0, 0] == pytest.approx(3.0) and f[0, 1] == pytest.approx(0.3)
    assert np.isnan(f[1]).all()  # nothing available: NaN, never a made-up 0


def test_rule_predicts_in_priority_order() -> None:
    rule = RuleBaseline(thr_aggressive=2.0, thr_drowsy=0.5)
    feats = np.array([[3.0, 0.9], [1.0, 0.9], [1.0, 0.1], [np.nan, np.nan]])
    assert rule.predict(feats).tolist() == [A, D, N, N]


def test_rule_fit_recovers_separable_thresholds() -> None:
    rng = np.random.default_rng(0)
    y = np.repeat([N, A, D], 200)
    acc = np.where(y == A, rng.uniform(4, 6, y.size), rng.uniform(0, 2, y.size))
    drift = np.where(y == D, rng.uniform(0.6, 1.0, y.size), rng.uniform(0.0, 0.3, y.size))
    rule, f1 = fit_rule_baseline(np.stack([acc, drift], 1), y, n_grid=25, classes=CLASSES)
    # The grid steps by 4% quantiles, so a threshold may sit just inside a cluster's edge:
    # near-perfect, not exactly perfect, on separable data.
    assert f1 > 0.97
    assert 1.9 <= rule.thr_aggressive <= 4.1 and 0.28 <= rule.thr_drowsy <= 0.62
    _, f1_fine = fit_rule_baseline(np.stack([acc, drift], 1), y, n_grid=97, classes=CLASSES)
    assert f1_fine >= f1
    with pytest.raises(ValueError, match="no labelled"):
        fit_rule_baseline(np.zeros((3, 2)), np.full(3, S.UNLABELED))


# --- B2 ---
def test_sensor_lstm_shapes_and_masked_steps_do_not_leak() -> None:
    torch.manual_seed(0)
    model = SensorLSTM(n_classes=3).eval()
    x = torch.randn(4, 50, S.DM)
    nan = torch.zeros(4, 50, S.DM, dtype=torch.bool)
    mask = torch.ones(4, 50, dtype=torch.bool)
    mask[:, 20:30] = False
    out = model(x, nan, mask)
    assert out.shape == (4, 3)
    x2 = x.clone()
    x2[:, 20:30] = 1e3  # values at unavailable steps
    assert torch.allclose(model(x2, nan, mask), out)


def test_evaluate_trip_accuracy_is_a_majority_vote() -> None:
    y = np.array([N, N, N, A, A, A])
    pred = np.array([N, N, A, N, N, A])
    trips = np.array(["t1"] * 3 + ["t2"] * 3, dtype=object)
    r = L.evaluate(y, pred, trips, CLASSES)
    assert r["trip_accuracy"] == pytest.approx(0.5)  # t1 right (2 of 3), t2 wrong (1 of 3)
    assert r["n_windows"] == 6 and r["n_trips"] == 2


# --- runner on the stub dataset ---
@pytest.fixture(scope="module")
def fold(stub_dirs: list[Path]) -> dict:
    return SP.lodo_folds(_uah_keys(stub_dirs))[0]


def test_fold_windows_use_training_statistics(stub_dirs: list[Path], fold: dict) -> None:
    train, val, test = L.fold_windows(stub_dirs, fold)
    assert len(train) and len(val) and len(test)
    assert val.norm is train.norm and test.norm is train.norm
    assert train.x_m.shape[1:] == (S.WINDOW_STEPS, S.DM)


def test_lstm_training_is_reproducible(stub_dirs: list[Path], fold: dict) -> None:
    train, val, _ = L.fold_windows(stub_dirs, fold)
    cfg = {"hidden": 8, "layers": 1, "dropout": 0.0, "epochs": 2, "patience": 2,
           "batch_size": 32, "lr": 1e-3, "weight_decay": 0.0}  # fmt: skip
    m1, h1 = L.train_sensor_lstm(train, val, CLASSES, cfg, seed=3)
    m2, h2 = L.train_sensor_lstm(train, val, CLASSES, cfg, seed=3)
    assert h1["train_loss"] == h2["train_loss"]
    for a, b in zip(m1.state_dict().values(), m2.state_dict().values(), strict=True):
        assert torch.equal(a, b)


def _script():
    spec = importlib.util.spec_from_file_location(
        "train_baselines_uah", repo_root() / "scripts" / "train_baselines_uah.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("model", ["b1", "b2"])
def test_script_end_to_end_on_stub(stub_dirs: list[Path], tmp_path: Path, model: str) -> None:
    manifests = {"uah/manifest.csv": pd.read_csv(stub_dirs[0] / "manifest.csv", dtype=str)}
    record = SP.build_split_record(
        manifests, seed=0, fractions={"train": 0.5, "val": 0.25, "test": 0.25},
        lodo_datasets=["uah"],
    )  # fmt: skip
    split = tmp_path / "splits.json"
    split.write_text(SP.dump_split_record(record), encoding="utf-8")
    root = tmp_path / "exp"
    argv = ["--model", model, "--seeds", "0", "1", "--data-dirs", str(stub_dirs[0]),
            "--splits", str(split), "--epochs", "1", "--experiments-root", str(root)]  # fmt: skip
    assert _script().main(argv) == 0
    rows = list(csv.DictReader((root / "results.csv").open(encoding="utf-8")))
    assert [r["status"] for r in rows] == ["ok", "ok"] and rows[0]["setting"] == "uah-lodo"
    assert 0.0 <= float(rows[0]["macro_f1"]) <= 1.0
    metrics = json.loads(next((root / "runs").glob("*_s0_*/metrics.json")).read_text("utf-8"))
    assert len(metrics["folds"]) == 3  # stub UAH has 3 drivers -> 3 folds
    text = (root / "baselines" / f"{model}_uah.md").read_text(encoding="utf-8")
    assert "Headline" in text and str(stub_dirs[0]) not in text
    if model == "b1":  # deterministic: both seeds identical
        assert rows[0]["macro_f1"] == rows[1]["macro_f1"]


def test_script_refuses_without_a_split_record(tmp_path: Path) -> None:
    argv = ["--model", "b1", "--splits", str(tmp_path / "missing.json")]
    assert _script().main(argv) == 2


# --- B2 regularization study ---
TINY = {"hidden": 8, "layers": 1, "dropout": 0.0, "epochs": 1, "patience": 1,
        "batch_size": 64, "lr": 1e-3, "weight_decay": 0.0}  # fmt: skip


def test_augment_config_is_motion_only_and_optional() -> None:
    assert L.augment_config(None) is None and L.augment_config({}) is None
    a = L.augment_config({"jitter_sigma": 0.1, "scale_range": [0.8, 1.2], "rotation_deg": 3})
    assert a.motion_jitter_sigma == 0.1 and a.motion_scale_range == (0.8, 1.2)
    assert a.vision_jitter_sigma == 0.0 and a.face_drop_prob == 0.0


def test_augmented_windows_change_only_valid_entries(stub_dirs: list[Path], fold: dict) -> None:
    train, _, _ = L.fold_windows(stub_dirs, fold)
    x, nan, mask = L.window_tensors(train)
    y = torch.zeros(len(x), dtype=torch.int64)
    cfg = L.augment_config({"jitter_sigma": 0.5, "scale_range": [0.5, 1.5], "rotation_deg": 10})
    ds = L._AugmentedWindows(x, nan, mask, y, train.norm, cfg, seed=0)
    changed = False
    for i in range(0, len(ds), max(1, len(ds) // 20)):
        ax, anan, amask, ay = ds[i]
        invalid = ~(mask[i][:, None] & ~nan[i])
        assert torch.equal(ax[invalid], x[i][invalid])  # unavailable / NaN entries untouched
        assert torch.equal(anan, nan[i]) and torch.equal(amask, mask[i]) and ay == y[i]
        changed |= not torch.equal(ax, x[i])
    assert changed
    off = L.augment_config({"jitter_sigma": 0.0, "scale_range": [1, 1], "rotation_deg": 0})
    same = L._AugmentedWindows(x, nan, mask, y, train.norm, off, seed=0)
    assert torch.equal(same[0][0], x[0])


def test_augmentation_and_label_smoothing_train(stub_dirs: list[Path], fold: dict) -> None:
    train, val, _ = L.fold_windows(stub_dirs, fold)
    cfg = {**TINY, "label_smoothing": 0.1, "augment": {"jitter_sigma": 0.05}}
    _, hist = L.train_sensor_lstm(train, val, CLASSES, cfg, seed=0)
    assert np.isfinite(hist["train_loss"]).all()


def test_nested_selection_scores_only_the_chosen_candidate(
    stub_dirs: list[Path], fold: dict
) -> None:
    train, val, test = L.fold_windows(stub_dirs, fold)
    cands = {"a": TINY, "b": dict(TINY), "c": {**TINY, "hidden": 4}}  # a and b are identical
    out = L.tune_and_test_fold(train, val, test, CLASSES, cands, seeds=[0, 1])
    assert set(out["val_scores"]) == {"a", "b", "c"}
    assert out["val_scores"]["a"] == out["val_scores"]["b"]
    best = max(out["val_scores"].values())
    assert out["val_scores"][out["chosen"]] == best
    assert out["chosen"] != "b"  # a tie goes to the earlier candidate
    assert set(out["per_seed"]) == {0, 1} and "macro_f1" in out["per_seed"][0]
    with pytest.raises(ValueError, match="no candidates"):
        L.tune_and_test_fold(train, val, test, CLASSES, {}, seeds=[0])


def test_interrupted_selection_resumes_to_the_same_result(
    stub_dirs: list[Path], fold: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train, val, test = L.fold_windows(stub_dirs, fold)
    cands = {"a": TINY, "b": {**TINY, "hidden": 4}}
    full = L.tune_and_test_fold(train, val, test, CLASSES, cands, seeds=[0, 1])
    real, calls = L.train_sensor_lstm, []

    def counted(*args):
        calls.append(args)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*args)

    monkeypatch.setattr(L, "train_sensor_lstm", counted)
    with pytest.raises(KeyboardInterrupt):
        L.tune_and_test_fold(train, val, test, CLASSES, cands, [0, 1], tmp_path / "f")
    resumed = L.tune_and_test_fold(train, val, test, CLASSES, cands, [0, 1], tmp_path / "f")
    assert len(calls) == 5  # 2 finished + 1 interrupted + only the 2 missing ones
    assert json.dumps(resumed, sort_keys=True) == json.dumps(full, sort_keys=True)


def _tune_script():
    spec = importlib.util.spec_from_file_location(
        "tune_b2_uah", repo_root() / "scripts" / "tune_b2_uah.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tune_script_end_to_end_on_stub(
    stub_dirs: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifests = {"uah/manifest.csv": pd.read_csv(stub_dirs[0] / "manifest.csv", dtype=str)}
    record = SP.build_split_record(
        manifests, seed=0, fractions={"train": 0.5, "val": 0.25, "test": 0.25},
        lodo_datasets=["uah"],
    )  # fmt: skip
    split = tmp_path / "splits.json"
    split.write_text(SP.dump_split_record(record), encoding="utf-8")
    root = tmp_path / "exp"
    argv = ["--seeds", "0", "--folds", "0", "--candidates", "base", "aug", "--data-dirs",
            str(stub_dirs[0]), "--splits", str(split), "--epochs", "1",
            "--experiments-root", str(root)]  # fmt: skip
    script = _tune_script()
    assert script.main(argv) == 0
    rows = list(csv.DictReader((root / "results.csv").open(encoding="utf-8")))
    assert rows[0]["name"] == "b2-tuned-uah-lodo" and rows[0]["status"] == "ok"
    text = (root / "baselines" / "b2_tuned_uah.md").read_text(encoding="utf-8")
    assert "`base`" in text and "`aug`" in text and "Rejected candidates" in text
    assert script.main([*argv[:6], "--candidates", "nope"]) == 2
    work = list((root / "runs").glob("b2_tuning_*"))
    assert len(work) == 1 and [p.name for p in work[0].iterdir()] == ["fold0.json"]

    def no_training(*_args):
        raise AssertionError("a finished fold was trained again")

    monkeypatch.setattr(L, "tune_and_test_fold", no_training)
    assert script.main(argv) == 0  # read back from fold0.json
    assert (root / "baselines" / "b2_tuned_uah.md").read_text(encoding="utf-8") == text
