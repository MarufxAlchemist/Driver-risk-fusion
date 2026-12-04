"""Stage 1 LSTM autoencoder (P2-B2): masking of the error, training rules, runner on stub data."""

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
from driverisk.models.lstm_autoencoder import LSTMAutoencoder, masked_mse, window_errors
from driverisk.training import autoencoder as AE
from driverisk.training import lodo as L
from driverisk.utils.paths import repo_root

N, A, D = S.CLASS_TO_ID["normal"], S.CLASS_TO_ID["aggressive"], S.CLASS_TO_ID["drowsy"]
CFG = {"hidden": 8, "latent": 4, "epochs": 2, "patience": 2, "batch_size": 64,
       "lr": 1e-3, "weight_decay": 0.0}  # fmt: skip


def test_reconstruction_has_the_input_shape() -> None:
    model = LSTMAutoencoder(hidden=8, latent=4)
    x = torch.randn(3, S.WINDOW_STEPS, S.DM)
    nan = torch.zeros_like(x, dtype=torch.bool)
    mask = torch.ones(3, S.WINDOW_STEPS, dtype=torch.bool)
    assert model(x, nan, mask).shape == x.shape


def test_error_counts_only_valid_entries() -> None:
    x = torch.zeros(2, 3, S.DM)
    recon = torch.ones(2, 3, S.DM)
    nan = torch.zeros_like(x, dtype=torch.bool)
    nan[0, :, 0] = True  # feature 0 missing in window 0
    recon[0, :, 0] = 100.0  # a huge error there must not count
    mask = torch.ones(2, 3, dtype=torch.bool)
    mask[1] = False  # window 1 has no available step at all
    e = window_errors(recon, x, nan, mask)
    assert e[0].item() == pytest.approx(1.0) and torch.isnan(e[1])
    # batch loss: only window 0's 3 x 13 valid entries, each squared error 1
    assert masked_mse(recon, x, nan, mask).item() == pytest.approx(1.0)


def test_aurocs_use_only_the_compared_classes() -> None:
    y = np.array([N, N, A, A, D, D, S.UNLABELED])
    score = np.array([0.1, 0.2, 0.9, 0.8, 0.15, 0.3, 99.0])
    r = AE.aurocs(score, y)
    assert r["aggressive"] == 1.0
    assert r["drowsy"] == pytest.approx(0.75)  # drowsy 0.15 beats normal 0.1 only; 0.3 beats both
    assert r["abnormal"] == pytest.approx((4 + 3) / 8)


@pytest.fixture(scope="module")
def fold_data(stub_dirs: list[Path]):
    keys = sorted({S.driver_key("uah", d) for d in
                   pd.read_csv(stub_dirs[0] / "manifest.csv", dtype=str)["driver_id"]})  # fmt: skip
    return L.fold_windows(stub_dirs, SP.lodo_folds(keys)[0])


def test_training_sees_only_normal_windows_and_is_reproducible(fold_data) -> None:
    train, val, _ = fold_data
    m1, h1 = AE.train_autoencoder(train, val, CFG, seed=5)
    m2, h2 = AE.train_autoencoder(train, val, CFG, seed=5)
    assert h1["n_train"] == int((train.y == N).sum()) < len(train)
    assert h1["val_loss"] == h2["val_loss"]
    for a, b in zip(m1.state_dict().values(), m2.state_dict().values(), strict=True):
        assert torch.equal(a, b)


def test_training_refuses_without_normal_windows(fold_data) -> None:
    train, val, _ = fold_data
    no_normal = AE._subset(train, train.y != N)
    with pytest.raises(ValueError, match="normal windows"):
        AE.train_autoencoder(no_normal, val, CFG, seed=0)


def test_fold_result_has_aurocs_and_references(fold_data) -> None:
    train, val, test = fold_data
    r = AE.run_ae_fold(train, val, test, CFG, seed=0)
    assert set(r["test_ae"]) == {"aggressive", "drowsy", "abnormal"}
    assert set(r["test_reference"]) == {"max_abs_acc", "mean_speed_var"}
    for v in r["test_ae"].values():
        assert np.isnan(v) or 0.0 <= v <= 1.0


def _script():
    spec = importlib.util.spec_from_file_location(
        "train_lstm_ae_uah", repo_root() / "scripts" / "train_lstm_ae_uah.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_end_to_end_on_stub(stub_dirs: list[Path], tmp_path: Path) -> None:
    manifests = {"uah/manifest.csv": pd.read_csv(stub_dirs[0] / "manifest.csv", dtype=str)}
    record = SP.build_split_record(
        manifests, seed=0, fractions={"train": 0.5, "val": 0.25, "test": 0.25},
        lodo_datasets=["uah"],
    )  # fmt: skip
    split = tmp_path / "splits.json"
    split.write_text(SP.dump_split_record(record), encoding="utf-8")
    root = tmp_path / "exp"
    argv = ["--seeds", "0", "--data-dirs", str(stub_dirs[0]), "--splits", str(split),
            "--epochs", "1", "--experiments-root", str(root)]  # fmt: skip
    assert _script().main(argv) == 0
    rows = list(csv.DictReader((root / "results.csv").open(encoding="utf-8")))
    assert [r["status"] for r in rows] == ["ok"] and rows[0]["name"] == "ae-uah-lodo"
    metrics = json.loads(next((root / "runs").glob("*/metrics.json")).read_text("utf-8"))
    assert len(metrics["folds"]) == 3 and "test_auroc_aggressive" in metrics
    text = (root / "baselines" / "ae_uah.md").read_text(encoding="utf-8")
    assert "Headline" in text and str(stub_dirs[0]) not in text
    assert _script().main(["--splits", str(tmp_path / "missing.json")]) == 2
