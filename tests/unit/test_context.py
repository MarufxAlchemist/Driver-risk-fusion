"""B2 context study: causal averaging, equal decision times, selection, resume."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from driverisk.data import schema as S
from driverisk.data import splits as SP
from driverisk.training import context as C
from driverisk.training import lodo as L
from driverisk.utils.paths import repo_root

CLASSES = [S.CLASS_TO_ID[c] for c in ("normal", "aggressive", "drowsy")]
TINY = {"hidden": 4, "layers": 1, "dropout": 0.0, "epochs": 1, "patience": 1,
        "batch_size": 64, "lr": 1e-3, "weight_decay": 0.0}  # fmt: skip


def test_smoothing_is_causal_and_stays_inside_a_trip() -> None:
    p = np.random.default_rng(0).random((12, 3))
    trip = np.array(["a"] * 7 + ["b"] * 5, dtype=object)
    out = C.smooth_causal(p, trip, 3)
    np.testing.assert_allclose(out[5], p[3:6].mean(0))
    np.testing.assert_allclose(out[1], p[:2].mean(0))  # fewer rows at the start
    np.testing.assert_allclose(out[7], p[7])  # trip b does not see trip a
    np.testing.assert_allclose(C.smooth_causal(p, trip, 1), p)
    changed = p.copy()
    changed[6] = 9.0  # the future of rows 0..5
    np.testing.assert_allclose(C.smooth_causal(changed, trip, 3)[:6], out[:6])
    with pytest.raises(ValueError, match="at least 1"):
        C.smooth_causal(p, trip, 0)


@pytest.fixture(scope="module")
def split_file(stub_dirs: list[Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    manifests = {"uah/manifest.csv": pd.read_csv(stub_dirs[0] / "manifest.csv", dtype=str)}
    record = SP.build_split_record(
        manifests, seed=0, fractions={"train": 0.5, "val": 0.25, "test": 0.25},
        lodo_datasets=["uah"],
    )  # fmt: skip
    path = tmp_path_factory.mktemp("splits") / "splits.json"
    path.write_text(SP.dump_split_record(record), encoding="utf-8")
    return path


def test_every_window_length_is_judged_at_the_same_times(stub_dirs: list[Path]) -> None:
    keys = [f"uah:{d}" for d in sorted(set(
        pd.read_csv(stub_dirs[0] / "manifest.csv", dtype=str)["driver_id"]))]  # fmt: skip
    fold = {"fold": 0, "test": keys[0], "val": keys[1], "train": keys[2:]}
    seen = []
    for w in (5, 10):
        test = C.fold_windows_of([stub_dirs[0]], fold, w)[2]
        assert test.x.shape[1] == w * S.STEP_HZ
        t = C.decision_times(test)
        assert t.min() == pytest.approx(w)
        keep = t >= 12 - 1e-6
        seen.append(list(zip(test.trip_id[keep], t[keep].round(3), strict=True)))
    assert seen[0] == seen[1] and len(seen[0]) > 0

    args = ([stub_dirs[0]], fold, CLASSES, TINY)
    out = C.context_fold(*args, [(5, 1), (5, 4), (10, 1)], (5, 1), 12, [0, 1])
    best = max(out["val_f1"], key=lambda k: out["val_f1"][k])
    assert out["val_f1"]["{}+{}".format(*out["chosen"])] == out["val_f1"][best]
    n = {out[w][s]["n_windows"] for w in ("test_chosen", "test_reference") for s in (0, 1)}
    assert 0 < min(n) and max(n) <= len(seen[0])  # stub trips also have unlabelled windows
    with pytest.raises(ValueError, match="history"):
        C.context_fold(*args, [(5, 1), (10, 5)], (5, 1), 12, [0])
    with pytest.raises(ValueError, match="reference"):
        C.context_fold(*args, [(5, 4)], (5, 1), 12, [0])


def test_script_runs_and_resumes_on_stub(
    stub_dirs: list[Path], split_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = importlib.util.spec_from_file_location(
        "tune_b2_context_uah", repo_root() / "scripts" / "tune_b2_context_uah.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    real = script.load_config

    def short(name: str) -> dict:  # stub trips are short
        cfg = real(name)
        cfg["b2_context"] = {"history_s": 12, "reference": [5, 1],
                             "candidates": [[5, 1], [5, 5], [10, 1]]}  # fmt: skip
        return cfg

    monkeypatch.setattr(script, "load_config", short)
    argv = ["--seeds", "0", "--folds", "0", "--epochs", "1", "--data-dirs", str(stub_dirs[0]),
            "--splits", str(split_file), "--experiments-root", str(tmp_path)]  # fmt: skip
    assert script.main(argv) == 0
    rows = list(csv.DictReader((tmp_path / "results.csv").open(encoding="utf-8")))
    assert rows[0]["name"] == "b2-context-uah-lodo" and rows[0]["status"] == "ok"
    text = (tmp_path / "baselines" / "b2_context_uah.md").read_text(encoding="utf-8")
    assert "`10+1`" in text and "Validation macro-F1" in text

    def no_training(*_args):
        raise AssertionError("a finished fold was trained again")

    monkeypatch.setattr(L, "train_sensor_lstm", no_training)
    assert script.main(argv) == 0
    assert (tmp_path / "baselines" / "b2_context_uah.md").read_text(encoding="utf-8") == text
