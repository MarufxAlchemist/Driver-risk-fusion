"""Unit tests for B3 camera robustness evaluation and confidence-mean adjustment."""

from __future__ import annotations

import importlib.util
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from driverisk.data import normalize as N
from driverisk.data import schema as S
from driverisk.training import lodo as L
from driverisk.utils.paths import repo_root


def _script():
    path = repo_root() / "scripts" / "evaluate_b3_camera_robustness.py"
    spec = importlib.util.spec_from_file_location("evaluate_b3_camera_robustness", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_compute_train_face_conf_mean_uses_only_positive_clean_steps() -> None:
    ev = _script()
    conf_idx = S.VISION_NAMES.index("face_conf")
    x1 = np.zeros((4, S.DV), dtype=np.float32)
    x1[:, conf_idx] = [0.8, 0.0, 1.0, float("nan")]
    x2 = np.zeros((3, S.DV), dtype=np.float32)
    x2[:, conf_idx] = [0.6, 0.0, -0.1]

    mean = ev.compute_train_face_conf_mean([SimpleNamespace(x_v=x1), SimpleNamespace(x_v=x2)])
    assert mean == pytest.approx((0.8 + 1.0 + 0.6) / 3.0)

    x_zero = np.zeros((3, S.DV), dtype=np.float32)
    with pytest.raises(ValueError, match="No positive face_conf"):
        ev.compute_train_face_conf_mean([SimpleNamespace(x_v=x_zero)])


def test_adjust_face_conf_preserves_zeros_masks_and_originals() -> None:
    ev = _script()
    conf_idx = S.VISION_NAMES.index("face_conf")

    x = np.full((3, 5, S.DV), 0.25, dtype=np.float32)
    x[0, 0, conf_idx] = 0.0
    x[0, 1, conf_idx] = 0.45
    x[1, 2, conf_idx] = 0.90
    x[2, 4, conf_idx] = np.nan
    mask = np.array(
        [
            [False, False, True, True, True],
            [True, True, True, True, True],
            [True, True, True, True, False],
        ],
        dtype=bool,
    )
    y = np.array([0, 1, 2], dtype=np.int64)
    trip_id = np.array(["t1", "t1", "t2"], dtype=object)
    win = L.Windows(x, mask, y, trip_id, N.NormStats.identity(), "vision")

    x_orig = x.copy()
    mask_orig = mask.copy()

    adj = ev.adjust_face_conf(win, 0.95)

    # Original Windows arrays are untouched
    np.testing.assert_array_equal(win.x, x_orig)
    np.testing.assert_array_equal(win.mask, mask_orig)

    # Adjusted preserves zeros, NaNs, mask_v, labels, trip IDs, and all other features
    assert adj.x[0, 0, conf_idx] == 0.0
    assert adj.x[0, 1, conf_idx] == pytest.approx(0.95)
    assert adj.x[1, 2, conf_idx] == pytest.approx(0.95)
    assert np.isnan(adj.x[2, 4, conf_idx])
    other_cols = [i for i in range(S.DV) if i != conf_idx]
    np.testing.assert_array_equal(adj.x[:, :, other_cols], x_orig[:, :, other_cols])
    np.testing.assert_array_equal(adj.mask, mask_orig)
    np.testing.assert_array_equal(adj.y, y)
    np.testing.assert_array_equal(adj.trip_id, trip_id)


def test_checkpoint_fingerprint_deterministic_and_sensitive() -> None:
    ev = _script()
    cands_a = {"base": {"epochs": 60, "hidden": 64}, "small": {"epochs": 60, "hidden": 32}}
    cands_a_copy = {"small": {"hidden": 32, "epochs": 60}, "base": {"hidden": 64, "epochs": 60}}
    cands_smoke = {"base": {"epochs": 2, "hidden": 64}, "small": {"epochs": 2, "hidden": 32}}

    fp1 = ev.checkpoint_fingerprint(cands_a, 60, [0, 1, 2], [0, 1, 2], "abc123")
    fp2 = ev.checkpoint_fingerprint(cands_a_copy, 60, [0, 1, 2], [0, 1, 2], "abc123")
    fp_smoke = ev.checkpoint_fingerprint(cands_smoke, 2, [0, 1, 2], [0, 1, 2], "abc123")
    fp_epochs_only = ev.checkpoint_fingerprint(cands_a, 2, [0, 1, 2], [0, 1, 2], "abc123")
    fp_split = ev.checkpoint_fingerprint(cands_a, 60, [0, 1, 2], [0, 1, 2], "def456")

    assert fp1 == fp2
    assert fp_smoke != fp1
    assert fp_epochs_only != fp1
    assert fp_split != fp1


def test_face_visible_share_uses_raw_trip_steps() -> None:
    ev = _script()
    vis_idx = S.VISION_NAMES.index("face_visible")

    # 10 raw steps: first 2 are 0.0, remaining 8 are 1.0 -> raw mean = 0.80.
    # If computed over two overlapping 6-step windows [0..5] (4/6) and [4..9] (6/6),
    # window mean would be (4 + 6) / 12 = 0.8333 != 0.80.
    raw = np.zeros((10, S.DV), dtype=np.float32)
    raw[2:, vis_idx] = 1.0
    trips = [SimpleNamespace(x_v=raw)]

    assert ev.face_visible_share(trips) == pytest.approx(0.80)
    vis, n_steps = ev.face_visible_stats(trips)
    assert vis == pytest.approx(0.80)
    assert n_steps == 10


def test_evaluate_fold_conditions_reuses_same_selected_model(monkeypatch, tmp_path) -> None:
    ev = _script()
    n_win, t_steps = 4, 5
    x = np.full((n_win, t_steps, S.DV), 0.3, dtype=np.float32)
    x[:, :, S.VISION_NAMES.index("face_conf")] = 0.6
    x[:, :, S.VISION_NAMES.index("face_visible")] = 1.0
    mask = np.ones((n_win, t_steps), dtype=bool)
    y = np.array([0, 1, 2, 0], dtype=np.int64)
    trip_id = np.array(["t1", "t1", "t1", "t1"], dtype=object)
    clean_test = L.Windows(x, mask, y, trip_id, N.NormStats.identity(), "vision")
    train = L.Windows(x, mask, y, trip_id, N.NormStats.identity(), "vision")
    raw_clean = np.zeros((6, S.DV), dtype=np.float32)
    raw_clean[:, S.VISION_NAMES.index("face_visible")] = 1.0
    clean_trips = [SimpleNamespace(x_v=raw_clean)]

    def fake_load(cond_dir, fold, norm, ct):
        xc = ct.x.copy()
        xc[:, :, S.VISION_NAMES.index("face_conf")] = 0.4
        raw_deg = np.zeros((6, S.DV), dtype=np.float32)
        raw_deg[:3, S.VISION_NAMES.index("face_visible")] = 1.0
        return (
            L.Windows(xc, ct.mask.copy(), ct.y.copy(), ct.trip_id.copy(), norm, "vision"),
            [SimpleNamespace(x_v=raw_deg)],
        )

    monkeypatch.setattr(ev, "load_test_condition", fake_load)

    seen_models: list[int] = []

    def fake_test_result(model, hist, test_win, classes):
        seen_models.append(id(model))
        return {
            "n_windows": int(len(test_win)),
            "macro_f1": float(np.mean(test_win.x[:, :, S.VISION_NAMES.index("face_conf")])),
            "balanced_accuracy": 0.5,
        }

    monkeypatch.setattr(L, "_test_result", fake_test_result)

    sentinel_model = object()
    models = {0: (sentinel_model, {"best_val_macro_f1": 0.7})}
    out = ev.evaluate_fold_conditions(
        tmp_path,
        {"fold": 0, "test": "dmd:d01"},
        train,
        clean_test,
        clean_trips,
        models,
        [0, 1, 2],
        [0],
        train_face_conf_mean=0.92,
    )

    # 1 clean + 6 degraded * 2 (orig + adj) = 13 evaluations, all using sentinel_model
    assert len(seen_models) == 13
    assert all(mid == id(sentinel_model) for mid in seen_models)
    assert out["dmd"]["face_visible"] == pytest.approx(1.0)
    assert out["dmd_lowlight_mild"]["face_visible"] == pytest.approx(0.5)
    assert out["dmd_lowlight_mild"]["orig"][0]["macro_f1"] == pytest.approx(0.4)
    assert out["dmd_lowlight_mild"]["adj"][0]["macro_f1"] == pytest.approx(0.92)
