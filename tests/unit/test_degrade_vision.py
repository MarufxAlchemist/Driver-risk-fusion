"""Unit tests for camera / landmark degradation helpers (P3-A2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from driverisk.data import dmd as D
from driverisk.data import dmd_trips as T
from driverisk.data import schema as S
from driverisk.data.validate import validate_trip_frame
from driverisk.evaluation.degrade_vision import (
    apply_low_light,
    degrade_vision_confidence,
    jitter_landmarks,
    occlude_landmarks,
)
from driverisk.features import vision as V


def _synthetic_landmarks(n_frames: int = 100, n_points: int = 478) -> np.ndarray:
    lm = np.full((n_frames, n_points, 3), 0.5, dtype=np.float64)
    lm[:, :, 2] = 0.0
    return lm


def _synthetic_matrices(n_frames: int = 100) -> np.ndarray:
    return np.repeat(np.eye(4, dtype=np.float64)[None], n_frames, axis=0)


def test_occlusion_level_zero_leaves_data_unchanged() -> None:
    lm = _synthetic_landmarks(40)
    mats = _synthetic_matrices(40)
    lm_out, mats_out = occlude_landmarks(lm, mats, fraction=0.0, seed=7)
    np.testing.assert_array_equal(lm_out, lm)
    np.testing.assert_array_equal(mats_out, mats)
    assert lm_out is not lm and mats_out is not mats


def test_occlusion_random_and_contiguous_and_reproducible() -> None:
    lm = _synthetic_landmarks(100)
    mats = _synthetic_matrices(100)
    orig_lm, orig_mats = lm.copy(), mats.copy()

    a_lm, a_m = occlude_landmarks(lm, mats, fraction=0.2, seed=42, contiguous=False)
    b_lm, b_m = occlude_landmarks(lm, mats, fraction=0.2, seed=42, contiguous=False)
    np.testing.assert_array_equal(a_lm, b_lm)
    np.testing.assert_array_equal(a_m, b_m)
    np.testing.assert_array_equal(lm, orig_lm)
    np.testing.assert_array_equal(mats, orig_mats)
    missing = np.isnan(a_lm).all(axis=(1, 2))
    assert missing.sum() == 20
    np.testing.assert_array_equal(missing, np.isnan(a_m).all(axis=(1, 2)))

    c_lm, _ = occlude_landmarks(lm, fraction=0.2, seed=42, contiguous=True)
    idx = np.flatnonzero(np.isnan(c_lm).all(axis=(1, 2)))
    assert len(idx) == 20 and np.all(np.diff(idx) == 1)


def test_jitter_preserves_nans_and_input_and_is_reproducible() -> None:
    lm = _synthetic_landmarks(50)
    lm[5] = np.nan
    orig = lm.copy()

    zero = jitter_landmarks(lm, sigma=0.0, seed=1)
    np.testing.assert_array_equal(zero, lm)
    assert zero is not lm

    j1 = jitter_landmarks(lm, sigma=0.005, seed=12)
    j2 = jitter_landmarks(lm, sigma=0.005, seed=12)
    np.testing.assert_array_equal(j1, j2)
    np.testing.assert_array_equal(lm, orig)
    assert np.isnan(j1[5]).all()
    assert not np.array_equal(j1[0], lm[0])


def test_low_light_and_confidence_scaling_recomputes_mask() -> None:
    lm = _synthetic_landmarks(50)
    mats = _synthetic_matrices(50)
    orig_lm = lm.copy()

    ll_lm, ll_mats, scale = apply_low_light(lm, mats, drop_fraction=0.1, conf_scale=0.4, seed=5)
    assert scale == 0.4
    np.testing.assert_array_equal(lm, orig_lm)
    assert np.isnan(ll_lm).all(axis=(1, 2)).sum() == 5
    assert ll_mats is not None and np.isnan(ll_mats).all(axis=(1, 2)).sum() == 5

    # Level zero identity
    z_lm, z_m, z_scale = apply_low_light(lm, mats, drop_fraction=0.0, conf_scale=1.0)
    np.testing.assert_array_equal(z_lm, lm)
    np.testing.assert_array_equal(z_m, mats)
    assert z_scale == 1.0

    # Confidence scaling on extracted DataFrame
    df = pd.DataFrame(
        {
            S.VISION_PREFIX + "face_visible": np.array([1.0, 1.0, 0.0], dtype=np.float32),
            S.VISION_PREFIX + "face_conf": np.array([1.0, 0.6, 0.0], dtype=np.float32),
            S.COL_MASK_V: np.array([True, True, False], dtype=bool),
        }
    )
    orig_df = df.copy()
    unchanged = degrade_vision_confidence(df, conf_scale=1.0)
    pd.testing.assert_frame_equal(unchanged, df)

    degraded = degrade_vision_confidence(df, conf_scale=0.5)
    pd.testing.assert_frame_equal(df, orig_df)
    # 1.0 * 0.5 = 0.5 -> mask True; 0.6 * 0.5 = 0.3 < 0.5 -> mask False; invisible stays 0.0
    np.testing.assert_allclose(
        degraded[S.VISION_PREFIX + "face_conf"].to_numpy(), [0.5, 0.3, 0.0], atol=1e-6
    )
    assert degraded[S.COL_MASK_V].tolist() == [True, False, False]


def test_invalid_inputs_raise_value_error() -> None:
    lm = _synthetic_landmarks(10)
    with pytest.raises(ValueError):
        occlude_landmarks(np.zeros((10, 3)))
    with pytest.raises(ValueError):
        occlude_landmarks(lm, np.zeros((5, 4, 4)))
    with pytest.raises(ValueError):
        occlude_landmarks(lm, fraction=1.2)
    with pytest.raises(ValueError):
        jitter_landmarks(lm, sigma=-0.01)
    with pytest.raises(ValueError):
        apply_low_light(lm, conf_scale=1.5)
    with pytest.raises(ValueError):
        degrade_vision_confidence(pd.DataFrame(), conf_scale=-0.1)


def test_build_dmd_trip_clean_unchanged_and_degraded_validates(tmp_path) -> None:
    ann_path = tmp_path / "gA_1_s5_2019-03-14T14;26;17+01;00_rgb_ann_drowsiness.json"
    ann = {
        "openlabel": {
            "frame_intervals": [{"frame_start": 0, "frame_end": 59}],
            "actions": {
                "a1": {
                    "type": "eyes_state/open",
                    "frame_intervals": [{"frame_start": 0, "frame_end": 59}],
                }
            },
        }
    }
    session = T.SessionInfo(
        stem="gA_1_s5_2019-03-14T14;26;17+01;00",
        group="gA",
        subject=1,
        session=5,
        date="20190314",
        annotation=ann_path,
        video=None,
        annotation_type="drowsiness",
    )
    t = np.arange(60) / 30.0
    lm = _synthetic_landmarks(60)
    # Place valid eye/mouth points so EAR ~ 0.30 and MAR ~ 0.20
    for eye, x0 in ((V.RIGHT_EYE, 0.40), (V.LEFT_EYE, 0.54)):
        p1, t1, t2, p4, b2, b1 = eye
        lm[:, p1, :2], lm[:, p4, :2] = (x0, 0.45), (x0 + 0.06, 0.45)
        lm[:, t1, :2], lm[:, t2, :2] = (x0 + 0.02, 0.441), (x0 + 0.04, 0.441)
        lm[:, b1, :2], lm[:, b2, :2] = (x0 + 0.02, 0.459), (x0 + 0.04, 0.459)
    lm[:, V.MOUTH[0], :2] = (0.50, 0.64)
    lm[:, V.MOUTH[1], :2] = (0.50, 0.66)
    lm[:, V.MOUTH[2], :2] = (0.45, 0.65)
    lm[:, V.MOUTH[3], :2] = (0.55, 0.65)
    mats = _synthetic_matrices(60)
    label_map = D.load_label_map()

    clean = T.build_dmd_trip(
        session, t, lm, mats, (1280, 720), 30.0, ann, label_map, "dmd_d01_20190314_01", "d01"
    )
    clean_none = T.build_dmd_trip(
        session,
        t,
        lm,
        mats,
        (1280, 720),
        30.0,
        ann,
        label_map,
        "dmd_d01_20190314_01",
        "d01",
        degradation=None,
    )
    pd.testing.assert_frame_equal(clean.frame, clean_none.frame)
    assert "vision_degradation" not in clean.meta

    deg = T.build_dmd_trip(
        session,
        t,
        lm,
        mats,
        (1280, 720),
        30.0,
        ann,
        label_map,
        "dmd_d01_20190314_01",
        "d01",
        degradation={"low_light_drop": 0.5, "low_light_conf_scale": 0.4, "seed": 3},
    )
    assert validate_trip_frame(deg.frame, deg.meta) == []
    assert deg.meta["vision_degradation"]["low_light_conf_scale"] == 0.4
    assert deg.frame["v_face_visible"].mean() < clean.frame["v_face_visible"].mean()
    assert not deg.frame[S.COL_MASK_V].any()


def test_combined_occlusion_and_low_light_use_independent_streams() -> None:
    lm = _synthetic_landmarks(200)
    mats = _synthetic_matrices(200)

    lm_occ, _, _ = T._degrade_landmarks(
        lm, mats, {"occlusion_fraction": 0.5, "seed": 7}, session_stem="gA_1_s5"
    )
    lm_ll, _, _ = T._degrade_landmarks(
        lm, mats, {"low_light_drop": 0.5, "seed": 7}, session_stem="gA_1_s5"
    )
    lm_both, _, _ = T._degrade_landmarks(
        lm,
        mats,
        {"occlusion_fraction": 0.5, "low_light_drop": 0.5, "seed": 7},
        session_stem="gA_1_s5",
    )

    drop_occ = np.isnan(lm_occ[:, 0, 0])
    drop_ll = np.isnan(lm_ll[:, 0, 0])
    drop_both = np.isnan(lm_both[:, 0, 0])

    assert drop_occ.sum() == 100 and drop_ll.sum() == 100
    # Independent streams remove additional frames (~75% total) rather than duplicating drops.
    assert 100 < drop_both.sum() < 200
    assert not np.array_equal(drop_both, drop_occ)
    assert not np.array_equal(drop_both, drop_ll)


def test_session_specific_seeds_differ_and_are_deterministic() -> None:
    s_a1 = T.session_degradation_seed(42, "gA_1_s5_2019-03-14T14;26;17+01;00")
    s_a2 = T.session_degradation_seed(42, "gA_1_s5_2019-03-14T14;26;17+01;00")
    s_b = T.session_degradation_seed(42, "gA_5_s5_2019-03-13T09;06;49+01;00")
    assert s_a1 == s_a2 and s_a1 != s_b

    lm = _synthetic_landmarks(100)
    lm_1, _, _ = T._degrade_landmarks(
        lm, None, {"occlusion_fraction": 0.2, "seed": 42}, session_stem="s1"
    )
    lm_2, _, _ = T._degrade_landmarks(
        lm, None, {"occlusion_fraction": 0.2, "seed": 42}, session_stem="s2"
    )
    assert not np.array_equal(np.isnan(lm_1[:, 0, 0]), np.isnan(lm_2[:, 0, 0]))
