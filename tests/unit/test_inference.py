"""Unit tests for the real-time inference / replay engine (P3-D1)."""

from __future__ import annotations

import asyncio
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import TypeAdapter

from driverisk.data import schema as S
from driverisk.data.normalize import NormStats
from driverisk.data.validate import validate_trip_frame
from driverisk.inference import (
    CheckpointPredictor,
    Prediction,
    ReplayConfig,
    ReplayEngine,
    StubPredictor,
    WindowInput,
    compute_risky_segments,
    iter_windows,
    load_predictor,
    load_trip_frame,
)
from driverisk.serving import schemas as M

_WS_ADAPTER = TypeAdapter(M.WsMessage)
_FIXED_TS = datetime(2026, 12, 27, 10, 0, 0, tzinfo=UTC)


def _make_fixture_trip(n_steps: int = 160) -> pd.DataFrame:
    """Build a small contract-valid trip with drowsy, aggressive, and dropout stretches.

    Layout (10 Hz, 16 s default = 12 windows of 50 steps, stride 10):
      - [0, 50)   normal driving (both modalities available)
      - [50, 90)  drowsy (eyes closed, high perclos_60s)
      - [90, 110) camera missing (mask_v = False) + harsh braking (acc_long = -6.0)
      - [110, 160) camera recovered; normal driving
    """
    cols: dict[str, np.ndarray] = {
        S.COL_T: (np.arange(n_steps) * S.STEP_S).astype(np.float32),
    }
    for name in S.VISION_NAMES:
        cols[S.VISION_PREFIX + name] = np.zeros(n_steps, dtype=np.float32)
    for name in S.MOTION_NAMES:
        cols[S.MOTION_PREFIX + name] = np.zeros(n_steps, dtype=np.float32)

    cols["v_ear_left"][:] = 0.30
    cols["v_ear_right"][:] = 0.30
    cols["v_ear_mean"][:] = 0.30
    cols["v_mar"][:] = 0.10
    cols["v_face_conf"][:] = 0.95
    cols["v_face_visible"][:] = 1.0
    cols["m_speed"][:] = 15.0
    cols["m_gps_valid"][:] = 1.0

    # Drowsy stretch
    cols["v_ear_left"][50:90] = 0.08
    cols["v_ear_right"][50:90] = 0.08
    cols["v_ear_mean"][50:90] = 0.08
    cols["v_eye_closed"][50:90] = 1.0
    cols["v_perclos_30s"][50:90] = 0.8
    cols["v_perclos_60s"][50:90] = 0.8

    # Camera dropout + harsh brake
    for name in S.VISION_NAMES:
        if name not in ("face_visible", "face_conf"):
            cols[S.VISION_PREFIX + name][90:110] = np.nan
    cols["v_face_visible"][90:110] = 0.0
    cols["v_face_conf"][90:110] = 0.0
    cols["m_acc_long"][90:110] = -6.0

    mask_v = np.ones(n_steps, dtype=bool)
    mask_v[90:110] = False
    mask_m = np.ones(n_steps, dtype=bool)

    cols[S.COL_MASK_V] = mask_v
    cols[S.COL_MASK_M] = mask_m
    cols[S.COL_Y_CLS] = np.zeros(n_steps, dtype=np.int8)
    cols[S.COL_Y_CLS][50:90] = S.CLASS_TO_ID["drowsy"]
    cols[S.COL_Y_CLS][90:110] = S.CLASS_TO_ID["aggressive"]

    df = pd.DataFrame(cols)
    df[S.COL_CONTRACT] = S.CONTRACT_VERSION
    return df


def _write_fixture_parquet(tmp_path: Path, name: str = "own_d01_20261227_01.parquet") -> Path:
    df = _make_fixture_trip()
    assert validate_trip_frame(df) == []
    path = tmp_path / name
    df.to_parquet(path, index=False)
    return path


def test_replay_parquet_end_to_end_contract_valid(tmp_path: Path) -> None:
    parquet_path = _write_fixture_parquet(tmp_path)
    sleeps: list[float] = []
    engine = ReplayEngine(
        predictor=StubPredictor(),
        config=ReplayConfig(speed=5.0, driver_id="drv_test"),
    )

    result = engine.run(parquet_path, sleep_fn=sleeps.append, now_fn=lambda: _FIXED_TS)

    assert result.trip_id == "own_d01_20261227_01"
    assert result.n_windows == 12
    assert result.duration_s == pytest.approx(15.9, abs=1e-4)
    assert len(result.alerts) >= 1
    assert any(a.type == "drowsy" for a in result.alerts)
    assert any(a.type == "aggressive" for a in result.alerts)
    assert result.messages[-1] == M.TripEndedMessage(trip_id="own_d01_20261227_01")

    # Every message and alert round-trips cleanly through Pydantic JSON validation.
    for msg in result.messages:
        parsed = _WS_ADAPTER.validate_json(msg.model_dump_json())
        assert parsed == msg
    for alert in result.alerts:
        parsed_alert = M.Alert.model_validate_json(alert.model_dump_json())
        assert parsed_alert == alert
        assert parsed_alert.driver_id == "drv_test"
        assert parsed_alert.kind == "detected"
        assert parsed_alert.horizon_s == 0
        assert parsed_alert.ts == _FIXED_TS
    for seg in result.risky_segments:
        assert M.RiskySegment.model_validate(seg.model_dump()) == seg

    # First window emits immediately; subsequent 11 windows sleep stride/speed = 1.0/5.0 = 0.2 s.
    assert len(sleeps) == 11
    assert all(s == pytest.approx(0.2, abs=1e-3) for s in sleeps)


def test_replay_alerts_iterator_and_infinite_speed(tmp_path: Path) -> None:
    parquet_path = _write_fixture_parquet(tmp_path)
    sleeps: list[float] = []
    engine = ReplayEngine(predictor=StubPredictor(), config=ReplayConfig(speed=math.inf))

    alerts = list(engine.replay_alerts(parquet_path, sleep_fn=sleeps.append))

    assert sleeps == []
    assert alerts
    assert all(isinstance(a, M.Alert) for a in alerts)
    ids = [a.alert_id for a in alerts]
    assert ids == sorted(set(ids))


def test_replay_emits_degraded_and_recovered_messages() -> None:
    df = _make_fixture_trip(n_steps=200)
    # Force a full 5 s camera blackout so at least one window has mask_v all False.
    for name in S.VISION_NAMES:
        if name not in ("face_visible", "face_conf"):
            df.loc[60:119, S.VISION_PREFIX + name] = np.nan
    df.loc[60:119, "v_face_visible"] = 0.0
    df.loc[60:119, "v_face_conf"] = 0.0
    df.loc[60:119, S.COL_MASK_V] = False

    engine = ReplayEngine(predictor=StubPredictor(), config=ReplayConfig(speed=math.inf))
    messages = list(engine.replay(df, sleep_fn=lambda _: None))
    degraded = [m for m in messages if isinstance(m, M.DegradedMessage)]
    recovered = [m for m in messages if isinstance(m, M.RecoveredMessage)]

    assert [m.modality for m in degraded] == ["camera"]
    assert [m.modality for m in recovered] == ["camera"]
    assert degraded[0].t < recovered[0].t

    # Alerts emitted during the camera blackout must report degraded=True and motion only.
    blackout_alerts = [
        m.alert
        for m in messages
        if isinstance(m, M.AlertMessage) and degraded[0].t <= m.alert.t < recovered[0].t
    ]
    assert all(a.degraded and a.modalities_used == ["motion"] for a in blackout_alerts)


def test_replay_skips_alert_when_both_modalities_missing() -> None:
    df = _make_fixture_trip(n_steps=60)
    df[S.COL_MASK_V] = False
    df[S.COL_MASK_M] = False

    class _AlwaysHighPredictor:
        model_version = "always-high"

        def predict(self, window: WindowInput) -> Prediction:
            return Prediction(
                probs=np.array([0.0, 0.9, 0.05, 0.05], dtype=np.float32),
                risk_score=1.0,
                modality_weights={"camera": 0.0, "motion": 0.0},
                model_version=self.model_version,
                source="stub",
            )

    engine = ReplayEngine(predictor=_AlwaysHighPredictor(), config=ReplayConfig(speed=math.inf))
    result = engine.run(df, sleep_fn=lambda _: None)

    assert result.alerts == []
    degraded_mods = {m.modality for m in result.messages if isinstance(m, M.DegradedMessage)}
    assert degraded_mods == {"camera", "motion"}


def test_replay_async_matches_sync(tmp_path: Path) -> None:
    parquet_path = _write_fixture_parquet(tmp_path)
    engine = ReplayEngine(predictor=StubPredictor(), config=ReplayConfig(speed=math.inf))

    sync_msgs = list(engine.replay(parquet_path, sleep_fn=lambda _: None, now_fn=lambda: _FIXED_TS))

    async def _collect() -> list[M.WsMessage]:
        return [m async for m in engine.replay_async(parquet_path, now_fn=lambda: _FIXED_TS)]

    async_msgs = asyncio.run(_collect())
    assert async_msgs == sync_msgs


def test_stub_predictor_ignores_masked_values() -> None:
    df = _make_fixture_trip(n_steps=50)
    window_a = next(iter_windows(df))
    x_v_bad = window_a.x_v.copy()
    x_m_bad = window_a.x_m.copy()
    mask_v = np.zeros_like(window_a.mask_v)
    mask_m = window_a.mask_m.copy()
    x_v_bad[:] = 999.0
    x_m_bad[0] = 999.0
    mask_m[0] = False

    w1 = WindowInput(
        x_v=window_a.x_v,
        x_m=window_a.x_m,
        nan_v=window_a.nan_v,
        nan_m=window_a.nan_m,
        mask_v=mask_v,
        mask_m=mask_m,
        t_start=window_a.t_start,
        t_end=window_a.t_end,
    )
    w2 = WindowInput(
        x_v=x_v_bad,
        x_m=x_m_bad,
        nan_v=window_a.nan_v,
        nan_m=window_a.nan_m,
        mask_v=mask_v,
        mask_m=mask_m,
        t_start=window_a.t_start,
        t_end=window_a.t_end,
    )
    stub = StubPredictor()
    p1 = stub.predict(w1)
    p2 = stub.predict(w2)
    assert np.allclose(p1.probs, p2.probs)
    assert p1.modality_weights == {"camera": 0.0, "motion": 1.0}


def test_load_predictor_fallback(tmp_path: Path) -> None:
    # Empty models dir -> falls back to StubPredictor.
    empty_dir = tmp_path / "models"
    empty_dir.mkdir()
    assert isinstance(load_predictor(default_model_dir=empty_dir), StubPredictor)

    # Missing explicit checkpoint -> fallback by default, raise when strict.
    missing = empty_dir / "does_not_exist.pt"
    assert isinstance(load_predictor(missing), StubPredictor)
    with pytest.raises(FileNotFoundError):
        load_predictor(missing, fallback_to_stub=False)


def test_load_predictor_checkpoint_end_to_end(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from driverisk.models.fusion import CrossAttentionFusion

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    torch.manual_seed(0)
    cfg = {"d_model": 16, "n_heads": 2, "dropout": 0.0, "modality_dropout_p": 0.0}
    model = CrossAttentionFusion(**cfg)
    ckpt = model_dir / "fusion.pt"
    torch.save(
        {"model_state_dict": model.state_dict(), "model_config": cfg, "model_version": "fus-0.1"},
        ckpt,
    )

    predictor = load_predictor(default_model_dir=model_dir)
    assert isinstance(predictor, CheckpointPredictor)
    assert predictor.model_version == "fus-0.1"

    parquet_path = _write_fixture_parquet(tmp_path)
    engine = ReplayEngine(predictor=predictor, config=ReplayConfig(speed=math.inf))
    result = engine.run(parquet_path, sleep_fn=lambda _: None)
    assert result.n_windows == 12
    assert 0.0 <= result.mean_risk <= 1.0
    assert 0.0 <= result.max_risk <= 1.0


def test_iter_windows_applies_norm_stats_and_nan_mask() -> None:
    df = _make_fixture_trip(n_steps=50)
    df.loc[0, "v_ear_left"] = np.nan
    norm = NormStats(
        mean_v=np.full(S.DV, 0.1, dtype=np.float32),
        std_v=np.full(S.DV, 0.2, dtype=np.float32),
        mean_m=np.zeros(S.DM, dtype=np.float32),
        std_m=np.ones(S.DM, dtype=np.float32),
        source="test",
    )
    window = next(iter_windows(df, norm_stats=norm))
    assert bool(window.nan_v[0, 0]) is True
    assert window.x_v[0, 0] == 0.0
    assert window.x_v[1, 0] == pytest.approx((0.30 - 0.1) / 0.2)


def test_compute_risky_segments_merges_and_splits() -> None:
    both: list[M.Modality] = ["camera", "motion"]
    statuses = [
        M.StatusMessage(t=5.0, risk_score=0.2, modalities_used=both, calibration="ready"),
        M.StatusMessage(t=6.0, risk_score=0.6, modalities_used=both, calibration="ready"),
        M.StatusMessage(t=7.0, risk_score=0.8, modalities_used=both, calibration="ready"),
        M.StatusMessage(t=15.0, risk_score=0.7, modalities_used=["motion"], calibration="ready"),
    ]
    segments = compute_risky_segments(statuses, [], threshold=0.5, gap_s=2.0)
    assert len(segments) == 2
    assert segments[0] == M.RiskySegment(t_start=6.0, t_end=7.0, peak_risk=0.8, types=[])
    assert segments[1] == M.RiskySegment(t_start=15.0, t_end=15.0, peak_risk=0.7, types=[])


def test_invalid_inputs_raise(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="speed"):
        ReplayConfig(speed=0.0)
    with pytest.raises(ValueError, match="alert_threshold"):
        ReplayConfig(alert_threshold=1.5)

    bad_path = tmp_path / "bad.parquet"
    pd.DataFrame({"t": [0.0]}).to_parquet(bad_path, index=False)
    with pytest.raises(ValueError, match="missing contract columns"):
        load_trip_frame(bad_path)

    empty_path = tmp_path / "empty.parquet"
    _make_fixture_trip(n_steps=1).iloc[:0].to_parquet(empty_path, index=False)
    with pytest.raises(ValueError, match="no rows"):
        load_trip_frame(empty_path)
