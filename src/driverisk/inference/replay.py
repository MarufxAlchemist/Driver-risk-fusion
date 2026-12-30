"""Sliding-window inference and replay engine for processed trip parquets (P3-D1).

Reads a contract-format trip parquet, slides the 5-second window (`WINDOW_STEPS = 50`,
`STRIDE_STEPS = 10` at 10 Hz), runs a `WindowPredictor` per window, and emits contract-valid
WebSocket messages (`StatusMessage`, `AlertMessage`, `DegradedMessage`, `RecoveredMessage`,
`TripEndedMessage`) from `driverisk.serving.schemas` at real-time or accelerated speed.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from driverisk.data import schema as S
from driverisk.data.normalize import NormStats
from driverisk.inference.predictor import Prediction, WindowInput, WindowPredictor, load_predictor
from driverisk.serving import schemas as M
from driverisk.utils.paths import data_dir

# ADR-0007 part 2: a class prediction is a state alert (`kind="detected"`, `horizon_s=0`).
_CLASS_TO_ALERT: dict[int, M.AlertType] = {
    S.CLASS_TO_ID["aggressive"]: "aggressive",
    S.CLASS_TO_ID["drowsy"]: "drowsy",
    S.CLASS_TO_ID["distracted"]: "distracted",
}
_ALL_MODALITIES: tuple[M.Modality, ...] = ("camera", "motion")
_DEGRADED_REASONS: dict[M.Modality, str] = {
    "camera": "face_not_visible",
    "motion": "motion_unavailable",
}


@dataclass(frozen=True)
class ReplayConfig:
    """Configuration for sliding-window replay."""

    window_steps: int = S.WINDOW_STEPS
    stride_steps: int = S.STRIDE_STEPS
    speed: float = 1.0  # 1.0 = real time, 10.0 = 10x faster, math.inf = unthrottled
    alert_threshold: float = 0.5
    severity_medium: float = 0.65
    severity_high: float = 0.80
    risky_threshold: float = 0.5
    risky_gap_s: float = 2.0
    driver_id: str = "drv_demo"
    trip_id: str | None = None
    calibration_status: M.CalibrationStatus = "calibrating"
    personalized: bool = False
    norm_stats: NormStats | None = None

    def __post_init__(self) -> None:
        if self.window_steps <= 0:
            raise ValueError(f"window_steps must be > 0, got {self.window_steps}")
        if self.stride_steps <= 0:
            raise ValueError(f"stride_steps must be > 0, got {self.stride_steps}")
        if self.speed <= 0:
            raise ValueError(f"speed must be > 0, got {self.speed}")
        if not 0.0 <= self.alert_threshold <= 1.0:
            raise ValueError(f"alert_threshold must be in [0, 1], got {self.alert_threshold}")


@dataclass(frozen=True)
class ReplayResult:
    """Collected output of an end-to-end replay run."""

    trip_id: str
    n_windows: int
    alerts: list[M.Alert]
    messages: list[M.WsMessage]
    risky_segments: list[M.RiskySegment]
    duration_s: float
    mean_risk: float
    max_risk: float


def find_processed_trip(trip_id: str, *, base_data_dir: str | Path | None = None) -> Path | None:
    """Resolve a processed trip ID to its parquet under `<data_dir>/processed/<dataset>/`.

    Only valid contract trip IDs (`schema.TRIP_ID_RE`) are accepted; paths and traversal
    attempts always return `None`.
    """
    if not S.TRIP_ID_RE.fullmatch(trip_id):
        return None
    root = Path(base_data_dir) if base_data_dir is not None else data_dir()
    processed_root = root / "processed"
    filename = S.trip_files(trip_id)["parquet"]
    for dataset in S.DATASETS:
        dataset_dir = (processed_root / dataset).resolve()
        candidate = (dataset_dir / filename).resolve()
        if candidate.parent == dataset_dir and candidate.is_file():
            return candidate
    return None


def load_trip_frame(parquet_path: str | Path) -> pd.DataFrame:
    """Load a processed trip parquet and verify contract columns exist."""
    path = Path(parquet_path)
    df = pd.read_parquet(path)
    missing = [c for c in S.PARQUET_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing contract columns: {missing}")
    if len(df) == 0:
        raise ValueError(f"{path} contains no rows")
    return df


def iter_windows(
    df: pd.DataFrame,
    *,
    window_steps: int = S.WINDOW_STEPS,
    stride_steps: int = S.STRIDE_STEPS,
    norm_stats: NormStats | None = None,
) -> Iterator[WindowInput]:
    """Slide a contract window along a processed trip frame.

    Normalization and NaN handling match `WindowDataset.__getitem__`: raw NaNs are recorded in
    `nan_v`/`nan_m` and replaced by 0.0 after subtracting mean and dividing by std.
    """
    if window_steps <= 0 or stride_steps <= 0:
        raise ValueError("window_steps and stride_steps must be positive")
    norm = norm_stats or NormStats.identity()
    t = df[S.COL_T].to_numpy(np.float32)
    x_v_all = df[list(S.VISION_COLUMNS)].to_numpy(np.float32)
    x_m_all = df[list(S.MOTION_COLUMNS)].to_numpy(np.float32)
    mask_v_all = df[S.COL_MASK_V].to_numpy(bool)
    mask_m_all = df[S.COL_MASK_M].to_numpy(bool)

    for s in range(0, len(t) - window_steps + 1, stride_steps):
        e = s + window_steps
        x_v = x_v_all[s:e]
        x_m = x_m_all[s:e]
        nan_v = np.isnan(x_v)
        nan_m = np.isnan(x_m)
        x_v_norm = np.where(nan_v, 0.0, (x_v - norm.mean_v) / norm.std_v).astype(np.float32)
        x_m_norm = np.where(nan_m, 0.0, (x_m - norm.mean_m) / norm.std_m).astype(np.float32)
        yield WindowInput(
            x_v=x_v_norm,
            x_m=x_m_norm,
            nan_v=nan_v,
            nan_m=nan_m,
            mask_v=mask_v_all[s:e].copy(),
            mask_m=mask_m_all[s:e].copy(),
            t_start=float(t[s]),
            t_end=float(t[e - 1]),
        )


def _severity(risk_score: float, config: ReplayConfig) -> M.Severity:
    if risk_score >= config.severity_high:
        return "high"
    if risk_score >= config.severity_medium:
        return "medium"
    return "info"


def build_alert(
    window: WindowInput,
    pred: Prediction,
    *,
    alert_id: str,
    trip_id: str,
    driver_id: str,
    ts: datetime,
    config: ReplayConfig,
) -> M.Alert | None:
    """Turn one window prediction into a contract-valid state `Alert`, or `None`."""
    used = window.modalities_used
    if not used:
        return None
    top_non_normal = int(np.argmax(pred.probs[1:])) + 1
    top_prob = float(np.clip(pred.probs[top_non_normal], 0.0, 1.0))
    if top_prob < config.alert_threshold:
        return None

    risk_score = float(np.clip(pred.risk_score, 0.0, 1.0))
    alert_type = _CLASS_TO_ALERT[top_non_normal]
    template_id = "inference_stub" if pred.source == "stub" else "inference_model"
    source_label = "Stub predictor" if pred.source == "stub" else f"Model {pred.model_version}"
    summary = (
        f"{source_label} detected '{S.CLASSES[top_non_normal]}' "
        f"(p={top_prob:.2f}, risk={risk_score:.2f})."
    )
    return M.Alert(
        alert_id=alert_id,
        trip_id=trip_id,
        driver_id=driver_id,
        ts=ts,
        t=window.t_end,
        type=alert_type,
        kind="detected",
        severity=_severity(risk_score, config),
        risk_score=risk_score,
        horizon_s=0,
        personalized=config.personalized,
        confidence=top_prob,
        modalities_used=used,
        reason=M.Reason(
            summary=summary,
            template_id=template_id,
            evidence=[],
            modality_weights=pred.modality_weights,
        ),
        degraded=window.is_degraded,
    )


def compute_risky_segments(
    statuses: list[M.StatusMessage],
    alerts: list[M.Alert],
    *,
    threshold: float = 0.5,
    gap_s: float = 2.0,
) -> list[M.RiskySegment]:
    """Merge high-risk windows and alerts into `RiskySegment` spans."""
    alerts_by_t: dict[float, list[M.AlertType]] = {}
    for alert in alerts:
        alerts_by_t.setdefault(alert.t, []).append(alert.type)

    points = [s for s in statuses if s.risk_score >= threshold or s.t in alerts_by_t]
    if not points:
        return []

    segments: list[M.RiskySegment] = []
    start_t = points[0].t
    end_t = points[0].t
    peak = points[0].risk_score
    types: list[M.AlertType] = list(alerts_by_t.get(points[0].t, ()))

    for pt in points[1:]:
        if pt.t - end_t <= gap_s:
            end_t = pt.t
            peak = max(peak, pt.risk_score)
            for typ in alerts_by_t.get(pt.t, ()):
                if typ not in types:
                    types.append(typ)
        else:
            segments.append(
                M.RiskySegment(t_start=start_t, t_end=end_t, peak_risk=peak, types=types)
            )
            start_t = pt.t
            end_t = pt.t
            peak = pt.risk_score
            types = list(alerts_by_t.get(pt.t, ()))

    segments.append(M.RiskySegment(t_start=start_t, t_end=end_t, peak_risk=peak, types=types))
    return segments


def _resolve_source(
    source: str | Path | pd.DataFrame, config: ReplayConfig
) -> tuple[pd.DataFrame, str]:
    if isinstance(source, pd.DataFrame):
        missing = [c for c in S.PARQUET_COLUMNS if c not in source.columns]
        if missing:
            raise ValueError(f"trip DataFrame is missing contract columns: {missing}")
        if len(source) == 0:
            raise ValueError("trip DataFrame contains no rows")
        return source, config.trip_id or "trp_replay"
    path = Path(source)
    return load_trip_frame(path), config.trip_id or path.stem


def _delay_seconds(prev_t_end: float | None, t_end: float, speed: float) -> float:
    if prev_t_end is None or math.isinf(speed):
        return 0.0
    dt = max(0.0, t_end - prev_t_end)
    return dt / speed


def _step_messages(
    window: WindowInput,
    pred: Prediction,
    *,
    degraded_active: set[M.Modality],
    alert_seq: int,
    trip_id: str,
    ts: datetime,
    config: ReplayConfig,
) -> tuple[list[M.WsMessage], int]:
    """Emit degradation transitions, status, and optional alert for one window."""
    messages: list[M.WsMessage] = []
    used = window.modalities_used
    used_set = set(used)

    for modality in _ALL_MODALITIES:
        available = modality in used_set
        if not available and modality not in degraded_active:
            degraded_active.add(modality)
            messages.append(
                M.DegradedMessage(
                    modality=modality,
                    reason=_DEGRADED_REASONS[modality],
                    t=window.t_end,
                )
            )
        elif available and modality in degraded_active:
            degraded_active.remove(modality)
            messages.append(M.RecoveredMessage(modality=modality, t=window.t_end))

    messages.append(
        M.StatusMessage(
            t=window.t_end,
            risk_score=float(np.clip(pred.risk_score, 0.0, 1.0)),
            modalities_used=used,
            calibration=config.calibration_status,
        )
    )

    alert = build_alert(
        window,
        pred,
        alert_id=f"alt_{alert_seq:04d}",
        trip_id=trip_id,
        driver_id=config.driver_id,
        ts=ts,
        config=config,
    )
    if alert is not None:
        messages.append(M.AlertMessage(alert=alert))
        alert_seq += 1

    return messages, alert_seq


class ReplayEngine:
    """Replays a processed trip through a `WindowPredictor` as a live WebSocket-style stream."""

    def __init__(
        self,
        predictor: WindowPredictor | None = None,
        config: ReplayConfig | None = None,
    ) -> None:
        self.predictor = predictor if predictor is not None else load_predictor()
        self.config = config or ReplayConfig()

    def _effective_norm_stats(self) -> NormStats | None:
        """Use config override if set, else predictor's norm_stats (always None for stub)."""
        if self.config.norm_stats is not None:
            return self.config.norm_stats
        return getattr(self.predictor, "norm_stats", None)

    def _iter_messages(
        self,
        df: pd.DataFrame,
        trip_id: str,
        *,
        sleep_fn: Callable[[float], None],
        now_fn: Callable[[], datetime],
    ) -> Iterator[M.WsMessage]:
        degraded_active: set[M.Modality] = set()
        alert_seq = 1
        prev_t_end: float | None = None

        for window in iter_windows(
            df,
            window_steps=self.config.window_steps,
            stride_steps=self.config.stride_steps,
            norm_stats=self._effective_norm_stats(),
        ):
            delay = _delay_seconds(prev_t_end, window.t_end, self.config.speed)
            if delay > 0.0:
                sleep_fn(delay)
            prev_t_end = window.t_end

            pred = self.predictor.predict(window)
            msgs, alert_seq = _step_messages(
                window,
                pred,
                degraded_active=degraded_active,
                alert_seq=alert_seq,
                trip_id=trip_id,
                ts=now_fn(),
                config=self.config,
            )
            yield from msgs

        yield M.TripEndedMessage(trip_id=trip_id)

    def replay(
        self,
        source: str | Path | pd.DataFrame,
        *,
        sleep_fn: Callable[[float], None] = time.sleep,
        now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> Iterator[M.WsMessage]:
        """Yield contract-valid `WsMessage` objects while pacing replay by `config.speed`."""
        df, trip_id = _resolve_source(source, self.config)
        yield from self._iter_messages(df, trip_id, sleep_fn=sleep_fn, now_fn=now_fn)

    def replay_alerts(
        self,
        source: str | Path | pd.DataFrame,
        *,
        sleep_fn: Callable[[float], None] = time.sleep,
        now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> Iterator[M.Alert]:
        """Convenience iterator yielding only `Alert` objects from `replay()`."""
        for msg in self.replay(source, sleep_fn=sleep_fn, now_fn=now_fn):
            if isinstance(msg, M.AlertMessage):
                yield msg.alert

    async def replay_async(
        self,
        source: str | Path | pd.DataFrame,
        *,
        now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> AsyncIterator[M.WsMessage]:
        """Async replay stream suited for FastAPI WebSocket handlers (P3-D2)."""
        df, trip_id = _resolve_source(source, self.config)
        degraded_active: set[M.Modality] = set()
        alert_seq = 1
        prev_t_end: float | None = None

        for window in iter_windows(
            df,
            window_steps=self.config.window_steps,
            stride_steps=self.config.stride_steps,
            norm_stats=self._effective_norm_stats(),
        ):
            delay = _delay_seconds(prev_t_end, window.t_end, self.config.speed)
            if delay > 0.0:
                await asyncio.sleep(delay)
            prev_t_end = window.t_end

            pred = self.predictor.predict(window)
            msgs, alert_seq = _step_messages(
                window,
                pred,
                degraded_active=degraded_active,
                alert_seq=alert_seq,
                trip_id=trip_id,
                ts=now_fn(),
                config=self.config,
            )
            for msg in msgs:
                yield msg

        yield M.TripEndedMessage(trip_id=trip_id)

    def run(
        self,
        source: str | Path | pd.DataFrame,
        *,
        sleep_fn: Callable[[float], None] = time.sleep,
        now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> ReplayResult:
        """Consume the full replay and return collected alerts, messages, and risky segments."""
        df, trip_id = _resolve_source(source, self.config)
        messages = list(self._iter_messages(df, trip_id, sleep_fn=sleep_fn, now_fn=now_fn))
        statuses = [m for m in messages if isinstance(m, M.StatusMessage)]
        alerts = [m.alert for m in messages if isinstance(m, M.AlertMessage)]
        risks = [s.risk_score for s in statuses]
        t_col = df[S.COL_T].to_numpy(np.float64)
        duration_s = float(t_col[-1] - t_col[0]) if len(t_col) > 1 else 0.0
        segments = compute_risky_segments(
            statuses,
            alerts,
            threshold=self.config.risky_threshold,
            gap_s=self.config.risky_gap_s,
        )
        return ReplayResult(
            trip_id=trip_id,
            n_windows=len(statuses),
            alerts=alerts,
            messages=messages,
            risky_segments=segments,
            duration_s=duration_s,
            mean_risk=float(np.mean(risks)) if risks else 0.0,
            max_risk=float(np.max(risks)) if risks else 0.0,
        )
