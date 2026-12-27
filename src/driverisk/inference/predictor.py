"""Predictor interface, checkpoint loader, and stub fallback for inference (P3-D1).

The inference engine depends only on the `WindowPredictor` protocol. Callers normally obtain
one via `load_predictor()`: if a trained checkpoint is present it is loaded with
`CheckpointPredictor`; otherwise a deterministic `StubPredictor` is returned so replay and
dashboard integration never block on model artifacts (checkpoints live in git-ignored `models/`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from driverisk.data import schema as S
from driverisk.serving import schemas as M
from driverisk.utils.paths import repo_root

log = logging.getLogger(__name__)

_CHECKPOINT_SUFFIXES = (".pt", ".pth", ".ckpt")

# Feature indices used only by the deterministic fallback stub.
_V_EYE_CLOSED = S.VISION_NAMES.index("eye_closed")
_V_PERCLOS_60 = S.VISION_NAMES.index("perclos_60s")
_V_OFF_ROAD = S.VISION_NAMES.index("off_road_gaze")
_V_HEAD_YAW = S.VISION_NAMES.index("head_yaw")
_M_ACC_LONG = S.MOTION_NAMES.index("acc_long")
_M_ACC_LAT = S.MOTION_NAMES.index("acc_lat")
_M_LAT_DRIFT = S.MOTION_NAMES.index("lateral_drift_5s")


@dataclass(frozen=True)
class WindowInput:
    """One contract window cut from a trip parquet, ready for prediction."""

    x_v: np.ndarray  # [T, DV] float32, NaNs replaced with 0.0 (normalized if norm_stats given)
    x_m: np.ndarray  # [T, DM] float32, NaNs replaced with 0.0
    nan_v: np.ndarray  # [T, DV] bool
    nan_m: np.ndarray  # [T, DM] bool
    mask_v: np.ndarray  # [T] bool
    mask_m: np.ndarray  # [T] bool
    t_start: float
    t_end: float

    @property
    def has_camera(self) -> bool:
        return bool(self.mask_v.any())

    @property
    def has_motion(self) -> bool:
        return bool(self.mask_m.any())

    @property
    def modalities_used(self) -> list[M.Modality]:
        used: list[M.Modality] = []
        if self.has_camera:
            used.append("camera")
        if self.has_motion:
            used.append("motion")
        return used


@dataclass(frozen=True)
class Prediction:
    """Predictor output for a single window."""

    probs: np.ndarray  # [K_CLASSES] float32 over schema.CLASSES, sums to 1
    risk_score: float  # [0, 1]
    modality_weights: dict[M.Modality, float]
    model_version: str
    source: str  # "stub" or checkpoint filename


class WindowPredictor(Protocol):
    """Interface implemented by both real checkpoint predictors and the fallback stub."""

    model_version: str

    def predict(self, window: WindowInput) -> Prediction: ...


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores)
    exp = np.exp(shifted)
    return (exp / np.sum(exp)).astype(np.float32)


def _normalize_weights(camera: float, motion: float) -> dict[M.Modality, float]:
    c = max(0.0, float(camera))
    m = max(0.0, float(motion))
    total = c + m
    if total <= 0.0:
        return {"camera": 0.0, "motion": 0.0}
    return {"camera": c / total, "motion": m / total}


def _safe_mean(x: np.ndarray, valid: np.ndarray) -> float:
    if not valid.any():
        return 0.0
    return float(np.mean(x[valid]))


def _safe_max_abs(x: np.ndarray, valid: np.ndarray) -> float:
    if not valid.any():
        return 0.0
    return float(np.max(np.abs(x[valid])))


class StubPredictor:
    """Trivial deterministic fallback predictor used when no checkpoint is available.

    This is plumbing, not a trained model. It reads only unmasked, non-NaN steps so masked
    values can never change its output, matching the fusion model's masking contract.
    """

    def __init__(self, model_version: str = "stub-0") -> None:
        self.model_version = model_version

    def predict(self, window: WindowInput) -> Prediction:
        # Start confident in 'normal' (p~0.71, risk~0.29) so calm windows stay in the low band.
        scores = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float64)  # normal, aggr, drowsy, distr
        cam_weight = 0.0
        mot_weight = 0.0

        if window.has_camera:
            cam_weight = float(window.mask_v.mean())
            mv = window.mask_v
            eye_closed = _safe_mean(
                window.x_v[:, _V_EYE_CLOSED], mv & ~window.nan_v[:, _V_EYE_CLOSED]
            )
            perclos = _safe_mean(window.x_v[:, _V_PERCLOS_60], mv & ~window.nan_v[:, _V_PERCLOS_60])
            off_road = _safe_mean(window.x_v[:, _V_OFF_ROAD], mv & ~window.nan_v[:, _V_OFF_ROAD])
            abs_yaw = _safe_max_abs(window.x_v[:, _V_HEAD_YAW], mv & ~window.nan_v[:, _V_HEAD_YAW])
            scores[S.CLASS_TO_ID["drowsy"]] += 4.0 * max(eye_closed, perclos)
            scores[S.CLASS_TO_ID["distracted"]] += 4.0 * max(off_road, min(abs_yaw / 45.0, 1.0))

        if window.has_motion:
            mot_weight = float(window.mask_m.mean())
            mm = window.mask_m
            max_long = _safe_max_abs(window.x_m[:, _M_ACC_LONG], mm & ~window.nan_m[:, _M_ACC_LONG])
            max_lat = _safe_max_abs(window.x_m[:, _M_ACC_LAT], mm & ~window.nan_m[:, _M_ACC_LAT])
            drift = _safe_mean(window.x_m[:, _M_LAT_DRIFT], mm & ~window.nan_m[:, _M_LAT_DRIFT])
            peak_acc = max(max_long, max_lat)
            if peak_acc >= 3.0:
                scores[S.CLASS_TO_ID["aggressive"]] += min((peak_acc - 2.0) * 1.2, 4.0)
            if drift >= 0.4:
                scores[S.CLASS_TO_ID["drowsy"]] += min((drift - 0.3) * 4.0, 3.0)

        probs = _softmax(scores)
        risk = float(np.clip(1.0 - probs[0], 0.0, 1.0))
        return Prediction(
            probs=probs,
            risk_score=risk,
            modality_weights=_normalize_weights(cam_weight, mot_weight),
            model_version=self.model_version,
            source="stub",
        )


def _extract_state_dict(payload: Any) -> tuple[dict[str, Any], dict[str, Any], str | None]:
    """Accept either a bare state_dict or a checkpoint dict wrapping one."""
    if not isinstance(payload, dict):
        raise ValueError(f"unsupported checkpoint payload type: {type(payload).__name__}")
    for key in ("model_state_dict", "state_dict"):
        if key in payload and isinstance(payload[key], dict):
            model_cfg = payload.get("model_config") or payload.get("config") or {}
            version = payload.get("model_version")
            return payload[key], dict(model_cfg), str(version) if version is not None else None
    return payload, {}, None


class CheckpointPredictor:
    """Loads a trained `CrossAttentionFusion` PyTorch checkpoint and runs single-window eval."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str = "cpu",
        model_version: str | None = None,
    ) -> None:
        import torch

        from driverisk.models.fusion import CrossAttentionFusion

        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        self._torch = torch
        self.checkpoint_path = path
        self.device = torch.device(device)
        payload = torch.load(path, map_location=self.device, weights_only=True)
        state_dict, model_cfg, ckpt_version = _extract_state_dict(payload)
        self.model = CrossAttentionFusion(**model_cfg)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        self.model_version = model_version or ckpt_version or path.stem

    def predict(self, window: WindowInput) -> Prediction:
        torch = self._torch
        x_v = torch.from_numpy(window.x_v).unsqueeze(0).to(self.device)
        x_m = torch.from_numpy(window.x_m).unsqueeze(0).to(self.device)
        nan_v = torch.from_numpy(window.nan_v).unsqueeze(0).to(self.device)
        nan_m = torch.from_numpy(window.nan_m).unsqueeze(0).to(self.device)
        mask_v = torch.from_numpy(window.mask_v).unsqueeze(0).to(self.device)
        mask_m = torch.from_numpy(window.mask_m).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model(x_v, x_m, nan_v, nan_m, mask_v, mask_m)
        probs = torch.softmax(out["logits"], dim=-1)[0].cpu().numpy().astype(np.float32)
        gates = out["gates"][0].cpu().numpy()
        risk = float(np.clip(1.0 - probs[0], 0.0, 1.0))
        return Prediction(
            probs=probs,
            risk_score=risk,
            modality_weights=_normalize_weights(float(gates[0]), float(gates[1])),
            model_version=self.model_version,
            source=self.checkpoint_path.name,
        )


def _find_default_checkpoint(model_dir: Path) -> Path | None:
    if not model_dir.is_dir():
        return None
    candidates = sorted(
        p for p in model_dir.iterdir() if p.is_file() and p.suffix.lower() in _CHECKPOINT_SUFFIXES
    )
    return candidates[0] if candidates else None


def load_predictor(
    checkpoint_path: str | Path | None = None,
    *,
    default_model_dir: str | Path | None = None,
    device: str = "cpu",
    fallback_to_stub: bool = True,
) -> WindowPredictor:
    """Load a checkpoint predictor if present, else fall back to `StubPredictor`.

    When `checkpoint_path` is None, searches `default_model_dir` (defaults to `<repo>/models/`).
    """
    target: Path | None
    if checkpoint_path is not None:
        target = Path(checkpoint_path)
    else:
        search_dir = (
            Path(default_model_dir) if default_model_dir is not None else repo_root() / "models"
        )
        target = _find_default_checkpoint(search_dir)

    if target is None:
        log.info("No checkpoint found in models/; falling back to StubPredictor.")
        return StubPredictor()

    if not target.is_file():
        if fallback_to_stub:
            log.warning("Checkpoint %s not found; falling back to StubPredictor.", target)
            return StubPredictor()
        raise FileNotFoundError(f"checkpoint not found: {target}")

    log.info("Loading checkpoint predictor from %s", target)
    return CheckpointPredictor(target, device=device)
