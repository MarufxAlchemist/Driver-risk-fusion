"""Camera / landmark degradation helpers for vision robustness experiments (P3-A2)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from driverisk.data import schema as S


def _validate_landmarks(landmarks: np.ndarray) -> np.ndarray:
    arr = np.asarray(landmarks, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"landmarks must have shape (F, N, 3), got {arr.shape}")
    return arr


def _validate_matrices(matrices: np.ndarray | None, n_frames: int) -> np.ndarray | None:
    if matrices is None:
        return None
    arr = np.asarray(matrices, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != n_frames or arr.shape[1:] != (4, 4):
        raise ValueError(f"matrices must have shape ({n_frames}, 4, 4), got {arr.shape}")
    return arr


def occlude_landmarks(
    landmarks: np.ndarray,
    matrices: np.ndarray | None = None,
    *,
    fraction: float = 0.1,
    seed: int = 0,
    contiguous: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Simulate face occlusion by setting a fraction of frames to NaN (no face found).

    Original arrays are never modified. When `fraction == 0.0`, exact copies are returned.
    """
    lm = _validate_landmarks(landmarks)
    mats = _validate_matrices(matrices, len(lm))
    if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")

    lm_out = lm.copy()
    mats_out = mats.copy() if mats is not None else None

    n = len(lm)
    n_drop = int(round(n * fraction))
    if n_drop == 0 or n == 0:
        return lm_out, mats_out

    rng = np.random.default_rng(seed)
    if contiguous:
        start = int(rng.integers(0, n - n_drop + 1))
        dropped = np.arange(start, start + n_drop)
    else:
        dropped = rng.choice(n, size=n_drop, replace=False)

    lm_out[dropped] = np.nan
    if mats_out is not None:
        mats_out[dropped] = np.nan

    return lm_out, mats_out


def jitter_landmarks(
    landmarks: np.ndarray,
    *,
    sigma: float = 0.005,
    seed: int = 0,
) -> np.ndarray:
    """Add i.i.d. Gaussian jitter `N(0, sigma^2)` to finite face landmark coordinates.

    Existing NaN values (missing faces) are preserved. Original array is never modified.
    """
    lm = _validate_landmarks(landmarks)
    if not np.isfinite(sigma) or sigma < 0.0:
        raise ValueError(f"sigma must be finite and >= 0, got {sigma}")

    out = lm.copy()
    if sigma == 0.0 or out.size == 0:
        return out

    rng = np.random.default_rng(seed)
    valid = np.isfinite(out)
    if valid.any():
        out[valid] += rng.normal(0.0, sigma, size=int(valid.sum()))
    return out


def apply_low_light(
    landmarks: np.ndarray,
    matrices: np.ndarray | None = None,
    *,
    drop_fraction: float = 0.1,
    conf_scale: float = 0.6,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Simulate low-light conditions by dropping detections randomly and validating `conf_scale`.

    Returns `(landmarks_out, matrices_out, conf_scale)`. Confidence scaling itself is applied
    after feature extraction via `degrade_vision_confidence()`.
    """
    if not np.isfinite(conf_scale) or not 0.0 <= conf_scale <= 1.0:
        raise ValueError(f"conf_scale must be in [0, 1], got {conf_scale}")

    lm_out, mats_out = occlude_landmarks(
        landmarks,
        matrices,
        fraction=drop_fraction,
        seed=seed,
        contiguous=False,
    )
    return lm_out, mats_out, float(conf_scale)


def degrade_vision_confidence(frame: pd.DataFrame, conf_scale: float = 1.0) -> pd.DataFrame:
    """Scale `v_face_conf` on visible steps and recompute `mask_v` per the data contract.

    Original DataFrame is never modified. Steps with `v_face_visible == 0.0` keep `0.0`.
    """
    if not np.isfinite(conf_scale) or not 0.0 <= conf_scale <= 1.0:
        raise ValueError(f"conf_scale must be in [0, 1], got {conf_scale}")

    out = frame.copy()
    if conf_scale == 1.0:
        return out

    conf_col = S.VISION_PREFIX + "face_conf"
    vis_col = S.VISION_PREFIX + "face_visible"
    visible = out[vis_col].to_numpy(dtype=np.float64) == 1.0
    conf = out[conf_col].to_numpy(dtype=np.float64)
    scaled = np.where(visible, np.clip(conf * float(conf_scale), 0.0, 1.0), 0.0)
    out[conf_col] = scaled.astype(np.float32)
    out[S.COL_MASK_V] = visible & (out[conf_col].to_numpy(dtype=np.float64) >= S.FACE_CONF_MIN)
    return out
