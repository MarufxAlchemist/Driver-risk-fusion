"""Vision features X_v (docs/03_data_contract.md section 4.1) from face landmarks.

Input is what MediaPipe Face Landmarker gives per video frame: 478 landmarks (468 mesh + 10
iris) in normalized image coordinates (x right, y down) and a 4x4 face-to-camera transform.
`features/face_landmarker.py` produces that from video; this module needs no MediaPipe, so
everything here runs in CI on synthetic landmarks.

Pipeline: per-frame geometry (EAR, MAR, head pose, gaze proxy, face confidence) -> mean over the
frames of each 0.1 s step -> causal step-level flags and context (eye_closed, blink, PERCLOS,
off_road_gaze). All of it is causal, so the same code runs live.

Conventions and proposals (assumptions A24-A28 in docs/PROGRESS.md; check on the webcam):
* Eye sides are the **subject's**: `ear_left` is the driver's left eye, which appears on the
  right of a camera image that is not mirrored.
* Head pose from the transform R = Ry(-yaw) Rx(-pitch) Rz(roll), with the camera frame x right,
  y up, z towards the camera. Positive yaw = head turned to the driver's right, positive pitch =
  looking up, positive roll = head tilted towards the right shoulder. The signs MediaPipe
  actually produces must be confirmed with a webcam check before real data is processed.
* Gaze is a proxy: head pose plus a gain times the iris offset inside the eye (configurable,
  uncalibrated). With closed eyes or no iris landmarks it falls back to head pose.
* `face_conf` is the share of the 468 mesh landmarks inside the image. The Face Landmarker
  returns no per-face score, so this proxy stands in for "landmark detection confidence".
* Step flags come from the step means: `eye_closed` = step EAR below the threshold; `blink` is
  set on the step where the eye reopens after a closure no longer than `blink_max_s` (only then
  is it known to be a blink); PERCLOS is the closed share of the valid steps in the window,
  NaN until `perclos_min_history_s` of valid steps exist.
* A step without any frame copies the previous step if that one had frames (a frame 0.1-0.2 s
  old is still current, as for the IMU); otherwise it is a no-face step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from driverisk.data import schema as S
from driverisk.utils.config import load_yaml
from driverisk.utils.paths import configs_dir

EXTRACTOR = "driverisk.features.vision 0.1"

# MediaPipe Face Mesh indices. EAR order: corner, upper, upper, corner, lower, lower.
RIGHT_EYE: tuple[int, ...] = (33, 160, 158, 133, 153, 144)  # driver's right eye
LEFT_EYE: tuple[int, ...] = (362, 385, 387, 263, 373, 380)  # driver's left eye
RIGHT_LIDS: tuple[int, int] = (159, 145)  # upper, lower lid centre
LEFT_LIDS: tuple[int, int] = (386, 374)
RIGHT_IRIS, LEFT_IRIS = 468, 473  # iris centres (only in the 478-point model)
MOUTH: tuple[int, int, int, int] = (13, 14, 78, 308)  # inner upper, inner lower, corners
N_MESH = 468

_CONTINUOUS = (
    "ear_left", "ear_right", "ear_mean", "mar", "head_yaw", "head_pitch", "head_roll",
    "gaze_yaw", "gaze_pitch",
)  # fmt: skip


def load_vision_config(path: str | Path | None = None) -> dict[str, Any]:
    return load_yaml(path or configs_dir() / "vision.yaml")


# --- per-frame geometry ---------------------------------------------------------------------
def _dist(p: np.ndarray, a: int, b: int) -> float:
    """3D distance. MediaPipe's z uses about the same scale as x, and including it undoes most
    of the shortening of horizontal distances when the head turns."""
    return float(np.linalg.norm(p[a, :3] - p[b, :3]))


def eye_aspect_ratio(p: np.ndarray, eye: tuple[int, ...]) -> float:
    """(|p2 - p6| + |p3 - p5|) / (2 |p1 - p4|); NaN for a degenerate eye."""
    p1, p2, p3, p4, p5, p6 = eye
    width = _dist(p, p1, p4)
    if width < 1e-9:
        return float("nan")
    return (_dist(p, p2, p6) + _dist(p, p3, p5)) / (2.0 * width)


def mouth_aspect_ratio(p: np.ndarray) -> float:
    top, bottom, left, right = MOUTH
    width = _dist(p, left, right)
    return _dist(p, top, bottom) / width if width >= 1e-9 else float("nan")


def _rx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def head_pose(matrix: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) in degrees from a 4x4 (or 3x3) face-to-camera transform."""
    r = np.asarray(matrix, dtype=np.float64)[:3, :3]
    fwd = r @ np.array([0.0, 0.0, 1.0])
    yaw = np.arctan2(-fwd[0], fwd[2])
    pitch = np.arctan2(fwd[1], np.hypot(fwd[0], fwd[2]))
    up_local = (_ry(-yaw) @ _rx(-pitch)).T @ (r @ np.array([0.0, 1.0, 0.0]))
    roll = np.arctan2(-up_local[0], up_local[1])
    return float(np.degrees(yaw)), float(np.degrees(pitch)), float(np.degrees(roll))


def _iris_offsets(p: np.ndarray) -> tuple[float, float]:
    """Mean iris offset over both eyes: horizontal in half eye-widths along image x (left is
    negative), vertical in eye heights along image y (up is negative)."""
    h, v = [], []
    for eye, (top, bottom), iris in ((RIGHT_EYE, RIGHT_LIDS, RIGHT_IRIS),
                                     (LEFT_EYE, LEFT_LIDS, LEFT_IRIS)):  # fmt: skip
        a, b = p[eye[0], :2], p[eye[3], :2]
        half = abs(b[0] - a[0]) / 2.0
        height = abs(p[bottom, 1] - p[top, 1])
        if half < 1e-9 or height < 1e-9:
            return float("nan"), float("nan")
        h.append((p[iris, 0] - (a[0] + b[0]) / 2.0) / half)
        v.append((p[iris, 1] - (p[top, 1] + p[bottom, 1]) / 2.0) / height)
    return float(np.mean(h)), float(np.mean(v))


def frame_features(
    landmarks: np.ndarray,
    matrix: np.ndarray | None,
    cfg: dict[str, Any],
    ear_threshold: float | None = None,
    aspect_hw: float = 1.0,
) -> dict[str, float]:
    """Continuous features of one frame that has a face. `landmarks [468 or 478, 3]`.

    `aspect_hw` = image height / width. MediaPipe divides x by the width and y by the height,
    so y is rescaled to width units before any distance is taken; without this, EAR on a 4:3
    camera is a third too large and changes with the camera.
    """
    raw = np.asarray(landmarks, dtype=np.float64)
    p = raw.copy()
    p[:, 1] *= aspect_hw
    thr = cfg["ear_threshold"] if ear_threshold is None else ear_threshold
    yaw, pitch, roll = head_pose(matrix) if matrix is not None else (np.nan,) * 3
    eyes_readable = not (np.isfinite(yaw) and abs(yaw) > cfg["eye_max_abs_yaw_deg"])
    if eyes_readable:
        ear_r, ear_l = eye_aspect_ratio(p, RIGHT_EYE), eye_aspect_ratio(p, LEFT_EYE)
    else:  # far eye hidden, near eye seen edge-on: no eye state rather than a wrong one
        ear_r = ear_l = float("nan")
    ear = (ear_r + ear_l) / 2.0
    gaze_yaw, gaze_pitch = yaw, pitch
    if len(p) > max(RIGHT_IRIS, LEFT_IRIS) and np.isfinite(ear) and ear >= thr:
        dh, dv = _iris_offsets(p)
        if np.isfinite(dh):
            cap = cfg["gaze"]["iris_max_offset"]
            dh, dv = float(np.clip(dh, -cap, cap)), float(np.clip(dv, -cap, cap))
            gaze_yaw = yaw - cfg["gaze"]["yaw_gain_deg"] * dh  # image-left = driver's right
            gaze_pitch = pitch - cfg["gaze"]["pitch_gain_deg"] * dv  # image-up = looking up
    mesh = raw[:N_MESH, :2]  # inside-the-image test in MediaPipe's own [0, 1] units
    inside = ((mesh >= 0.0) & (mesh <= 1.0)).all(axis=1)
    return {
        "ear_left": ear_l, "ear_right": ear_r, "ear_mean": ear, "mar": mouth_aspect_ratio(p),
        "head_yaw": yaw, "head_pitch": pitch, "head_roll": roll,
        "gaze_yaw": gaze_yaw, "gaze_pitch": gaze_pitch, "face_conf": float(inside.mean()),
    }  # fmt: skip


# --- step-level features --------------------------------------------------------------------
@dataclass
class VisionResult:
    frame: pd.DataFrame  # t, 16 v_* columns, mask_v
    meta: dict[str, Any] = field(default_factory=dict)  # goes into <trip_id>_meta.json
    all_nan_columns: list[str] = field(default_factory=list)


def _blinks(closed: np.ndarray, max_steps: int) -> np.ndarray:
    """1 on the step an eye reopens after a closure of 1..max_steps steps that began after an
    open step; NaN where `closed` is NaN; 0 otherwise. Causal."""
    out = np.where(np.isnan(closed), np.nan, 0.0)
    run, opened_before = 0, False
    for k, c in enumerate(closed):
        if np.isnan(c):
            run, opened_before = 0, False
        elif c == 1.0:
            run += 1
        else:
            if opened_before and 1 <= run <= max_steps:
                out[k] = 1.0
            run, opened_before = 0, True
    return out


def extract_vision_features(
    t_frame: np.ndarray,
    landmarks: np.ndarray,
    matrices: np.ndarray | None,
    *,
    config: dict[str, Any] | None = None,
    ear_threshold: float | None = None,
    image_size: tuple[int, int] | None = None,
) -> VisionResult:
    """Vision features on the 10 Hz grid.

    `t_frame [F]` seconds since trip start (sorted), `landmarks [F, 468|478, 3]` with NaN rows
    for frames where no face was found, `matrices [F, 4, 4]` face transforms (or None).
    `ear_threshold` given = a per-driver calibrated value; otherwise the config default.
    `image_size=(width, height)` of the frames; needed for correct ratios on non-square images.
    """
    cfg = config or load_vision_config()
    dt = S.STEP_S
    thr = float(cfg["ear_threshold"] if ear_threshold is None else ear_threshold)
    source = "global_default" if ear_threshold is None else "driver_calibrated"
    t_frame = np.asarray(t_frame, dtype=np.float64)
    landmarks = np.asarray(landmarks, dtype=np.float64)
    aspect_hw = image_size[1] / image_size[0] if image_size else 1.0
    n = int(np.floor(t_frame[-1] / dt + 1e-9)) + 1
    idx = np.ceil(t_frame / dt - 1e-9).astype(np.int64)

    sums = np.zeros((n, len(_CONTINUOUS)))
    n_face = np.zeros(n, dtype=np.int64)
    n_all = np.zeros(n, dtype=np.int64)
    conf_sum = np.zeros(n)
    for f in range(len(t_frame)):
        k = idx[f]
        if not 0 <= k < n:
            continue
        n_all[k] += 1
        if np.isnan(landmarks[f, 0, 0]):
            continue  # no face in this frame: counts towards the step, adds confidence 0
        mat = None if matrices is None else matrices[f]
        feats = frame_features(landmarks[f], mat, cfg, thr, aspect_hw)
        n_face[k] += 1
        conf_sum[k] += feats["face_conf"]
        sums[k] += [feats[c] for c in _CONTINUOUS]

    cont = np.full((n, len(_CONTINUOUS)), np.nan)
    has = n_face > 0
    cont[has] = sums[has] / n_face[has, None]
    conf = np.where(n_all > 0, conf_sum / np.maximum(n_all, 1), 0.0)
    visible = has.astype(np.float64)
    for k in range(1, n):  # hold one empty step from a step that had frames
        if n_all[k] == 0 and n_all[k - 1] > 0:
            cont[k], conf[k], visible[k] = cont[k - 1], conf[k - 1], visible[k - 1]

    cols = {c: cont[:, i] for i, c in enumerate(_CONTINUOUS)}
    ear = cols["ear_mean"]
    with np.errstate(invalid="ignore"):
        closed = np.where(np.isnan(ear), np.nan, (ear < thr).astype(np.float64))
    cols["eye_closed"] = closed
    cols["blink"] = _blinks(closed, round(cfg["blink_max_s"] / dt))
    min_hist = round(cfg["perclos_min_history_s"] / dt)
    for secs in (30, 60):
        roll = pd.Series(closed).rolling(secs * S.STEP_HZ, min_periods=min_hist).mean()
        cols[f"perclos_{secs}s"] = np.where(np.isnan(closed), np.nan, roll.to_numpy())
    off = cfg["off_road"]
    gy, gp = cols["gaze_yaw"], cols["gaze_pitch"]
    with np.errstate(invalid="ignore"):
        flag = (
            (np.abs(gy) > off["abs_yaw_deg"])
            | (gp < -off["pitch_down_deg"])
            | (gp > off["pitch_up_deg"])
        )
    cols["off_road_gaze"] = np.where(np.isnan(gy) | np.isnan(gp), np.nan, flag.astype(np.float64))
    cols["face_conf"], cols["face_visible"] = conf, visible

    # no-face rule (contract 4.1): visible 0, confidence 0, the other 14 features NaN
    none = visible == 0
    for name in S.VISION_NAMES:
        if name not in ("face_conf", "face_visible"):
            cols[name] = np.where(none, np.nan, cols[name])
    cols["face_conf"] = np.where(none, 0.0, cols["face_conf"])

    frame = pd.DataFrame({S.COL_T: (np.arange(n) * dt).astype(np.float32)})
    for name in S.VISION_NAMES:
        frame[S.VISION_PREFIX + name] = cols[name].astype(np.float32)
    frame[S.COL_MASK_V] = (frame[S.VISION_PREFIX + "face_visible"] == 1.0) & (
        frame[S.VISION_PREFIX + "face_conf"] >= S.FACE_CONF_MIN
    )
    meta = {
        "image_size": list(image_size) if image_size else None,
        "ear_threshold": thr,
        "ear_threshold_source": source,
        "vision_extractor": EXTRACTOR,
        "vision_config_version": cfg.get("version", ""),
    }
    all_nan = [c for c in S.VISION_COLUMNS if frame[c].isna().all()]
    return VisionResult(frame, meta, all_nan)


# --- per-driver EAR calibration (P1-A2 / P4-A1) ---------------------------------------------
_DEFAULT_EAR_CAL: dict[str, float | int] = {
    "min_samples": 30,
    "n_bins": 128,
    "min_closed_frac": 0.01,
    "max_closed_frac": 0.65,
    "min_gap": 0.08,
    "min_ashman_d": 4.0,
    "max_closed_open_ratio": 0.60,
    "bimodal_alpha": 0.42,
    "min_open_ear": 0.12,
    "max_open_iqr": 0.115,
    "max_open_upper_spread": 0.04,
    "open_ratio": 0.60,
    "min_threshold": 0.05,
    "max_threshold": 0.35,
}
_MIN_EYE_LANDMARKS = max(*RIGHT_EYE, *LEFT_EYE) + 1


@dataclass(frozen=True)
class EarCalibration:
    """Result of estimating one driver's EAR closure threshold from enrollment data."""

    threshold: float
    source: str  # "driver_calibrated" or "global_default" (matches contract meta values)
    method: str  # "bimodal_weighted" | "open_baseline" | "global_default"
    reason: str  # "ok" | "insufficient_samples" | "no_open_eyes" | "ambiguous_distribution"
    n_valid: int
    ear_closed: float | None = None
    ear_open: float | None = None
    separation: float | None = None
    ashman_d: float | None = None
    closed_fraction: float | None = None
    open_iqr: float | None = None

    @property
    def is_calibrated(self) -> bool:
        return self.source == "driver_calibrated"

    @property
    def threshold_override(self) -> float | None:
        """Value for `extract_vision_features(..., ear_threshold=...)` (`None` on fallback)."""
        return self.threshold if self.is_calibrated else None


def _otsu_split(x: np.ndarray, n_bins: int) -> dict[str, float] | None:
    """1D Otsu split stats for valid EAR values `x`; `None` if range is degenerate."""
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-9:
        return None
    hist, edges = np.histogram(x, bins=n_bins, range=(lo, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    w = hist / hist.sum()
    w0 = np.cumsum(w)[:-1]
    w1 = 1.0 - w0
    mu = np.cumsum(w * centers)[:-1]
    mu_t = float((w * centers).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = mu / w0
        mu1 = (mu_t - mu) / w1
        sb = w0 * w1 * (mu1 - mu0) ** 2
    sb = np.where((w0 > 0) & (w1 > 0), sb, -1.0)
    if not np.any(sb >= 0.0):
        return None
    k = int(np.argmax(sb))
    split = float(edges[k + 1])
    low, high = x[x <= split], x[x > split]
    if low.size == 0 or high.size == 0:
        return None
    mu0_f, mu1_f = float(low.mean()), float(high.mean())
    s0_f, s1_f = float(low.std()), float(high.std())
    denom = float(np.sqrt(0.5 * (s0_f * s0_f + s1_f * s1_f)))
    ashman_d = abs(mu1_f - mu0_f) / denom if denom > 1e-9 else float("inf")
    return {
        "w0": float(low.size / x.size),
        "med0": float(np.median(low)),
        "med1": float(np.median(high)),
        "gap": mu1_f - mu0_f,
        "ashman_d": ashman_d,
    }


def enrollment_ear_values(
    landmarks: np.ndarray,
    matrices: np.ndarray | None = None,
    *,
    config: dict[str, Any] | None = None,
    image_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Mean EAR per enrollment frame `[F]` float64 (`NaN` where eyes cannot be read).

    Uses the same aspect-ratio scaling and `eye_max_abs_yaw_deg` guard as `frame_features`.
    `landmarks [F, 468|478, 3]`; `matrices [F, 4, 4]` (or `None`).
    """
    cfg = config or load_vision_config()
    lm = np.asarray(landmarks, dtype=np.float64)
    if lm.size == 0:
        return np.empty(0, dtype=np.float64)
    if lm.ndim != 3 or lm.shape[1] < _MIN_EYE_LANDMARKS or lm.shape[2] < 3:
        raise ValueError(
            f"landmarks must have shape [F, >={_MIN_EYE_LANDMARKS}, >=3], got {lm.shape}"
        )
    mats: np.ndarray | None = None
    if matrices is not None:
        mats = np.asarray(matrices, dtype=np.float64)
        if mats.ndim != 3 or mats.shape[0] != lm.shape[0] or mats.shape[1] < 3 or mats.shape[2] < 3:
            raise ValueError(
                f"matrices must have shape [{lm.shape[0]}, >=3, >=3], got {mats.shape}"
            )

    aspect_hw = image_size[1] / image_size[0] if image_size else 1.0
    max_yaw = float(cfg["eye_max_abs_yaw_deg"])
    eye_idx = (*RIGHT_EYE, *LEFT_EYE)
    ears = np.full(lm.shape[0], np.nan, dtype=np.float64)
    for f in range(lm.shape[0]):
        if not np.isfinite(lm[f, eye_idx, :3]).all():
            continue
        if mats is not None and np.isfinite(mats[f, :3, :3]).all():
            yaw, _, _ = head_pose(mats[f])
            if np.isfinite(yaw) and abs(yaw) > max_yaw:
                continue
        p = lm[f].copy()
        p[:, 1] *= aspect_hw
        ear_r, ear_l = eye_aspect_ratio(p, RIGHT_EYE), eye_aspect_ratio(p, LEFT_EYE)
        ear = 0.5 * (ear_r + ear_l)
        if np.isfinite(ear):
            ears[f] = ear
    return ears


def calibrate_ear_threshold(
    ear_values: np.ndarray,
    *,
    config: dict[str, Any] | None = None,
) -> EarCalibration:
    """Estimate a per-driver EAR closure threshold from enrollment EAR values (unsupervised).

    No labels are used. Valid values are finite samples in `[0, 1]`. If the distribution shows
    two well-separated, plausible clusters (open vs closed eyes via 1D Otsu split checked with
    cluster share, gap, Ashman's D, and `med_closed / med_open <= max_closed_open_ratio`), the
    threshold is placed asymmetrically at `med_closed + bimodal_alpha * (med_open - med_closed)`.
    Otherwise, if the median looks open (`>= min_open_ear`), it falls back to
    `open_ratio * median(EAR)`. If data are insufficient or appear all closed, it returns the
    global default from config with `source="global_default"`.
    """
    cfg = config or load_vision_config()
    default_thr = float(cfg["ear_threshold"])
    params = {**_DEFAULT_EAR_CAL, **(cfg.get("ear_calibration") or {})}
    lo_thr, hi_thr = float(params["min_threshold"]), float(params["max_threshold"])
    alpha = float(params["bimodal_alpha"])
    max_ratio = float(params["max_closed_open_ratio"])
    max_open_iqr = float(params["max_open_iqr"])
    max_upper_spread = float(params["max_open_upper_spread"])
    if lo_thr > hi_thr:
        raise ValueError(f"min_threshold ({lo_thr}) must be <= max_threshold ({hi_thr})")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"bimodal_alpha must be in (0, 1), got {alpha}")
    if not 0.0 < max_ratio < 1.0:
        raise ValueError(f"max_closed_open_ratio must be in (0, 1), got {max_ratio}")
    if max_open_iqr <= 0.0:
        raise ValueError(f"max_open_iqr must be positive, got {max_open_iqr}")
    if max_upper_spread <= 0.0:
        raise ValueError(f"max_open_upper_spread must be positive, got {max_upper_spread}")

    arr = np.asarray(ear_values, dtype=np.float64).ravel()
    valid = arr[np.isfinite(arr) & (arr >= 0.0) & (arr <= 1.0)]
    n_valid = int(valid.size)
    if n_valid < int(params["min_samples"]):
        return EarCalibration(
            threshold=default_thr,
            source="global_default",
            method="global_default",
            reason="insufficient_samples",
            n_valid=n_valid,
        )

    min_open = float(params["min_open_ear"])
    st = _otsu_split(valid, int(params["n_bins"]))
    if st is not None:
        is_bimodal = (
            float(params["min_closed_frac"]) <= st["w0"] <= float(params["max_closed_frac"])
            and st["gap"] >= float(params["min_gap"])
            and st["ashman_d"] >= float(params["min_ashman_d"])
            and st["med1"] >= min_open
            and st["med1"] > 0.0
            and (st["med0"] / st["med1"]) <= max_ratio
        )
        if is_bimodal:
            thr = float(np.clip(st["med0"] + alpha * (st["med1"] - st["med0"]), lo_thr, hi_thr))
            return EarCalibration(
                threshold=thr,
                source="driver_calibrated",
                method="bimodal_weighted",
                reason="ok",
                n_valid=n_valid,
                ear_closed=st["med0"],
                ear_open=st["med1"],
                separation=st["med1"] - st["med0"],
                ashman_d=st["ashman_d"],
                closed_fraction=st["w0"],
            )

    q25, open_est, q75 = (float(v) for v in np.percentile(valid, [25.0, 50.0, 75.0]))
    open_iqr = q75 - q25
    upper_spread = q75 - open_est
    if open_est < min_open:
        return EarCalibration(
            threshold=default_thr,
            source="global_default",
            method="global_default",
            reason="no_open_eyes",
            n_valid=n_valid,
            ear_open=open_est,
            open_iqr=open_iqr,
        )
    if open_iqr > max_open_iqr or upper_spread > max_upper_spread:
        return EarCalibration(
            threshold=default_thr,
            source="global_default",
            method="global_default",
            reason="ambiguous_distribution",
            n_valid=n_valid,
            ear_open=open_est,
            open_iqr=open_iqr,
        )

    thr = float(np.clip(float(params["open_ratio"]) * open_est, lo_thr, hi_thr))
    return EarCalibration(
        threshold=thr,
        source="driver_calibrated",
        method="open_baseline",
        reason="ok",
        n_valid=n_valid,
        ear_open=open_est,
        open_iqr=open_iqr,
    )


def calibrate_driver_ear(
    landmarks: np.ndarray,
    matrices: np.ndarray | None = None,
    *,
    config: dict[str, Any] | None = None,
    image_size: tuple[int, int] | None = None,
) -> EarCalibration:
    """Compute enrollment EAR values from frames and estimate the driver's EAR threshold."""
    cfg = config or load_vision_config()
    ears = enrollment_ear_values(landmarks, matrices, config=cfg, image_size=image_size)
    return calibrate_ear_threshold(ears, config=cfg)
