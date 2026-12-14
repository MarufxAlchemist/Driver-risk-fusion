"""Vision features relative to the driver's own running baseline (one trip, causal).

Head pose, gaze, EAR and MAR carry an offset per person and camera mounting: the median head
pitch while looking at the road is about +18 deg in one DMD session and -3 deg in another. A
model trained on few drivers learns that offset. Here each such feature has the median of its
own values from the trip start up to the current step subtracted. No label and no future step
is used, so the same transform can run live. Flags, PERCLOS and `face_conf` are unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from driverisk.data import schema as S

RELATIVE_FEATURES: tuple[str, ...] = (
    "ear_left", "ear_right", "ear_mean", "mar", "head_yaw", "head_pitch", "head_roll",
    "gaze_yaw", "gaze_pitch",
)  # fmt: skip
_COLS = [S.VISION_NAMES.index(n) for n in RELATIVE_FEATURES]


def relative_vision(x_v: np.ndarray, mask_v: np.ndarray) -> np.ndarray:
    """`x_v [n, 16]` raw, `mask_v [n]` of ONE trip -> a copy with `RELATIVE_FEATURES` relative.

    The baseline uses available, non-NaN steps only; NaN entries stay NaN.
    """
    out = np.array(x_v, dtype=np.float32, copy=True)
    seen = np.where(np.asarray(mask_v, bool)[:, None], out[:, _COLS], np.nan)
    baseline = pd.DataFrame(seen).expanding(min_periods=1).median().to_numpy()
    out[:, _COLS] -= np.nan_to_num(baseline, nan=0.0).astype(np.float32)
    return out
