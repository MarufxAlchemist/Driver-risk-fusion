"""Single-stream baselines (docs/04 section 4): B1 rules, B2 sensor-only and B3 camera-only LSTM.

B3 is the B2 network on the vision stream `x_v` (`n_features=16`). B1 and B2 see only the motion
stream `x_m` of a window (contract section 7). Class outputs are indices into a `classes` list
(contract class ids), so a 3-class UAH model maps index i to `classes[i]`.

B1 rule (two thresholds, learned on the training drivers by grid search, nothing else):
    aggressive  if the window's largest |acc_long| or |acc_lat| (m/s^2) >= thr_aggressive
    drowsy      elif the window's mean lateral_drift_5s (m) >= thr_drowsy
    normal      otherwise
Steps where motion is unavailable are ignored; a window without lane data cannot be drowsy.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from driverisk.data import schema as S
from driverisk.evaluation.metrics import macro_f1

_I_ACC_LONG = S.MOTION_NAMES.index("acc_long")
_I_ACC_LAT = S.MOTION_NAMES.index("acc_lat")
_I_DRIFT = S.MOTION_NAMES.index("lateral_drift_5s")
RULE_FEATURES: tuple[str, ...] = ("max_abs_acc", "mean_lateral_drift")


# --- B1 -----------------------------------------------------------------------------------------


def rule_features(x_m: np.ndarray, mask_m: np.ndarray) -> np.ndarray:
    """`x_m [N, T, 14]` raw (unnormalized, NaN allowed), `mask_m [N, T]` -> `[N, 2]`.

    Column 0: largest |acc_long| or |acc_lat| over available steps (NaN if none).
    Column 1: mean lateral_drift_5s over available steps with lane data (NaN if none).
    """
    x = np.where(mask_m[..., None], x_m, np.nan).astype(np.float64)
    acc = np.abs(x[..., [_I_ACC_LONG, _I_ACC_LAT]])
    with warnings.catch_warnings():  # "All-NaN slice" / "Mean of empty slice": NaN is the answer
        warnings.simplefilter("ignore", RuntimeWarning)
        max_acc = np.nanmax(acc.reshape(len(x), -1), axis=1)
        drift = np.nanmean(x[..., _I_DRIFT], axis=1)
    return np.stack([max_acc, drift], axis=1)


@dataclass(frozen=True)
class RuleBaseline:
    """B1. `classes` are the contract ids of (normal, aggressive, drowsy) in that order."""

    thr_aggressive: float
    thr_drowsy: float
    classes: tuple[int, int, int] = (
        S.CLASS_TO_ID["normal"],
        S.CLASS_TO_ID["aggressive"],
        S.CLASS_TO_ID["drowsy"],
    )

    def predict(self, feats: np.ndarray) -> np.ndarray:
        """`[N, 2]` rule features -> contract class ids `[N]`."""
        normal, aggressive, drowsy = self.classes
        with np.errstate(invalid="ignore"):
            is_aggr = feats[:, 0] >= self.thr_aggressive
            is_drowsy = feats[:, 1] >= self.thr_drowsy
        return np.where(is_aggr, aggressive, np.where(is_drowsy, drowsy, normal)).astype(np.int64)


def fit_rule_baseline(
    feats: np.ndarray,
    y: np.ndarray,
    n_grid: int = 25,
    classes: Sequence[int] | None = None,
) -> tuple[RuleBaseline, float]:
    """Grid search of both thresholds over feature quantiles; returns (rule, training macro-F1).

    Ties go to the first grid point (lowest thresholds), so the result is deterministic.
    """
    keep = y != S.UNLABELED
    feats, y = feats[keep], y[keep]
    if len(y) == 0:
        raise ValueError("no labelled windows to fit the rule on")
    qs = np.linspace(0.02, 0.98, n_grid)
    grids = [np.unique(np.nanquantile(feats[:, j], qs)) for j in range(2)]
    best: tuple[float, RuleBaseline] | None = None
    for ta in grids[0]:
        for td in grids[1]:
            rule = RuleBaseline(float(ta), float(td))
            score = macro_f1(y, rule.predict(feats), classes)
            if best is None or score > best[0]:
                best = (score, rule)
    assert best is not None
    return best[1], best[0]


# --- B2 -----------------------------------------------------------------------------------------


class SensorLSTM(nn.Module):
    """B2: one-direction LSTM over `[x_m, nan_m, mask_m]`, so it can run causally live.

    B3 is the same network with the vision stream (`n_features = S.DV`) in place of motion.
    Unavailable steps are zeroed and flagged; the window summary is the last hidden state
    concatenated with the mean of hidden states over available steps.
    """

    def __init__(
        self,
        n_classes: int,
        hidden: int = 64,
        layers: int = 1,
        dropout: float = 0.1,
        n_features: int = S.DM,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            2 * n_features + 1,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x_m: Tensor, nan_m: Tensor, mask_m: Tensor) -> Tensor:
        """`x_m [B, T, n_features]` normalized, NaN as 0; `nan_m` same shape; `mask_m [B, T]`."""
        m = mask_m[..., None].to(x_m.dtype)
        h, (h_n, _) = self.lstm(torch.cat([x_m * m, nan_m.to(x_m.dtype), m], dim=-1))
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.head(torch.cat([h_n[-1], pooled], dim=-1))
