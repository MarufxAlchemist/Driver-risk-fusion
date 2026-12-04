"""Leave-one-driver-out evaluation of the motion baselines B1 / B2 (docs/04 sections 2 and 4).

One fold = test driver, validation driver, training drivers, as in the split record
(`splits.lodo_folds`, fix F16). Rules from docs/04 section 1:

* normalization statistics from the fold's training drivers only;
* B2's epoch is chosen on the validation driver (best macro-F1), never on the test driver;
* B1's two thresholds are fitted on the training drivers (they are its parameters);
* metrics on the test driver once per fold.

Windows are cut once per fold with the `WindowDataset` rule and stacked into arrays, so an
epoch does not re-slice parquet data.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from driverisk.data import schema as S
from driverisk.data.datasets import WindowDataset, window_label
from driverisk.data.normalize import NormStats
from driverisk.evaluation import metrics as MX
from driverisk.models.baselines import SensorLSTM, fit_rule_baseline, rule_features
from driverisk.utils.seed import make_generator, set_seed

log = logging.getLogger(__name__)


@dataclass
class Windows:
    """Stacked windows of one driver selection. `x_m` is RAW (unnormalized, NaN kept)."""

    x_m: np.ndarray  # [N, T, 14] float32
    mask_m: np.ndarray  # [N, T] bool
    y: np.ndarray  # [N] int64 contract class ids, -1 unlabelled
    trip_id: np.ndarray  # [N] str
    norm: NormStats

    def __len__(self) -> int:
        return len(self.y)


def stack_windows(ds: WindowDataset) -> Windows:
    """All windows of `ds` with its window rule, as arrays (motion stream only)."""
    w, n = ds.window_steps, len(ds)
    x_m = np.empty((n, w, S.DM), np.float32)
    mask_m = np.empty((n, w), bool)
    y = np.empty(n, np.int64)
    trips = []
    for i, (k, s) in enumerate(ds.index):
        trip = ds.trips[k]
        x_m[i], mask_m[i] = trip.x_m[s : s + w], trip.mask_m[s : s + w]
        y[i] = window_label(trip.y_cls[s : s + w])
        trips.append(trip.trip_id)
    return Windows(x_m, mask_m, y, np.array(trips, dtype=object), ds.norm)


def fold_windows(
    dataset_dirs: Sequence[str | Path], fold: dict[str, Any]
) -> tuple[Windows, Windows, Windows]:
    """(train, val, test) windows of one fold; val and test use the training statistics."""
    train_ds = WindowDataset(dataset_dirs, "train", drivers=fold["train"])
    norm = train_ds.fit_norm_stats()
    out = [stack_windows(train_ds)]
    out[0].norm = norm
    for role in ("val", "test"):
        ds = WindowDataset(dataset_dirs, role, norm_stats=norm, drivers=[fold[role]])
        out.append(stack_windows(ds))
    return out[0], out[1], out[2]


def window_tensors(win: Windows) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nan = np.isnan(win.x_m)
    x = np.where(nan, 0.0, (win.x_m - win.norm.mean_m) / win.norm.std_m).astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(nan), torch.from_numpy(win.mask_m)


def _to_index(y: np.ndarray, classes: Sequence[int]) -> np.ndarray:
    lookup = {c: i for i, c in enumerate(classes)}
    return np.array([lookup.get(int(v), -1) for v in y], dtype=np.int64)


# --- evaluation ---------------------------------------------------------------------------------


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    trip_id: np.ndarray,
    classes: Sequence[int],
    probs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Window metrics (docs/04 3.1) plus trip-level accuracy by majority vote of windows.

    `probs [N, len(classes)]` (optional) gives ECE; its columns follow `classes`.
    """
    keep = y_true != S.UNLABELED
    per = MX.per_class_prf(y_true, y_pred, classes)
    out: dict[str, Any] = {
        "n_windows": int(keep.sum()),
        "macro_f1": MX.macro_f1(y_true, y_pred, classes),
        "balanced_accuracy": MX.balanced_accuracy(y_true, y_pred, classes),
        "per_class": {S.CLASSES[c]: v for c, v in per.items()},
        "confusion": MX.confusion_matrix(y_true, y_pred, classes).tolist(),
    }
    if probs is not None:
        out["ece"] = MX.expected_calibration_error(probs, _to_index(y_true, classes))
    trips_ok = []
    for tid in sorted(set(trip_id[keep].tolist())):
        sel = keep & (trip_id == tid)
        truth = np.bincount(y_true[sel]).argmax()
        votes = np.bincount(y_pred[sel], minlength=S.K_CLASSES)
        trips_ok.append(int(votes.argmax() == truth))
    out["trip_accuracy"] = float(np.mean(trips_ok)) if trips_ok else float("nan")
    out["n_trips"] = len(trips_ok)
    return out


# --- B1 -----------------------------------------------------------------------------------------


def run_rules_fold(
    train: Windows, test: Windows, classes: Sequence[int], n_grid: int
) -> dict[str, Any]:
    rule, train_f1 = fit_rule_baseline(
        rule_features(train.x_m, train.mask_m), train.y, n_grid, classes
    )
    pred = rule.predict(rule_features(test.x_m, test.mask_m))
    out = evaluate(test.y, pred, test.trip_id, classes)
    out.update(
        thr_aggressive=rule.thr_aggressive, thr_drowsy=rule.thr_drowsy, train_macro_f1=train_f1
    )
    return out


# --- B2 -----------------------------------------------------------------------------------------


def _predict(model: SensorLSTM, x, nan, mask, batch_size: int) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            sl = slice(i, i + batch_size)
            probs.append(torch.softmax(model(x[sl], nan[sl], mask[sl]), -1).numpy())
    return np.concatenate(probs) if probs else np.zeros((0, model.head[-1].out_features))


def train_sensor_lstm(
    train: Windows,
    val: Windows,
    classes: Sequence[int],
    cfg: dict[str, Any],
    seed: int,
) -> tuple[SensorLSTM, dict[str, Any]]:
    """Train B2 with class-weighted cross-entropy; keep the epoch with the best val macro-F1.

    `cfg`: hidden, layers, dropout, epochs, patience, batch_size, lr, weight_decay.
    """
    set_seed(seed)
    model = SensorLSTM(len(classes), cfg["hidden"], cfg["layers"], cfg["dropout"])
    x, nan, mask = window_tensors(train)
    y = _to_index(train.y, classes)
    keep = y >= 0
    if not keep.any():
        raise ValueError("no labelled training windows")
    counts = np.bincount(y[keep], minlength=len(classes)).astype(np.float64)
    weights = counts.sum() / (len(classes) * np.maximum(counts, 1.0))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    data = TensorDataset(x[keep], nan[keep], mask[keep], torch.from_numpy(y[keep]))
    loader = DataLoader(
        data, batch_size=cfg["batch_size"], shuffle=True, generator=make_generator(seed)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    vx, vnan, vmask = window_tensors(val)

    hist: dict[str, Any] = {"train_loss": [], "val_macro_f1": [], "class_weights": weights}
    best_f1, best_state, best_epoch, waited = -1.0, None, -1, 0
    for epoch in range(cfg["epochs"]):
        model.train()
        losses = []
        for bx, bnan, bmask, by in loader:
            loss = loss_fn(model(bx, bnan, bmask), by)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        vpred = np.asarray(classes)[_predict(model, vx, vnan, vmask, 1024).argmax(1)]
        f1 = MX.macro_f1(val.y, vpred, classes)
        hist["train_loss"].append(float(np.mean(losses)))
        hist["val_macro_f1"].append(f1)
        log.info("epoch %d loss %.4f val macro-F1 %.3f", epoch, hist["train_loss"][-1], f1)
        if f1 > best_f1:
            best_f1, best_state, best_epoch, waited = (
                f1,
                copy.deepcopy(model.state_dict()),
                epoch,
                0,
            )
        else:
            waited += 1
            if waited >= cfg["patience"]:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    hist.update(best_epoch=best_epoch, best_val_macro_f1=best_f1, epochs_run=epoch + 1)
    return model, hist


def run_lstm_fold(
    train: Windows,
    val: Windows,
    test: Windows,
    classes: Sequence[int],
    cfg: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    model, hist = train_sensor_lstm(train, val, classes, cfg, seed)
    x, nan, mask = window_tensors(test)
    probs = _predict(model, x, nan, mask, 1024)
    pred = np.asarray(classes)[probs.argmax(1)] if len(probs) else np.zeros(0, np.int64)
    out = evaluate(test.y, pred, test.trip_id, classes, probs)
    out.update(
        best_epoch=hist["best_epoch"],
        epochs_run=hist["epochs_run"],
        val_macro_f1=hist["best_val_macro_f1"],
        n_params=sum(p.numel() for p in model.parameters()),
    )
    return out
