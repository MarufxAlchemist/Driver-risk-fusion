"""Leave-one-driver-out evaluation of the baselines B1, B2 (motion) and B3 (vision), docs/04.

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
from torch.utils.data import DataLoader, Dataset, TensorDataset

from driverisk.data import schema as S
from driverisk.data.augment import AugmentConfig, Augmenter
from driverisk.data.datasets import WindowDataset, window_label
from driverisk.data.normalize import NormStats
from driverisk.data.relative import relative_vision
from driverisk.evaluation import metrics as MX
from driverisk.models.baselines import SensorLSTM, fit_rule_baseline, rule_features
from driverisk.utils.seed import make_generator, set_seed

log = logging.getLogger(__name__)


@dataclass
class Windows:
    """Stacked windows of one driver selection, one stream. `x` is RAW (unnormalized, NaN kept)."""

    x: np.ndarray  # [N, T, 14] motion or [N, T, 16] vision, float32
    mask: np.ndarray  # [N, T] bool
    y: np.ndarray  # [N] int64 contract class ids, -1 unlabelled
    trip_id: np.ndarray  # [N] str
    norm: NormStats
    stream: str = "motion"  # or "vision"

    def __len__(self) -> int:
        return len(self.y)


def stack_windows(ds: WindowDataset, stream: str = "motion") -> Windows:
    """All windows of `ds` with its window rule, as arrays of one stream."""
    if stream not in ("motion", "vision"):
        raise ValueError(f"stream must be 'motion' or 'vision', got {stream!r}")
    vision = stream == "vision"
    w, n = ds.window_steps, len(ds)
    x = np.empty((n, w, S.DV if vision else S.DM), np.float32)
    mask = np.empty((n, w), bool)
    y = np.empty(n, np.int64)
    trips = []
    for i, (k, s) in enumerate(ds.index):
        trip = ds.trips[k]
        tx, tm = (trip.x_v, trip.mask_v) if vision else (trip.x_m, trip.mask_m)
        x[i], mask[i] = tx[s : s + w], tm[s : s + w]
        y[i] = window_label(trip.y_cls[s : s + w])
        trips.append(trip.trip_id)
    return Windows(x, mask, y, np.array(trips, dtype=object), ds.norm, stream)


def fold_windows(
    dataset_dirs: Sequence[str | Path],
    fold: dict[str, Any],
    stream: str = "motion",
    relative: bool = False,
) -> tuple[Windows, Windows, Windows]:
    """(train, val, test) windows of one fold; val and test use the training statistics.

    `relative` (vision only) first makes every trip's features relative to its own running
    baseline (`data.relative`), so the training statistics are those of the relative features.
    """
    if relative and stream != "vision":
        raise ValueError("relative features exist for the vision stream only")

    def prepare(ds: WindowDataset) -> WindowDataset:
        if relative:
            for trip in ds.trips:
                trip.x_v = relative_vision(trip.x_v, trip.mask_v)
        return ds

    train_ds = prepare(WindowDataset(dataset_dirs, "train", drivers=fold["train"]))
    norm = train_ds.fit_norm_stats()
    out = [stack_windows(train_ds, stream)]
    out[0].norm = norm
    for role in ("val", "test"):
        ds = WindowDataset(dataset_dirs, role, norm_stats=norm, drivers=[fold[role]])
        out.append(stack_windows(prepare(ds), stream))
    return out[0], out[1], out[2]


def window_tensors(win: Windows) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nan = np.isnan(win.x)
    vision = win.stream == "vision"
    mean = win.norm.mean_v if vision else win.norm.mean_m
    std = win.norm.std_v if vision else win.norm.std_m
    x = np.where(nan, 0.0, (win.x - mean) / std).astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(nan), torch.from_numpy(win.mask)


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
    rule, train_f1 = fit_rule_baseline(rule_features(train.x, train.mask), train.y, n_grid, classes)
    pred = rule.predict(rule_features(test.x, test.mask))
    out = evaluate(test.y, pred, test.trip_id, classes)
    out.update(
        thr_aggressive=rule.thr_aggressive, thr_drowsy=rule.thr_drowsy, train_macro_f1=train_f1
    )
    return out


# --- B2 -----------------------------------------------------------------------------------------


class _AugmentedWindows(Dataset):
    """Training windows passed through `data.augment.Augmenter` one at a time (motion only).

    The augmenter expects a full sample, so empty vision tensors ride along and are dropped.
    """

    def __init__(self, x, nan, mask, y, norm: NormStats, cfg: AugmentConfig, seed: int) -> None:
        self.x, self.nan, self.mask, self.y = x, nan, mask, y
        self.aug = Augmenter(norm, cfg, seed)
        t = x.shape[1]
        self._v = torch.zeros(t, S.DV)
        self._nan_v = torch.ones(t, S.DV, dtype=torch.bool)
        self._mask_v = torch.zeros(t, dtype=torch.bool)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        out = self.aug(
            {
                "x_m": self.x[i], "nan_m": self.nan[i], "mask_m": self.mask[i],
                "x_v": self._v, "nan_v": self._nan_v, "mask_v": self._mask_v,
            }
        )  # fmt: skip
        return out["x_m"], out["nan_m"], out["mask_m"], self.y[i]


def augment_config(spec: dict[str, Any] | None) -> AugmentConfig | None:
    """`cfg["augment"]` -> motion-only `AugmentConfig` (vision operations off), or None."""
    if not spec:
        return None
    return AugmentConfig(
        motion_jitter_sigma=float(spec.get("jitter_sigma", 0.05)),
        motion_scale_range=tuple(spec.get("scale_range", (0.9, 1.1))),
        motion_rotation_deg=float(spec.get("rotation_deg", 5.0)),
        vision_jitter_sigma=0.0,
        face_drop_prob=0.0,
    )


def _build(n_features: int, n_classes: int, cfg: dict[str, Any]) -> SensorLSTM:
    return SensorLSTM(n_classes, cfg["hidden"], cfg["layers"], cfg["dropout"], n_features)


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

    `cfg`: hidden, layers, dropout, epochs, patience, batch_size, lr, weight_decay; optional
    `augment` (dict for `augment_config`, training windows only) and `label_smoothing`.
    """
    set_seed(seed)
    x, nan, mask = window_tensors(train)
    model = _build(x.shape[-1], len(classes), cfg)
    y = _to_index(train.y, classes)
    keep = y >= 0
    if not keep.any():
        raise ValueError("no labelled training windows")
    counts = np.bincount(y[keep], minlength=len(classes)).astype(np.float64)
    weights = counts.sum() / (len(classes) * np.maximum(counts, 1.0))
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32),
        label_smoothing=float(cfg.get("label_smoothing", 0.0)),
    )
    aug = augment_config(cfg.get("augment"))
    if aug is not None and train.stream != "motion":
        raise ValueError("`augment` holds motion operations only")
    tensors = (x[keep], nan[keep], mask[keep], torch.from_numpy(y[keep]))
    data = (
        TensorDataset(*tensors)
        if aug is None
        else _AugmentedWindows(*tensors, train.norm, aug, seed)
    )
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
    return _test_result(model, hist, test, classes)


def _test_result(
    model: SensorLSTM, hist: dict[str, Any], test: Windows, classes: Sequence[int]
) -> dict[str, Any]:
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


def _train_or_resume(
    train: Windows,
    val: Windows,
    classes: Sequence[int],
    cfg: dict[str, Any],
    seed: int,
    path: Path | None,
) -> tuple[SensorLSTM, dict[str, Any]]:
    """`train_sensor_lstm`, or the finished training saved at `path` if there is one.

    The file appears only once a training is complete (written beside it, then renamed), so an
    interrupted training is redone from its start with the same seed.
    """
    if path is not None and path.is_file():
        saved = torch.load(path, weights_only=True)
        model = _build(train.x.shape[-1], len(classes), cfg)
        model.load_state_dict(saved["state"])
        return model, saved["hist"]
    model, hist = train_sensor_lstm(train, val, classes, cfg, seed)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        kept = {
            "best_epoch": int(hist["best_epoch"]),
            "epochs_run": int(hist["epochs_run"]),
            "best_val_macro_f1": float(hist["best_val_macro_f1"]),
        }
        tmp = path.with_suffix(".tmp")
        torch.save({"state": model.state_dict(), "hist": kept}, tmp)
        tmp.replace(path)
    return model, hist


def tune_and_test_fold(
    train: Windows,
    val: Windows,
    test: Windows,
    classes: Sequence[int],
    candidates: dict[str, dict[str, Any]],
    seeds: Sequence[int],
    checkpoint_dir: Path | None = None,
    keep_predictions: bool = False,
) -> dict[str, Any]:
    """Nested selection inside one fold: choose a B2 setting on the validation driver only.

    Every candidate is trained with every seed; its score is the mean over seeds of the best
    validation macro-F1. The highest score wins (ties: the earlier candidate). Only the chosen
    candidate's models are evaluated on the test driver, so no test number of a rejected
    candidate exists. `checkpoint_dir` (optional; one folder per fold and setting) keeps finished
    trainings so an interrupted study resumes instead of starting again. `keep_predictions` adds
    the chosen models' test predictions (class ids per window) as `pred`.
    """
    if not candidates:
        raise ValueError("no candidates to choose from")
    trained: dict[tuple[str, int], tuple[SensorLSTM, dict[str, Any]]] = {}
    val_scores: dict[str, float] = {}
    for name, cfg in candidates.items():
        for s in seeds:
            path = checkpoint_dir / f"{name}_s{s}.pt" if checkpoint_dir is not None else None
            trained[(name, s)] = _train_or_resume(train, val, classes, cfg, s, path)
        val_scores[name] = float(
            np.mean([trained[(name, s)][1]["best_val_macro_f1"] for s in seeds])
        )
        log.info("candidate %s: mean val macro-F1 %.3f", name, val_scores[name])
    chosen = max(val_scores, key=lambda n: val_scores[n])  # max keeps the first of ties
    per_seed = {}
    for s in seeds:
        model, hist = trained[(chosen, s)]
        per_seed[s] = _test_result(model, hist, test, classes)
        if keep_predictions:
            probs = _predict(model, *window_tensors(test), 1024)
            per_seed[s]["pred"] = np.asarray(classes)[probs.argmax(1)].tolist()
    return {"chosen": chosen, "val_scores": val_scores, "per_seed": per_seed}
