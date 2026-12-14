"""Train and evaluate the Stage 1 LSTM autoencoder per leave-one-driver-out fold (P2-B2).

* Training uses only the training drivers' `normal` windows.
* The epoch is chosen by reconstruction loss on the validation driver's `normal` windows: no
  abnormal label is used for training or model selection, so the AUROCs below are an honest
  test of "error separates normal from abnormal".
* AUROC (`metrics.roc_auc`) of the window error on the validation and the test driver, for
  normal vs aggressive, normal vs drowsy and normal vs either.
* Reference scores without any learning, on the same windows: the largest |acc_long| or
  |acc_lat| (B1's aggressive feature) and the mean `speed_var_5s`. The AE is only useful if it
  beats them or adds something they miss.
"""

from __future__ import annotations

import copy
import logging
import warnings
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from driverisk.data import schema as S
from driverisk.evaluation.metrics import roc_auc
from driverisk.models.baselines import rule_features
from driverisk.models.lstm_autoencoder import LSTMAutoencoder, masked_mse, window_errors
from driverisk.training.lodo import Windows, window_tensors
from driverisk.utils.seed import make_generator, set_seed

log = logging.getLogger(__name__)

NORMAL = S.CLASS_TO_ID["normal"]
ABNORMAL: dict[str, tuple[int, ...]] = {
    "aggressive": (S.CLASS_TO_ID["aggressive"],),
    "drowsy": (S.CLASS_TO_ID["drowsy"],),
    "abnormal": (S.CLASS_TO_ID["aggressive"], S.CLASS_TO_ID["drowsy"]),
}
_I_SPEED_VAR = S.MOTION_NAMES.index("speed_var_5s")


def _subset(win: Windows, keep: np.ndarray) -> Windows:
    return Windows(
        win.x[keep], win.mask[keep], win.y[keep], win.trip_id[keep], win.norm, win.stream
    )


def score_windows(model: LSTMAutoencoder, win: Windows, batch_size: int = 1024) -> np.ndarray:
    """Reconstruction error per window `[N]` (NaN where a window has no valid entry)."""
    model.eval()
    x, nan, mask = window_tensors(win)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            sl = slice(i, i + batch_size)
            out.append(window_errors(model(x[sl], nan[sl], mask[sl]), x[sl], nan[sl], mask[sl]))
    return torch.cat(out).numpy() if out else np.zeros(0)


def reference_scores(win: Windows) -> dict[str, np.ndarray]:
    """Scores that need no training, for comparison with the AE error."""
    masked = np.where(win.mask, win.x[..., _I_SPEED_VAR], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        speed_var = np.nanmean(masked, axis=1)
    return {
        "max_abs_acc": rule_features(win.x, win.mask)[:, 0],
        "mean_speed_var": speed_var,
    }


def aurocs(score: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """AUROC of `score` for normal (0) against each abnormal group (1); other windows skipped."""
    out = {}
    for name, ids in ABNORMAL.items():
        target = np.where(y == NORMAL, 0, np.where(np.isin(y, ids), 1, -1))
        out[name] = roc_auc(target, score)
    return out


def train_autoencoder(
    train: Windows, val: Windows, cfg: dict[str, Any], seed: int
) -> tuple[LSTMAutoencoder, dict[str, Any]]:
    """`cfg`: hidden, latent, epochs, patience, batch_size, lr, weight_decay."""
    set_seed(seed)
    tr, va = _subset(train, train.y == NORMAL), _subset(val, val.y == NORMAL)
    if not len(tr) or not len(va):
        raise ValueError("the autoencoder needs normal windows in training and validation")
    model = LSTMAutoencoder(cfg["hidden"], cfg["latent"])
    loader = DataLoader(
        TensorDataset(*window_tensors(tr)),
        batch_size=cfg["batch_size"],
        shuffle=True,
        generator=make_generator(seed),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    hist: dict[str, Any] = {"train_loss": [], "val_loss": [], "n_train": len(tr), "n_val": len(va)}
    best, best_state, best_epoch, waited = float("inf"), None, -1, 0
    for epoch in range(cfg["epochs"]):
        model.train()
        losses = []
        for x, nan, mask in loader:
            loss = masked_mse(model(x, nan, mask), x, nan, mask)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val_loss = float(np.nanmean(score_windows(model, va)))
        hist["train_loss"].append(float(np.mean(losses)))
        hist["val_loss"].append(val_loss)
        log.info("epoch %d train %.4f val %.4f", epoch, hist["train_loss"][-1], val_loss)
        if val_loss < best:
            best, best_state, best_epoch, waited = (
                val_loss,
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
    hist.update(best_epoch=best_epoch, best_val_loss=best, epochs_run=epoch + 1)
    return model, hist


def run_ae_fold(
    train: Windows, val: Windows, test: Windows, cfg: dict[str, Any], seed: int
) -> dict[str, Any]:
    model, hist = train_autoencoder(train, val, cfg, seed)
    out: dict[str, Any] = {
        "best_epoch": hist["best_epoch"],
        "epochs_run": hist["epochs_run"],
        "val_normal_loss": hist["best_val_loss"],
        "n_params": sum(p.numel() for p in model.parameters()),
        "n_train_normal": hist["n_train"],
    }
    for role, win in (("val", val), ("test", test)):
        err = score_windows(model, win)
        out[f"{role}_ae"] = aurocs(err, win.y)
        out[f"{role}_mean_error"] = {
            S.CLASSES[c]: float(np.nanmean(err[win.y == c]))
            for c in (0, 1, 2)
            if (win.y == c).any()
        }
    out["test_reference"] = {name: aurocs(s, test.y) for name, s in reference_scores(test).items()}
    return out
