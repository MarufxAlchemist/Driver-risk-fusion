"""How much past context does a motion model need? Longer windows vs averaged predictions.

A candidate is (window_s, smooth_s): the B2 network on windows of `window_s` seconds, its class
probabilities averaged over the decisions of the last `smooth_s` seconds (1 decision per second;
`smooth_s = 1` means no averaging). Everything is causal: a decision at time t uses
`window_s + smooth_s - 1` seconds before t at most.

Every candidate is judged on the SAME decision times: those with at least `history_s` seconds of
trip behind them, where `history_s` is the same for all. Otherwise longer contexts would be
compared on fewer, different windows.

Meant for trip-level labels (UAH): a window's label is the majority over the whole window, so with
labels that change inside a trip, different window lengths would also have different targets.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from driverisk.data import schema as S
from driverisk.data.datasets import WindowDataset
from driverisk.evaluation import metrics as MX
from driverisk.training import lodo as L

STRIDE_S = S.STRIDE_STEPS * S.STEP_S


def decision_times(win: L.Windows) -> np.ndarray:
    """End time (s) of every window in its trip; windows are in trip order, one per stride."""
    k = np.zeros(len(win), np.int64)
    for tid in dict.fromkeys(win.trip_id.tolist()):
        sel = np.flatnonzero(win.trip_id == tid)
        k[sel] = np.arange(len(sel))
    return (k * S.STRIDE_STEPS + win.x.shape[1]) * S.STEP_S


def smooth_causal(probs: np.ndarray, trip_id: np.ndarray, n: int) -> np.ndarray:
    """Mean of the last `n` rows (fewer at a trip's start), never across trips."""
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    out = np.empty_like(probs, dtype=np.float64)
    for tid in dict.fromkeys(trip_id.tolist()):
        sel = np.flatnonzero(trip_id == tid)
        c = np.vstack([np.zeros(probs.shape[1]), np.cumsum(probs[sel], axis=0, dtype=np.float64)])
        hi = np.arange(1, len(sel) + 1)
        lo = np.maximum(hi - n, 0)
        out[sel] = (c[hi] - c[lo]) / (hi - lo)[:, None]
    return out


def fold_windows_of(dirs: Sequence[Path], fold: dict[str, Any], window_s: int) -> list[L.Windows]:
    """(train, val, test) with windows of `window_s` seconds; training statistics only."""
    steps = round(window_s / S.STEP_S)
    train = WindowDataset(dirs, "train", drivers=fold["train"], window_steps=steps)
    norm = train.fit_norm_stats()
    train.norm = norm
    out = [L.stack_windows(train)]
    for role in ("val", "test"):
        ds = WindowDataset(
            dirs, role, norm_stats=norm, drivers=[fold[role]], window_steps=steps
        )  # fmt: skip
        out.append(L.stack_windows(ds))
    return out


def _probs(model, win: L.Windows) -> np.ndarray:
    return L._predict(model, *L.window_tensors(win), 512)


def context_fold(
    dirs: Sequence[Path],
    fold: dict[str, Any],
    classes: Sequence[int],
    cfg: dict[str, Any],
    candidates: Sequence[tuple[int, int]],
    reference: tuple[int, int],
    history_s: float,
    seeds: Sequence[int],
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    """One fold: the validation driver chooses (window_s, smooth_s), then the test driver is
    scored with the chosen candidate and with the fixed `reference` candidate."""
    candidates = [tuple(c) for c in candidates]
    if tuple(reference) not in candidates:
        raise ValueError("the reference must be one of the candidates")
    for w, s in candidates:
        if w + s - 1 > history_s:
            raise ValueError(f"candidate {(w, s)} needs more than {history_s} s of history")
    ids = np.asarray(classes)
    val_f1: dict[tuple[int, int], float] = {}
    models: dict[int, dict[int, Any]] = {}
    tests: dict[int, L.Windows] = {}
    epochs: dict[int, list[int]] = {}
    for w in sorted({c[0] for c in candidates}):
        train, val, tests[w] = fold_windows_of(dirs, fold, w)
        models[w], probs = {}, {}
        for s in seeds:
            path = checkpoint_dir / f"w{w}_s{s}.pt" if checkpoint_dir is not None else None
            model, hist = L._train_or_resume(train, val, classes, cfg, s, path)
            models[w][s], probs[s] = model, _probs(model, val)
            epochs.setdefault(w, []).append(int(hist["best_epoch"]))
        keep = decision_times(val) >= history_s - 1e-6
        for c in candidates:
            if c[0] == w:
                f1 = []
                for s in seeds:
                    p = smooth_causal(probs[s], val.trip_id, round(c[1] / STRIDE_S))
                    f1.append(MX.macro_f1(val.y[keep], ids[p[keep].argmax(1)], classes))
                val_f1[c] = float(np.mean(f1))
    chosen = max(candidates, key=lambda c: val_f1[c])  # ties: the earlier candidate

    def score(c: tuple[int, int]) -> dict[int, dict[str, Any]]:
        win = tests[c[0]]
        keep = decision_times(win) >= history_s - 1e-6
        out = {}
        for s in seeds:
            p = smooth_causal(_probs(models[c[0]][s], win), win.trip_id, round(c[1] / STRIDE_S))
            out[s] = L.evaluate(
                win.y[keep], ids[p[keep].argmax(1)], win.trip_id[keep], classes, p[keep]
            )
        return out

    return {
        "chosen": list(chosen),
        "val_f1": {f"{w}+{s}": val_f1[(w, s)] for w, s in candidates},
        "best_epochs": {str(w): e for w, e in epochs.items()},
        "test_chosen": score(chosen),
        "test_reference": score(tuple(reference)),
    }
