"""Per-driver score baselines with global shrinkage and cautious online updates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DriverStats:
    """Unshrunk statistics collected during a driver's calibration."""

    n: int
    mean: float
    std: float


class PersonalBaseline:
    """Normalize anomaly scores using a driver's calibrated normal behaviour."""

    def __init__(
        self,
        global_mean: float,
        global_std: float,
        n0: float = 20.0,
        update_rate: float = 0.01,
        min_std: float = 1e-6,
    ) -> None:
        if not np.isfinite(global_mean):
            raise ValueError("global_mean must be finite")
        if not np.isfinite(global_std) or global_std < 0:
            raise ValueError("global_std must be finite and non-negative")
        if n0 <= 0:
            raise ValueError("n0 must be positive")
        if not 0 < update_rate <= 1:
            raise ValueError("update_rate must be in (0, 1]")
        if min_std <= 0:
            raise ValueError("min_std must be positive")

        self.global_mean = float(global_mean)
        self.global_std = max(float(global_std), min_std)
        self.n0 = float(n0)
        self.update_rate = float(update_rate)
        self.min_std = float(min_std)
        self.drivers: dict[str, DriverStats] = {}

    def calibrate(self, driver_id: str, scores: np.ndarray) -> None:
        """Fit a driver's baseline from normal calibration scores."""
        values = np.asarray(scores, dtype=float).ravel()
        values = values[np.isfinite(values)]

        if not driver_id:
            raise ValueError("driver_id must not be empty")
        if not len(values):
            raise ValueError("calibration requires at least one finite score")

        self.drivers[driver_id] = DriverStats(
            n=len(values),
            mean=float(np.mean(values)),
            std=max(float(np.std(values)), self.min_std),
        )

    def parameters(self, driver_id: str) -> tuple[float, float]:
        """Return the driver's mean and spread, shrunk towards global values."""
        if driver_id not in self.drivers:
            return self.global_mean, self.global_std

        stats = self.drivers[driver_id]
        weight = stats.n / (stats.n + self.n0)

        mean = weight * stats.mean + (1.0 - weight) * self.global_mean
        std = weight * stats.std + (1.0 - weight) * self.global_std

        return float(mean), max(float(std), self.min_std)

    def score(self, driver_id: str, scores: np.ndarray) -> np.ndarray:
        """Convert raw anomaly scores into personalized standardized scores."""
        mean, std = self.parameters(driver_id)
        return (np.asarray(scores, dtype=float) - mean) / std

    def update(
        self,
        driver_id: str,
        score: float,
        *,
        alert_active: bool,
    ) -> bool:
        """Slowly adapt after calibration; never update during an active alert.

        Returns True if the baseline was updated.
        """
        if alert_active or not np.isfinite(score):
            return False
        if driver_id not in self.drivers:
            return False

        stats = self.drivers[driver_id]
        alpha = self.update_rate

        delta = float(score) - stats.mean
        stats.mean += alpha * delta

        variance = stats.std**2
        variance = (1.0 - alpha) * (variance + alpha * delta**2)
        stats.std = max(float(np.sqrt(variance)), self.min_std)

        return True
