"""Raw IMU degradation helpers for motion robustness experiments."""

from __future__ import annotations

import numpy as np


def rotate_imu_axes(
    acc: np.ndarray,
    gyro: np.ndarray | None = None,
    *,
    start: int = 0,
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray | None]:
    """Rotate raw IMU axes from a selected sample onward."""

    acc = np.asarray(acc, dtype=np.float64)

    if acc.ndim != 2 or acc.shape[1] != 3:
        raise ValueError("acc must have shape (N, 3)")

    if isinstance(start, (bool, np.bool_)) or not isinstance(start, (int, np.integer)):
        raise ValueError("start must be an integer")

    if not 0 <= start <= len(acc):
        raise ValueError("start must be between 0 and len(acc)")

    rotation_deg = np.asarray(rotation_deg, dtype=np.float64)

    if rotation_deg.shape != (3,) or not np.isfinite(rotation_deg).all():
        raise ValueError("rotation_deg must contain exactly three finite values")

    gyro_out = None

    if gyro is not None:
        gyro = np.asarray(gyro, dtype=np.float64)

        if gyro.shape != acc.shape:
            raise ValueError("gyro must have the same shape as acc")

        gyro_out = gyro.copy()

    ax, ay, az = np.deg2rad(rotation_deg)

    rx = np.array(
        [
            [1, 0, 0],
            [0, np.cos(ax), -np.sin(ax)],
            [0, np.sin(ax), np.cos(ax)],
        ]
    )

    ry = np.array(
        [
            [np.cos(ay), 0, np.sin(ay)],
            [0, 1, 0],
            [-np.sin(ay), 0, np.cos(ay)],
        ]
    )

    rz = np.array(
        [
            [np.cos(az), -np.sin(az), 0],
            [np.sin(az), np.cos(az), 0],
            [0, 0, 1],
        ]
    )

    rotation = rz @ ry @ rx

    acc_out = acc.copy()
    acc_out[start:] = acc[start:] @ rotation.T

    if gyro_out is not None:
        gyro_out[start:] = gyro_out[start:] @ rotation.T

    return acc_out, gyro_out


def add_imu_noise(
    acc: np.ndarray,
    gyro: np.ndarray | None = None,
    *,
    snr_db: float = 20.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Add Gaussian noise to raw accelerometer and gyroscope readings.

    Noise is generated independently for each axis.
    NaN values are preserved. Original arrays are not modified.
    """
    if not np.isfinite(snr_db):
        raise ValueError("snr_db must be finite")

    rng = np.random.default_rng(seed)

    if gyro is not None:
        gyro = np.asarray(gyro, dtype=np.float64)

        if gyro.shape != np.asarray(acc).shape:
            raise ValueError("gyro must have the same shape as acc")

    def noisy_copy(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)

        if values.ndim != 2 or values.shape[1] != 3:
            raise ValueError("IMU input must have shape (N, 3)")

        out = values.copy()

        for axis in range(3):
            valid = np.isfinite(values[:, axis])

            if not valid.any():
                continue

            signal_power = np.mean(values[valid, axis] ** 2)

            if signal_power == 0:
                continue

            noise_power = signal_power / (10 ** (snr_db / 10))
            noise = rng.normal(
                0.0,
                np.sqrt(noise_power),
                size=valid.sum(),
            )

            out[valid, axis] += noise

        return out

    acc_out = noisy_copy(acc)
    gyro_out = noisy_copy(gyro) if gyro is not None else None

    return acc_out, gyro_out


def drop_imu_samples(
    acc: np.ndarray,
    gyro: np.ndarray | None = None,
    *,
    fraction: float = 0.1,
    seed: int = 0,
    contiguous: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Simulate random or continuous IMU sample loss.

    Missing samples are represented by NaN.
    Original arrays and sample timestamps are not modified.
    """
    acc = np.asarray(acc, dtype=np.float64)

    if acc.ndim != 2 or acc.shape[1] != 3:
        raise ValueError("acc must have shape (N, 3)")

    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between 0 and 1")

    gyro_out = None

    if gyro is not None:
        gyro = np.asarray(gyro, dtype=np.float64)

        if gyro.shape != acc.shape:
            raise ValueError("gyro must have the same shape as acc")

        gyro_out = gyro.copy()

    acc_out = acc.copy()

    n = len(acc)
    n_drop = int(round(n * fraction))

    if n_drop == 0:
        return acc_out, gyro_out

    if contiguous:
        start = int(np.random.default_rng(seed).integers(0, n - n_drop + 1))
        dropped = np.arange(start, start + n_drop)
    else:
        rng = np.random.default_rng(seed)
        dropped = rng.choice(n, size=n_drop, replace=False)

    acc_out[dropped] = np.nan

    if gyro_out is not None:
        gyro_out[dropped] = np.nan

    return acc_out, gyro_out
