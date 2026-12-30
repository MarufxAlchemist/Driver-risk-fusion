"""Tests for personal driver baselines."""

import numpy as np
import pytest

from driverisk.personalization.baseline import PersonalBaseline


def make_baseline() -> PersonalBaseline:
    return PersonalBaseline(
        global_mean=10.0,
        global_std=2.0,
        n0=20,
        update_rate=0.01,
    )


def test_unknown_driver_uses_global_baseline() -> None:
    baseline = make_baseline()

    assert baseline.parameters("unknown") == (10.0, 2.0)


def test_small_calibration_sample_is_shrunk_toward_global() -> None:
    baseline = make_baseline()
    baseline.calibrate("d01", np.array([20.0]))

    mean, std = baseline.parameters("d01")

    # One calibration window should have limited influence.
    assert 10.0 < mean < 20.0
    assert 0.0 < std < 2.0


def test_more_calibration_windows_reduce_shrinkage() -> None:
    baseline = make_baseline()

    baseline.calibrate("few", np.array([20.0]))
    baseline.calibrate("many", np.full(100, 20.0))

    few_mean, _ = baseline.parameters("few")
    many_mean, _ = baseline.parameters("many")

    assert abs(many_mean - 20.0) < abs(few_mean - 20.0)


def test_calibration_ignores_non_finite_scores() -> None:
    baseline = make_baseline()
    baseline.calibrate("d01", np.array([2.0, np.nan, 4.0, np.inf]))

    assert baseline.drivers["d01"].n == 2
    assert baseline.drivers["d01"].mean == pytest.approx(3.0)


def test_personal_score_uses_shrunk_parameters() -> None:
    baseline = make_baseline()
    baseline.calibrate("d01", np.array([10.0, 10.0]))

    scores = baseline.score("d01", np.array([10.0, 12.0]))

    assert scores[0] == pytest.approx(0.0)
    assert scores[1] > 0.0


def test_update_changes_baseline_slowly() -> None:
    baseline = make_baseline()
    baseline.calibrate("d01", np.array([2.0, 4.0, 6.0]))

    original_mean = baseline.drivers["d01"].mean

    updated = baseline.update("d01", 10.0, alert_active=False)

    assert updated is True
    assert baseline.drivers["d01"].mean > original_mean
    assert baseline.drivers["d01"].mean == pytest.approx(
        original_mean + 0.01 * (10.0 - original_mean)
    )


def test_update_is_frozen_during_alert() -> None:
    baseline = make_baseline()
    baseline.calibrate("d01", np.array([2.0, 4.0, 6.0]))

    original_mean = baseline.drivers["d01"].mean
    original_std = baseline.drivers["d01"].std

    updated = baseline.update("d01", 10.0, alert_active=True)

    assert updated is False
    assert baseline.drivers["d01"].mean == original_mean
    assert baseline.drivers["d01"].std == original_std


def test_update_ignores_unknown_driver_and_non_finite_score() -> None:
    baseline = make_baseline()

    assert baseline.update("unknown", 5.0, alert_active=False) is False

    baseline.calibrate("d01", np.array([2.0, 4.0]))
    original_mean = baseline.drivers["d01"].mean

    assert baseline.update("d01", np.nan, alert_active=False) is False
    assert baseline.drivers["d01"].mean == original_mean


def test_calibration_rejects_empty_finite_scores() -> None:
    baseline = make_baseline()

    with pytest.raises(ValueError):
        baseline.calibrate("d01", np.array([np.nan, np.inf]))
