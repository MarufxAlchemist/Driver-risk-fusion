import numpy as np
import pytest

from driverisk.evaluation.degrade_motion import (
    add_imu_noise,
    drop_imu_samples,
    rotate_imu_axes,
)


def test_zero_rotation_preserves_input():
    acc = np.array([[1.0, 2.0, 3.0]])
    rotated, _ = rotate_imu_axes(acc)

    np.testing.assert_allclose(rotated, acc)


def test_90_degree_z_rotation():
    acc = np.array([[1.0, 0.0, 0.0]])

    rotated, _ = rotate_imu_axes(acc, rotation_deg=(0, 0, 90))

    np.testing.assert_allclose(
        rotated,
        [[0.0, 1.0, 0.0]],
        atol=1e-7,
    )


def test_rotation_starts_at_selected_sample():
    acc = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    )

    rotated, _ = rotate_imu_axes(acc, start=1, rotation_deg=(0, 0, 90))

    np.testing.assert_allclose(rotated[0], acc[0])
    np.testing.assert_allclose(
        rotated[1:],
        [[0, 1, 0], [0, 1, 0]],
        atol=1e-7,
    )


def test_accelerometer_and_gyroscope_rotate_together():
    acc = np.array([[1.0, 0.0, 0.0]])
    gyro = np.array([[1.0, 0.0, 0.0]])

    acc_out, gyro_out = rotate_imu_axes(acc, gyro, rotation_deg=(0, 0, 90))

    np.testing.assert_allclose(acc_out, gyro_out)


def test_original_arrays_are_not_modified():
    acc = np.array([[1.0, 0.0, 0.0]])
    original = acc.copy()

    rotate_imu_axes(acc, rotation_deg=(0, 0, 90))

    np.testing.assert_array_equal(acc, original)


def test_invalid_acceleration_shape():
    with pytest.raises(ValueError):
        rotate_imu_axes(np.array([1.0, 2.0, 3.0]))


def test_invalid_start_index():
    acc = np.zeros((3, 3))

    with pytest.raises(ValueError):
        rotate_imu_axes(acc, start=5)


def test_noise_preserves_input_shape():
    acc = np.ones((100, 3))

    noisy, _ = add_imu_noise(acc, snr_db=20)

    assert noisy.shape == acc.shape


def test_noise_is_reproducible():
    acc = np.ones((100, 3))

    a, _ = add_imu_noise(acc, snr_db=10, seed=42)
    b, _ = add_imu_noise(acc, snr_db=10, seed=42)

    np.testing.assert_array_equal(a, b)


def test_noise_does_not_modify_original():
    acc = np.ones((100, 3))
    original = acc.copy()

    add_imu_noise(acc, snr_db=10)

    np.testing.assert_array_equal(acc, original)


def test_noise_preserves_nan_values():
    acc = np.ones((10, 3))
    acc[2, 1] = np.nan

    noisy, _ = add_imu_noise(acc)

    assert np.isnan(noisy[2, 1])


def test_noise_changes_acc_and_gyro():
    acc = np.ones((100, 3))
    gyro = np.ones((100, 3))

    acc_out, gyro_out = add_imu_noise(acc, gyro, snr_db=10, seed=42)

    assert not np.array_equal(acc_out, acc)
    assert not np.array_equal(gyro_out, gyro)


def test_random_dropout_preserves_shape():
    acc = np.ones((100, 3))

    dropped, _ = drop_imu_samples(acc, fraction=0.2, seed=42)

    assert dropped.shape == acc.shape
    assert np.isnan(dropped).any()


def test_dropout_removes_exact_fraction():
    acc = np.ones((100, 3))

    dropped, _ = drop_imu_samples(acc, fraction=0.2, seed=42)

    missing = np.isnan(dropped).all(axis=1)

    assert missing.sum() == 20


def test_contiguous_dropout_creates_one_gap():
    acc = np.ones((100, 3))

    dropped, _ = drop_imu_samples(acc, fraction=0.2, seed=42, contiguous=True)

    missing = np.isnan(dropped).all(axis=1)
    indices = np.flatnonzero(missing)

    assert len(indices) == 20
    assert np.all(np.diff(indices) == 1)


def test_dropout_is_reproducible():
    acc = np.ones((100, 3))

    a, _ = drop_imu_samples(acc, fraction=0.2, seed=42)
    b, _ = drop_imu_samples(acc, fraction=0.2, seed=42)

    np.testing.assert_array_equal(a, b)


def test_acc_and_gyro_dropout_together():
    acc = np.ones((100, 3))
    gyro = np.ones((100, 3))

    acc_out, gyro_out = drop_imu_samples(acc, gyro, fraction=0.2, seed=42)

    np.testing.assert_array_equal(
        np.isnan(acc_out),
        np.isnan(gyro_out),
    )


def test_invalid_dropout_fraction():
    acc = np.ones((10, 3))

    with pytest.raises(ValueError):
        drop_imu_samples(acc, fraction=1.5)


def test_90_degree_x_rotation():
    acc = np.array([[0.0, 1.0, 0.0]])

    rotated, _ = rotate_imu_axes(acc, rotation_deg=(90, 0, 0))

    np.testing.assert_allclose(
        rotated,
        [[0.0, 0.0, 1.0]],
        atol=1e-7,
    )


def test_90_degree_y_rotation():
    acc = np.array([[0.0, 0.0, 1.0]])

    rotated, _ = rotate_imu_axes(acc, rotation_deg=(0, 90, 0))

    np.testing.assert_allclose(
        rotated,
        [[1.0, 0.0, 0.0]],
        atol=1e-7,
    )


def test_rotation_starts_at_sample_2000():
    acc = np.zeros((2100, 3))
    acc[:, 0] = 1.0

    rotated, _ = rotate_imu_axes(
        acc,
        start=2000,
        rotation_deg=(0, 0, 90),
    )

    # Before sample 2000, values remain unchanged.
    np.testing.assert_allclose(rotated[:2000], acc[:2000])

    # From sample 2000 onward, the Z rotation is applied.
    np.testing.assert_allclose(
        rotated[2000:],
        [[0.0, 1.0, 0.0]] * 100,
        atol=1e-7,
    )
