"""卡尔曼滤波单元测试（ByteTrack 8 维状态 [cx, cy, a, h, vcx, vcy, va, vh]）。"""

from __future__ import annotations

import numpy as np
import pytest

from face_access.infrastructure.tracking.kalman import (
    KalmanFilter,
    xyah_to_xyxy,
    xyxy_to_xyah,
)


def test_xyxy_to_xyah_conversion() -> None:
    result = xyxy_to_xyah((10.0, 20.0, 50.0, 100.0))
    assert result.shape == (4,)
    # cx=30, cy=60, a=40/80=0.5, h=80
    assert result == pytest.approx([30.0, 60.0, 0.5, 80.0])


def test_xyah_to_xyxy_roundtrip() -> None:
    bbox = np.array([12.0, 34.0, 112.0, 134.0])
    xyah = xyxy_to_xyah(bbox)
    restored = xyah_to_xyxy(xyah)
    assert restored == pytest.approx(bbox)


@pytest.mark.parametrize(
    "bad_bbox",
    [
        (10.0, 10.0, 10.0, 50.0),  # 宽为 0
        (10.0, 50.0, 40.0, 50.0),  # 高为 0
        (10.0, 20.0, 5.0, 30.0),  # 宽为负
        (0.0, 0.0, float("nan"), 10.0),  # 非有限
        (0.0, 0.0, 10.0),  # 长度不足
    ],
)
def test_invalid_bbox_rejected_by_conversion(bad_bbox: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        xyxy_to_xyah(bad_bbox)  # type: ignore[arg-type]


def test_xyah_to_xyxy_rejects_non_positive_scale() -> None:
    with pytest.raises(ValueError):
        xyah_to_xyxy(np.array([10.0, 10.0, 1.0, 0.0]))
    with pytest.raises(ValueError):
        xyah_to_xyxy(np.array([10.0, 10.0, 0.0, 10.0]))
    with pytest.raises(ValueError):
        xyah_to_xyxy(np.array([np.nan, 10.0, 1.0, 10.0]))


def test_initiate_shapes_and_values() -> None:
    kf = KalmanFilter()
    measurement = xyxy_to_xyah((0.0, 0.0, 40.0, 80.0))
    mean, covariance = kf.initiate(measurement)

    assert mean.shape == (8,)
    assert covariance.shape == (8, 8)
    assert mean[:4] == pytest.approx(measurement)
    assert mean[4:] == pytest.approx(np.zeros(4))
    assert covariance == pytest.approx(covariance.T)
    # 协方差正定
    assert np.all(np.linalg.eigvalsh(covariance) > 0)


def test_predict_constant_velocity_error_is_small() -> None:
    """匀速运动目标：用前 10 帧观测更新后预测下一帧，位置误差应在阈值内。"""
    kf = KalmanFilter()
    # 真值：cx 每帧 +20，cy 每帧 -5，宽高恒定 60×80
    truth = [
        np.array([100.0 + 20.0 * t, 200.0 - 5.0 * t, 60.0 / 80.0, 80.0]) for t in range(11)
    ]
    mean, covariance = kf.initiate(truth[0])
    for measurement in truth[1:10]:
        mean, covariance = kf.predict(mean, covariance)
        mean, covariance = kf.update(mean, covariance, measurement)
    assert np.all(np.isfinite(mean))

    predicted_mean, predicted_cov = kf.predict(mean, covariance)
    assert predicted_cov == pytest.approx(predicted_cov.T)
    predicted_xyxy = xyah_to_xyxy(predicted_mean[:4])
    truth_xyxy = xyah_to_xyxy(truth[10])
    # 标准 DeepSORT 噪声参数下 10 帧后匀速预测误差 < 5px（实测约 4.7px）
    assert abs(predicted_mean[0] - truth[10][0]) < 5.0
    assert abs(predicted_mean[1] - truth[10][1]) < 5.0
    assert abs(predicted_mean[3] - truth[10][3]) < 3.0
    assert np.allclose(predicted_xyxy, truth_xyxy, atol=5.0)


def test_predict_without_update_moves_linearly_with_velocity() -> None:
    kf = KalmanFilter()
    mean, covariance = kf.initiate(np.array([50.0, 60.0, 1.0, 40.0]))
    mean = mean.copy()
    mean[4] = 10.0  # vcx
    mean[5] = -2.0  # vcy
    predicted_mean, _ = kf.predict(mean, covariance)
    assert predicted_mean[0] == pytest.approx(60.0)
    assert predicted_mean[1] == pytest.approx(58.0)
    assert predicted_mean[2] == pytest.approx(1.0)
    assert predicted_mean[3] == pytest.approx(40.0)
    assert predicted_mean[4:] == pytest.approx(mean[4:])


def test_update_reduces_position_uncertainty() -> None:
    kf = KalmanFilter()
    measurement = np.array([50.0, 60.0, 1.0, 40.0])
    mean, covariance = kf.initiate(measurement)
    predicted_mean, predicted_cov = kf.predict(mean, covariance)
    _, updated_cov = kf.update(predicted_mean, predicted_cov, measurement)
    assert np.trace(updated_cov[:4, :4]) < np.trace(predicted_cov[:4, :4])


def test_multi_predict_matches_single_predict() -> None:
    kf = KalmanFilter()
    rng = np.random.default_rng(7)
    means = []
    covs = []
    for index in range(4):
        measurement = np.array([100.0 + index, 80.0, 0.6, 50.0])
        mean, cov = kf.initiate(measurement)
        mean = mean.copy()
        mean[4:] = rng.normal(0.0, 1.0, size=4)
        means.append(mean)
        covs.append(cov)
    mean_batch = np.stack(means)
    cov_batch = np.stack(covs)

    batch_mean, batch_cov = kf.multi_predict(mean_batch, cov_batch)
    assert batch_mean.shape == (4, 8)
    assert batch_cov.shape == (4, 8, 8)
    for index in range(4):
        single_mean, single_cov = kf.predict(means[index], covs[index])
        assert batch_mean[index] == pytest.approx(single_mean)
        assert batch_cov[index] == pytest.approx(single_cov)


def test_multi_predict_accepts_single_and_empty_batches() -> None:
    kf = KalmanFilter()
    measurement = np.array([50.0, 60.0, 1.0, 40.0])
    mean, cov = kf.initiate(measurement)

    single_mean, single_cov = kf.multi_predict(mean, cov)
    expected_mean, expected_cov = kf.predict(mean, cov)
    assert single_mean == pytest.approx(expected_mean)
    assert single_cov == pytest.approx(expected_cov)

    empty_mean, empty_cov = kf.multi_predict(
        np.zeros((0, 8), dtype=np.float64), np.zeros((0, 8, 8), dtype=np.float64)
    )
    assert empty_mean.shape == (0, 8)
    assert empty_cov.shape == (0, 8, 8)


def test_shape_mismatch_rejected() -> None:
    kf = KalmanFilter()
    with pytest.raises(ValueError):
        kf.update(np.zeros(8), np.eye(8), np.zeros(4))
    mean, cov = kf.initiate(np.array([50.0, 60.0, 0.5, 40.0]))
    with pytest.raises(ValueError):
        kf.update(mean, cov, np.zeros(3))
    with pytest.raises(ValueError):
        kf.multi_predict(np.zeros((3, 8)), np.zeros((2, 8, 8)))
