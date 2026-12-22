"""纯 NumPy 卡尔曼滤波（ByteTrack 标准的 8 维匀速模型）。

状态向量 ``[cx, cy, a, h, vcx, vcy, va, vh]``：
- ``cx, cy``：框中心；
- ``a = w / h``：宽高比；
- ``h``：框高度；
- 后 4 维为对应速度，帧间隔 ``dt = 1``（按帧推进，帧率无关）。

观测向量为 ``[cx, cy, a, h]``。噪声初值取 DeepSORT/ByteTrack 常用参数
（位置权重 1/20、速度权重 1/160），属实现细节，已由单测约束匀速预测误差。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

STATE_DIM = 8
MEASUREMENT_DIM = 4

DEFAULT_STD_WEIGHT_POSITION = 1.0 / 20.0
DEFAULT_STD_WEIGHT_VELOCITY = 1.0 / 160.0


def _as_1d_finite(values: Any, name: str, length: int) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 无法转换为数值数组：{exc}") from exc
    if array.ndim != 1 or array.shape[0] != length:
        raise ValueError(f"{name} 必须是一维长度 {length} 的数组，收到形状 {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} 包含非有限值（NaN/Inf）")
    return array


def xyxy_to_xyah(bbox: Sequence[float] | np.ndarray) -> np.ndarray:
    """把 ``(x1, y1, x2, y2)`` 检测框转换为 ``[cx, cy, a, h]``。"""
    x1, y1, x2, y2 = (float(v) for v in _as_1d_finite(bbox, "bbox", 4))
    width = x2 - x1
    height = y2 - y1
    if width <= 0 or height <= 0:
        raise ValueError(
            f"bbox 宽高必须为正数（需 x2 > x1 且 y2 > y1），收到 {tuple(bbox)!r}"
        )
    return np.array([x1 + width / 2.0, y1 + height / 2.0, width / height, height])


def xyah_to_xyxy(xyah: Sequence[float] | np.ndarray) -> np.ndarray:
    """把 ``[cx, cy, a, h]`` 转换为 ``(x1, y1, x2, y2)``。"""
    cx, cy, aspect, height = (float(v) for v in _as_1d_finite(xyah, "xyah", 4))
    if aspect <= 0 or height <= 0:
        raise ValueError(f"xyah 的宽高比与高度必须为正数，收到 {tuple(xyah)!r}")
    width = aspect * height
    return np.array(
        [cx - width / 2.0, cy - height / 2.0, cx + width / 2.0, cy + height / 2.0]
    )


def _validate_state(mean: np.ndarray, covariance: np.ndarray) -> None:
    if mean.ndim != 1 or mean.shape[0] != STATE_DIM:
        raise ValueError(f"mean 形状必须为 ({STATE_DIM},)，收到 {mean.shape}")
    if covariance.shape != (STATE_DIM, STATE_DIM):
        raise ValueError(
            f"covariance 形状必须为 ({STATE_DIM}, {STATE_DIM})，收到 {covariance.shape}"
        )
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(covariance)):
        raise ValueError("卡尔曼状态包含非有限值（NaN/Inf）")
    if mean[2] <= 0 or mean[3] <= 0:
        raise ValueError(f"卡尔曼状态的宽高比与高度必须为正数，收到 a={mean[2]}, h={mean[3]}")


class KalmanFilter:
    """无状态卡尔曼滤波器（噪声参数配置在实例上，状态由调用方持有）。"""

    def __init__(
        self,
        std_weight_position: float = DEFAULT_STD_WEIGHT_POSITION,
        std_weight_velocity: float = DEFAULT_STD_WEIGHT_VELOCITY,
    ) -> None:
        if not np.isfinite(std_weight_position) or std_weight_position <= 0:
            raise ValueError(f"std_weight_position 必须为正数，收到 {std_weight_position!r}")
        if not np.isfinite(std_weight_velocity) or std_weight_velocity <= 0:
            raise ValueError(f"std_weight_velocity 必须为正数，收到 {std_weight_velocity!r}")
        self._std_weight_position = float(std_weight_position)
        self._std_weight_velocity = float(std_weight_velocity)
        self._motion_mat = np.eye(STATE_DIM, dtype=np.float64)
        self._motion_mat[:MEASUREMENT_DIM, MEASUREMENT_DIM:] = np.eye(
            MEASUREMENT_DIM, dtype=np.float64
        )
        self._update_mat = np.hstack(
            (np.eye(MEASUREMENT_DIM, dtype=np.float64), np.zeros((MEASUREMENT_DIM, 4)))
        )

    def _validate_measurement(self, measurement: Any) -> np.ndarray:
        vector = _as_1d_finite(measurement, "measurement", MEASUREMENT_DIM)
        if vector[2] <= 0 or vector[3] <= 0:
            raise ValueError(
                f"观测值的宽高比与高度必须为正数，收到 a={vector[2]}, h={vector[3]}"
            )
        return vector

    def initiate(self, measurement: Any) -> tuple[np.ndarray, np.ndarray]:
        """由观测值初始化状态与协方差（速度置零）。"""
        vector = self._validate_measurement(measurement)
        h = float(vector[3])
        mean = np.r_[vector, np.zeros(MEASUREMENT_DIM, dtype=np.float64)]
        std = np.array(
            [
                2.0 * self._std_weight_position * h,
                2.0 * self._std_weight_position * h,
                1e-2,
                2.0 * self._std_weight_position * h,
                10.0 * self._std_weight_velocity * h,
                10.0 * self._std_weight_velocity * h,
                1e-5,
                10.0 * self._std_weight_velocity * h,
            ],
            dtype=np.float64,
        )
        covariance = np.diag(np.square(std))
        return mean, covariance

    def project(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """把状态投影到观测空间。"""
        projected_mean = self._update_mat @ mean
        projected_cov = self._update_mat @ covariance @ self._update_mat.T
        return projected_mean, projected_cov

    def predict(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """按匀速模型预测下一帧状态。"""
        mean = np.asarray(mean, dtype=np.float64)
        covariance = np.asarray(covariance, dtype=np.float64)
        _validate_state(mean, covariance)
        h = float(mean[3])
        std_pos = np.array(
            [
                self._std_weight_position * h,
                self._std_weight_position * h,
                1e-2,
                self._std_weight_position * h,
            ],
            dtype=np.float64,
        )
        std_vel = np.array(
            [
                self._std_weight_velocity * h,
                self._std_weight_velocity * h,
                1e-5,
                self._std_weight_velocity * h,
            ],
            dtype=np.float64,
        )
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        predicted_mean = self._motion_mat @ mean
        predicted_cov = (
            self._motion_mat @ covariance @ self._motion_mat.T + motion_cov
        )
        return predicted_mean, predicted_cov

    def update(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurement: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """用观测值校正状态。"""
        mean = np.asarray(mean, dtype=np.float64)
        covariance = np.asarray(covariance, dtype=np.float64)
        _validate_state(mean, covariance)
        vector = self._validate_measurement(measurement)

        projected_mean, projected_cov = self.project(mean, covariance)
        h = float(mean[3])
        std = np.array(
            [
                self._std_weight_position * h,
                self._std_weight_position * h,
                1e-1,
                self._std_weight_position * h,
            ],
            dtype=np.float64,
        )
        innovation_cov = np.diag(np.square(std))
        total_innovation_cov = projected_cov + innovation_cov
        # K = P H^T S^{-1}；用 solve 避免显式求逆（纯 NumPy，无需 scipy）
        kalman_gain = np.linalg.solve(
            total_innovation_cov, self._update_mat @ covariance
        ).T
        innovation = vector - projected_mean
        corrected_mean = mean + kalman_gain @ innovation
        corrected_cov = covariance - kalman_gain @ projected_cov @ kalman_gain.T
        corrected_cov = 0.5 * (corrected_cov + corrected_cov.T)
        return corrected_mean, corrected_cov

    def multi_predict(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """批量预测：``mean (N, 8)`` 与 ``covariance (N, 8, 8)``；也接受单个状态。"""
        mean_arr = np.asarray(mean, dtype=np.float64)
        cov_arr = np.asarray(covariance, dtype=np.float64)
        if mean_arr.ndim == 1:
            return self.predict(mean_arr, cov_arr)
        if mean_arr.ndim != 2 or mean_arr.shape[1] != STATE_DIM:
            raise ValueError(f"mean 形状必须为 (N, {STATE_DIM})，收到 {mean_arr.shape}")
        count = int(mean_arr.shape[0])
        if cov_arr.shape != (count, STATE_DIM, STATE_DIM):
            raise ValueError(
                f"covariance 形状必须为 ({count}, {STATE_DIM}, {STATE_DIM})，"
                f"收到 {cov_arr.shape}"
            )
        if count == 0:
            return (
                np.zeros((0, STATE_DIM), dtype=np.float64),
                np.zeros((0, STATE_DIM, STATE_DIM), dtype=np.float64),
            )
        if not np.all(np.isfinite(mean_arr)) or not np.all(np.isfinite(cov_arr)):
            raise ValueError("卡尔曼状态包含非有限值（NaN/Inf）")
        if np.any(mean_arr[:, 2] <= 0) or np.any(mean_arr[:, 3] <= 0):
            raise ValueError("卡尔曼状态的宽高比与高度必须为正数")

        h = mean_arr[:, 3]
        # 过程噪声标准差与单条 predict 完全一致（宽高比及其速度维为固定小噪声）
        std = np.stack(
            [
                self._std_weight_position * h,
                self._std_weight_position * h,
                np.full(count, 1e-2, dtype=np.float64),
                self._std_weight_position * h,
                self._std_weight_velocity * h,
                self._std_weight_velocity * h,
                np.full(count, 1e-5, dtype=np.float64),
                self._std_weight_velocity * h,
            ],
            axis=1,
        )
        motion_cov = np.zeros((count, STATE_DIM, STATE_DIM), dtype=np.float64)
        diag_index = np.arange(STATE_DIM)
        motion_cov[:, diag_index, diag_index] = np.square(std)

        motion_mat = self._motion_mat
        predicted_mean = mean_arr @ motion_mat.T
        predicted_cov = (
            np.einsum("ij,njk,lk->nil", motion_mat, cov_arr, motion_mat) + motion_cov
        )
        return predicted_mean, predicted_cov


__all__ = [
    "MEASUREMENT_DIM",
    "STATE_DIM",
    "KalmanFilter",
    "xyah_to_xyxy",
    "xyxy_to_xyah",
]
