"""5 点人脸对齐（ArcFace 标准相似变换，DESIGN 8.3）。

流程：
1. 用 Umeyama 最小二乘法估计 5 个关键点到 ArcFace 参考点的相似变换
   （旋转 + 等比缩放 + 平移，不做镜像/透视）；
2. ``cv2.warpAffine`` 输出 112×112 对齐脸，边界填 0。

退化输入（关键点缺失、落在框外/图像外、共线、矩阵不可解或残差异常）一律返回
``None``，由上游按“质量不合格”处理，绝不硬裁。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from face_access.infrastructure.vision.constants import (
    ALIGNED_FACE_SIZE,
    ARCFACE_REFERENCE_LANDMARKS,
)

_DEFAULT_BOUNDS_TOLERANCE = 2.0
_DEFAULT_BBOX_MARGIN_RATIO = 0.10
# 奇异值比值低于该阈值视为关键点共线/退化。
_COLLINEAR_SV_RATIO = 1e-6
# 残差 RMS 超过目标点云尺度的该倍数视为变换不可信。
_MAX_RESIDUAL_RATIO = 2.0


def validate_landmarks(
    landmarks: Any,
    *,
    width: int,
    height: int,
    bbox: Sequence[float] | None = None,
    bounds_tolerance: float = _DEFAULT_BOUNDS_TOLERANCE,
    bbox_margin_ratio: float = _DEFAULT_BBOX_MARGIN_RATIO,
) -> tuple[np.ndarray | None, str | None]:
    """校验 5 点关键点，返回 ``(float64 (5,2) 数组或 None, 失败原因或 None)``。

    失败原因取值：``"landmarks_missing"``（缺失/形状不符/非有限）与
    ``"landmarks_invalid"``（落在图像外或扩展后的检测框外）。
    """
    if landmarks is None:
        return None, "landmarks_missing"
    try:
        points = np.asarray(landmarks, dtype=np.float64)
    except (TypeError, ValueError):
        return None, "landmarks_missing"
    if points.shape != (5, 2):
        return None, "landmarks_missing"
    if not np.all(np.isfinite(points)):
        return None, "landmarks_missing"
    if width <= 0 or height <= 0:
        return None, "landmarks_invalid"
    tol = float(bounds_tolerance)
    if (
        points[:, 0].min() < -tol
        or points[:, 0].max() > (width - 1) + tol
        or points[:, 1].min() < -tol
        or points[:, 1].max() > (height - 1) + tol
    ):
        return None, "landmarks_invalid"
    if bbox is not None:
        x1, y1, x2, y2 = (float(v) for v in bbox)
        box_w = max(x2 - x1, 0.0)
        box_h = max(y2 - y1, 0.0)
        margin_x = box_w * bbox_margin_ratio
        margin_y = box_h * bbox_margin_ratio
        if (
            points[:, 0].min() < x1 - margin_x - tol
            or points[:, 0].max() > x2 + margin_x + tol
            or points[:, 1].min() < y1 - margin_y - tol
            or points[:, 1].max() > y2 + margin_y + tol
        ):
            return None, "landmarks_invalid"
    return points, None


def estimate_similarity_transform(
    src: Any,
    dst: Any,
) -> np.ndarray | None:
    """Umeyama 相似变换估计，返回 ``(2,3)`` float64 仿射矩阵或 ``None``。

    对 ``dst ≈ scale * R @ src + t`` 做最小二乘；只允许旋转（不允许镜像）。
    输入点数少于 3、非有限、点云退化/共线、尺度非法或残差过大时返回 ``None``。
    """
    try:
        source = np.asarray(src, dtype=np.float64)
        target = np.asarray(dst, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if source.ndim != 2 or source.shape[1] != 2 or source.shape[0] < 3:
        return None
    if target.shape != source.shape:
        return None
    if not (np.all(np.isfinite(source)) and np.all(np.isfinite(target))):
        return None
    count = source.shape[0]
    src_mean = source.mean(axis=0)
    dst_mean = target.mean(axis=0)
    src_centered = source - src_mean
    dst_centered = target - dst_mean
    var_src = float((src_centered**2).sum() / count)
    if var_src <= 1e-12:
        return None
    src_span = float(np.sqrt((src_centered**2).sum(axis=1)).max())
    dst_span = float(np.sqrt((dst_centered**2).sum(axis=1)).max())
    if src_span <= 1e-9 or dst_span <= 1e-9:
        return None
    cov = (dst_centered.T @ src_centered) / count
    try:
        u, singular, vt = np.linalg.svd(cov)
    except np.linalg.LinAlgError:
        return None
    if singular.size < 2 or not np.all(np.isfinite(singular)):
        return None
    if singular[0] <= 1e-12 or singular[1] <= _COLLINEAR_SV_RATIO * singular[0]:
        return None
    sign = np.eye(2, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[1, 1] = -1.0
    rotation = u @ sign @ vt
    scale = float((singular * np.diag(sign)).sum() / var_src)
    if not np.isfinite(scale) or scale <= 1e-12:
        return None
    linear = scale * rotation
    translation = dst_mean - linear @ src_mean
    matrix = np.zeros((2, 3), dtype=np.float64)
    matrix[:, :2] = linear
    matrix[:, 2] = translation
    if not np.all(np.isfinite(matrix)):
        return None
    projected = source @ linear.T + translation
    residuals = np.sqrt(((projected - target) ** 2).sum(axis=1))
    rms = float(np.sqrt((residuals**2).mean()))
    if not np.isfinite(rms) or rms > _MAX_RESIDUAL_RATIO * dst_span:
        return None
    return matrix


def align_face(
    image: Any,
    landmarks: Any,
    *,
    output_size: int = ALIGNED_FACE_SIZE,
    reference: Sequence[tuple[float, float]] = ARCFACE_REFERENCE_LANDMARKS,
    bounds_tolerance: float = _DEFAULT_BOUNDS_TOLERANCE,
) -> np.ndarray | None:
    """按 5 点关键点把 BGR 人脸对齐为 ``output_size×output_size×3`` uint8。

    任何无效输入或退化关键点返回 ``None``（调用方视为质量不合格）。
    """
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        return None
    if image.ndim != 3 or image.shape[2] != 3:
        return None
    height, width = int(image.shape[0]), int(image.shape[1])
    if height <= 0 or width <= 0 or output_size <= 0:
        return None
    points, reason = validate_landmarks(
        landmarks,
        width=width,
        height=height,
        bounds_tolerance=bounds_tolerance,
    )
    if points is None or reason is not None:
        return None
    ref = np.asarray(reference, dtype=np.float64)
    if ref.shape != (5, 2):
        return None
    matrix = estimate_similarity_transform(points, ref)
    if matrix is None:
        return None
    aligned = cv2.warpAffine(
        image,
        matrix,
        (output_size, output_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    if aligned.shape != (output_size, output_size, 3):
        return None
    return aligned


class FivePointFaceAligner:
    """实现 :class:`face_access.application.ports.FaceAligner` 协议。"""

    def __init__(
        self,
        *,
        output_size: int = ALIGNED_FACE_SIZE,
        reference: Sequence[tuple[float, float]] = ARCFACE_REFERENCE_LANDMARKS,
        bounds_tolerance: float = _DEFAULT_BOUNDS_TOLERANCE,
    ) -> None:
        if output_size <= 0:
            raise ValueError("output_size 必须为正整数")
        ref = tuple((float(x), float(y)) for x, y in reference)
        if len(ref) != 5:
            raise ValueError("reference 必须包含 5 个参考点")
        self._output_size = int(output_size)
        self._reference = ref
        self._bounds_tolerance = float(bounds_tolerance)

    @property
    def output_size(self) -> int:
        return self._output_size

    @property
    def reference(self) -> tuple[tuple[float, float], ...]:
        return self._reference

    def align(self, image: Any, landmarks: Any) -> np.ndarray | None:
        return align_face(
            image,
            landmarks,
            output_size=self._output_size,
            reference=self._reference,
            bounds_tolerance=self._bounds_tolerance,
        )


__all__ = [
    "FivePointFaceAligner",
    "align_face",
    "estimate_similarity_transform",
    "validate_landmarks",
]
