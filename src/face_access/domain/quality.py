"""人脸质量校验（DESIGN 5.6）：注册与识别复用同一套阈值。

拒绝原因封闭枚举（``FaceQualityRejection``）：
``no_face`` / ``multiple_faces`` / ``face_too_small`` / ``face_ratio_too_small`` /
``low_det_score`` / ``blurry``。

边界约定：指标 ``>=`` 阈值通过（等号通过），严格小于阈值拒绝；
单脸质量检查顺序：尺寸 → 画面占比 → 检测置信度 → 清晰度。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from face_access.domain.enums import FaceQualityRejection
from face_access.domain.errors import ValidationError

BBox = tuple[float, float, float, float]


def _to_finite_float(value: object, field: str, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{label}必须是数值，收到 {value!r}", field=field)
    number = float(value)
    if not math.isfinite(number):
        raise ValidationError(f"{label}必须是有限数值，收到 {value!r}", field=field)
    return number


def _require_unit_range(value: float, field: str, label: str) -> float:
    if not 0.0 <= value <= 1.0:
        raise ValidationError(f"{label}必须在 0~1 之间，收到 {value!r}", field=field)
    return value


@dataclass(frozen=True)
class QualityThresholds:
    """人脸质量阈值（注册与识别共用；默认值见 DESIGN 5.6 与 config.quality）。"""

    min_face_size_px: float = 80.0
    min_face_ratio: float = 0.03
    min_det_score: float = 0.6
    min_blur_score: float = 60.0

    def __post_init__(self) -> None:
        size = _to_finite_float(self.min_face_size_px, "min_face_size_px", "最小人脸尺寸")
        if size < 0:
            raise ValidationError(
                f"最小人脸尺寸不能为负数，收到 {size!r}", field="min_face_size_px"
            )
        ratio = _to_finite_float(self.min_face_ratio, "min_face_ratio", "最小人脸占比")
        _require_unit_range(ratio, "min_face_ratio", "最小人脸占比")
        det = _to_finite_float(self.min_det_score, "min_det_score", "最小检测置信度")
        _require_unit_range(det, "min_det_score", "最小检测置信度")
        blur = _to_finite_float(self.min_blur_score, "min_blur_score", "最小清晰度")
        if blur < 0:
            raise ValidationError(
                f"最小清晰度不能为负数，收到 {blur!r}", field="min_blur_score"
            )
        object.__setattr__(self, "min_face_size_px", size)
        object.__setattr__(self, "min_face_ratio", ratio)
        object.__setattr__(self, "min_det_score", det)
        object.__setattr__(self, "min_blur_score", blur)


@dataclass(frozen=True)
class FaceQualityMetrics:
    """单张人脸的质量指标。"""

    det_score: float
    face_size_px: float
    face_ratio: float
    blur_score: float

    def __post_init__(self) -> None:
        det = _to_finite_float(self.det_score, "det_score", "检测置信度")
        _require_unit_range(det, "det_score", "检测置信度")
        size = _to_finite_float(self.face_size_px, "face_size_px", "人脸短边像素")
        if size < 0:
            raise ValidationError(
                f"人脸短边像素不能为负数，收到 {size!r}", field="face_size_px"
            )
        ratio = _to_finite_float(self.face_ratio, "face_ratio", "人脸占比")
        _require_unit_range(ratio, "face_ratio", "人脸占比")
        blur = _to_finite_float(self.blur_score, "blur_score", "清晰度")
        if blur < 0:
            raise ValidationError(f"清晰度不能为负数，收到 {blur!r}", field="blur_score")
        object.__setattr__(self, "det_score", det)
        object.__setattr__(self, "face_size_px", size)
        object.__setattr__(self, "face_ratio", ratio)
        object.__setattr__(self, "blur_score", blur)


@dataclass(frozen=True)
class QualityResult:
    """质量校验结果：``passed=True`` 时 ``reason`` 必为 None，反之必为拒绝原因。"""

    passed: bool
    reason: FaceQualityRejection | None

    def __post_init__(self) -> None:
        if not isinstance(self.passed, bool):
            raise ValidationError(f"passed 必须是 bool，收到 {self.passed!r}", field="passed")
        if self.reason is not None and not isinstance(self.reason, FaceQualityRejection):
            raise ValidationError(
                f"reason 必须是 FaceQualityRejection 或 None，收到 {self.reason!r}",
                field="reason",
            )
        if self.passed and self.reason is not None:
            raise ValidationError("passed=True 时 reason 必须为 None", field="reason")
        if not self.passed and self.reason is None:
            raise ValidationError("passed=False 时必须提供拒绝原因 reason", field="reason")


def _reject(reason: FaceQualityRejection) -> QualityResult:
    return QualityResult(passed=False, reason=reason)


_PASSED = QualityResult(passed=True, reason=None)


def check_face_quality(
    metrics: FaceQualityMetrics,
    thresholds: QualityThresholds,
) -> QualityResult:
    """单张人脸质量检查（注册与识别共用），等号通过。"""
    if not isinstance(metrics, FaceQualityMetrics):
        raise ValidationError("metrics 必须是 FaceQualityMetrics", field="metrics")
    if not isinstance(thresholds, QualityThresholds):
        raise ValidationError("thresholds 必须是 QualityThresholds", field="thresholds")

    if metrics.face_size_px < thresholds.min_face_size_px:
        return _reject(FaceQualityRejection.FACE_TOO_SMALL)
    if metrics.face_ratio < thresholds.min_face_ratio:
        return _reject(FaceQualityRejection.FACE_RATIO_TOO_SMALL)
    if metrics.det_score < thresholds.min_det_score:
        return _reject(FaceQualityRejection.LOW_DET_SCORE)
    if metrics.blur_score < thresholds.min_blur_score:
        return _reject(FaceQualityRejection.BLURRY)
    return _PASSED


def evaluate_recognition_quality(
    metrics: FaceQualityMetrics,
    thresholds: QualityThresholds,
) -> QualityResult:
    """识别级质量校验：复用注册级同一套阈值。"""
    return check_face_quality(metrics, thresholds)


def evaluate_registration_quality(
    face_count: int,
    metrics: FaceQualityMetrics | None,
    thresholds: QualityThresholds,
) -> QualityResult:
    """注册质量校验：恰好 1 张脸且通过全部单脸质量阈值才通过。"""
    if isinstance(face_count, bool) or not isinstance(face_count, int):
        raise ValidationError(f"face_count 必须是整数，收到 {face_count!r}", field="face_count")
    if face_count < 0:
        raise ValidationError(f"face_count 不能为负数，收到 {face_count}", field="face_count")
    if face_count == 0:
        return _reject(FaceQualityRejection.NO_FACE)
    if face_count > 1:
        return _reject(FaceQualityRejection.MULTIPLE_FACES)
    if metrics is None:
        raise ValidationError("恰好 1 张脸时必须提供质量指标 metrics", field="metrics")
    return check_face_quality(metrics, thresholds)


def bbox_short_side(bbox: BBox) -> float:
    """返回人脸框短边像素长度（``min(width, height)``）。"""
    if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
        raise ValidationError("bbox 必须是 (x1, y1, x2, y2) 四元组", field="bbox")
    x1 = _to_finite_float(bbox[0], "bbox", "bbox x1")
    y1 = _to_finite_float(bbox[1], "bbox", "bbox y1")
    x2 = _to_finite_float(bbox[2], "bbox", "bbox x2")
    y2 = _to_finite_float(bbox[3], "bbox", "bbox y2")
    width = x2 - x1
    height = y2 - y1
    if width < 0 or height < 0:
        raise ValidationError(
            f"bbox 坐标非法：需满足 x2 >= x1 且 y2 >= y1，收到 {bbox!r}", field="bbox"
        )
    return min(width, height)


def face_ratio_from_bbox(
    bbox: BBox,
    frame_width: float,
    frame_height: float,
) -> float:
    """人脸框短边 / 画面短边。"""
    short_side = bbox_short_side(bbox)
    width = _to_finite_float(frame_width, "frame_width", "画面宽度")
    height = _to_finite_float(frame_height, "frame_height", "画面高度")
    if width <= 0:
        raise ValidationError(f"画面宽度必须大于 0，收到 {frame_width!r}", field="frame_width")
    if height <= 0:
        raise ValidationError(f"画面高度必须大于 0，收到 {frame_height!r}", field="frame_height")
    return short_side / min(width, height)


def build_metrics(
    *,
    bbox: BBox,
    frame_width: float,
    frame_height: float,
    det_score: float,
    blur_score: float,
) -> FaceQualityMetrics:
    """由检测框、画面尺寸、检测置信度与清晰度构造质量指标。"""
    return FaceQualityMetrics(
        det_score=det_score,
        face_size_px=bbox_short_side(bbox),
        face_ratio=face_ratio_from_bbox(bbox, frame_width, frame_height),
        blur_score=blur_score,
    )


__all__ = [
    "BBox",
    "FaceQualityMetrics",
    "QualityResult",
    "QualityThresholds",
    "bbox_short_side",
    "build_metrics",
    "check_face_quality",
    "evaluate_recognition_quality",
    "evaluate_registration_quality",
    "face_ratio_from_bbox",
]
