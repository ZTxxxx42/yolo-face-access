"""内部 HTTP 人脸提取逻辑（注册上传图片与抓拍当前帧共用，不写库）。

流程与识别流水线保持一致：
解码 → 检测 → 质量预检（尺寸/占比/置信度）→ 关键点校验与对齐 → 清晰度 →
质量终检 → 特征提取与 L2 归一化 → 对齐图 JPEG 的 base64 编码。

与 Web 应用层（M5）契约对齐要点：
- ``metrics.face_size_px`` 输出整数（客户端 ``_as_int`` 只接受 int）；
- ``aligned_jpeg_b64`` 为标准 base64（无换行），即使请求 ``save_aligned=false`` 也返回
  （M5 注册流程始终需要对齐图落盘）；
- ``reason`` 使用 API 质量码（``low_det_score`` 映射为 ``low_detection_score``），
  关键点非法/对齐失败映射为 ``blurry``（此时 ``metrics.blur_score=0.0``），
  与 M5 依据 ``metrics`` 重新执行 ``evaluate_registration_quality`` 的判定一致。
"""

from __future__ import annotations

import base64
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from face_access.domain.enums import FaceQualityRejection
from face_access.domain.quality import (
    FaceQualityMetrics,
    QualityThresholds,
    build_metrics,
    evaluate_recognition_quality,
)
from face_access.infrastructure.logging_setup import log_event, redact_text
from face_access.infrastructure.media.image_codec import (
    ImageDecodeError,
    ImageTooLargeError,
    decode_image,
    encode_jpeg,
    laplacian_variance,
)
from face_access.infrastructure.vision.errors import EmbeddingError
from face_access.infrastructure.vision.face_aligner import validate_landmarks

_LOGGER = logging.getLogger("face_access.inference.extraction")
_ALIGNED_SHAPE = (112, 112, 3)
_MIN_VECTOR_NORM = 1e-12

#: 内部错误码 → 默认中文消息
_ERROR_MESSAGES: dict[str, str] = {
    "invalid_image": "图片无法解码，请上传合法的 JPEG/PNG/WebP 图片",
    "image_too_large": "图片像素数超过上限",
}


class ExtractionError(Exception):
    """提取流程的可预期错误（携带 HTTP 状态码与统一错误码）。"""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """一次提取的完整返回体（字段与 M5 ``_parse_extraction`` 对齐）。"""

    face_count: int
    faces: tuple[dict[str, Any], ...]
    reason: str | None
    metrics: dict[str, Any] | None
    aligned_jpeg_b64: str | None
    embedding: tuple[float, ...] | None
    embedding_dim: int
    embedder_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "face_count": self.face_count,
            "faces": list(self.faces),
            "reason": self.reason,
            "metrics": self.metrics,
            "aligned_jpeg_b64": self.aligned_jpeg_b64,
            "embedding": list(self.embedding) if self.embedding is not None else None,
            "embedding_dim": self.embedding_dim,
            "embedder_version": self.embedder_version,
        }


def api_quality_code(reason: FaceQualityRejection) -> str:
    """领域质量拒绝原因 → API 质量码（``low_det_score`` → ``low_detection_score``）。"""
    if reason is FaceQualityRejection.LOW_DET_SCORE:
        return "low_detection_score"
    return reason.value


def _metrics_dict(metrics: FaceQualityMetrics) -> dict[str, Any]:
    return {
        "det_score": float(metrics.det_score),
        "blur_score": float(metrics.blur_score),
        "face_size_px": int(round(float(metrics.face_size_px))),
        "face_ratio": float(metrics.face_ratio),
    }


def _normalize_bbox(raw: Any) -> tuple[float, float, float, float]:
    try:
        values = tuple(float(item) for item in raw)
    except (TypeError, ValueError) as exc:
        raise ExtractionError(500, "internal_error", "检测结果坐标非法") from exc
    if len(values) != 4:
        raise ExtractionError(500, "internal_error", "检测结果坐标非法")
    return (values[0], values[1], values[2], values[3])


def _normalize_embedding(raw: Any, *, expected_dim: int) -> np.ndarray:
    try:
        vector = np.asarray(raw, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise EmbeddingError(f"特征向量无法转换为 float32：{exc}") from exc
    if vector.ndim != 1 or vector.size != expected_dim:
        raise EmbeddingError(
            f"特征向量维度不符：期望 ({expected_dim},)，实际 {vector.shape}"
        )
    if not np.all(np.isfinite(vector)):
        raise EmbeddingError("特征向量包含 NaN/Inf")
    norm = float(np.linalg.norm(vector.astype(np.float64)))
    if not math.isfinite(norm) or norm < _MIN_VECTOR_NORM:
        raise EmbeddingError("特征向量模长过小，无法归一化")
    return (vector / norm).astype(np.float32)


def _is_valid_aligned(aligned: object) -> bool:
    return (
        isinstance(aligned, np.ndarray)
        and aligned.dtype == np.uint8
        and aligned.shape == _ALIGNED_SHAPE
    )


class FaceExtractor:
    """检测 + 质量校验 + 对齐 + 特征提取（调用方需保证模型访问串行化）。"""

    def __init__(
        self,
        *,
        detector: Any,
        embedder: Any,
        aligner: Any,
        thresholds: QualityThresholds,
        max_upload_pixels: int,
        aligned_jpeg_quality: int = 85,
        logger: logging.Logger | None = None,
    ) -> None:
        if isinstance(max_upload_pixels, bool) or not isinstance(max_upload_pixels, int) or (
            max_upload_pixels <= 0
        ):
            raise ValueError("max_upload_pixels 必须为正整数")
        self._detector = detector
        self._embedder = embedder
        self._aligner = aligner
        self._thresholds = thresholds
        self._max_upload_pixels = int(max_upload_pixels)
        self._aligned_jpeg_quality = int(aligned_jpeg_quality)
        self._logger = logger if logger is not None else _LOGGER

    @property
    def embedder_version(self) -> str:
        return str(self._embedder.version)

    @property
    def embedding_dim(self) -> int:
        return int(self._embedder.dim)

    # ------------------------------------------------------------------ 入口
    def extract_bytes(self, data: bytes) -> ExtractionResult:
        """解码上传图片字节并提取（解码/超大图抛出 :class:`ExtractionError`）。"""
        try:
            image = decode_image(data, max_pixels=self._max_upload_pixels)
        except ImageTooLargeError as exc:
            raise ExtractionError(
                400, "image_too_large", f"图片像素数超过上限：{exc}"
            ) from exc
        except ImageDecodeError as exc:
            raise ExtractionError(400, "invalid_image", _ERROR_MESSAGES["invalid_image"]) from exc
        return self.extract_image(image)

    def extract_image(self, image: Any) -> ExtractionResult:
        """对已解码的 BGR uint8 图像执行检测与提取。"""
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or image.shape[0] <= 0
            or image.shape[1] <= 0
        ):
            raise ExtractionError(500, "internal_error", "待提取图像格式非法")
        height, width = int(image.shape[0]), int(image.shape[1])

        detections = list(self._detector.detect(image))
        faces: list[dict[str, Any]] = []
        validated: list[tuple[Any, np.ndarray | None]] = []
        for detection in detections:
            bbox = _normalize_bbox(detection.bbox)
            points, _error = validate_landmarks(
                detection.landmarks, width=width, height=height, bbox=bbox
            )
            faces.append(
                {
                    "bbox": [float(item) for item in bbox],
                    "det_score": float(detection.score),
                    "landmarks_valid": points is not None,
                }
            )
            validated.append((detection, points))

        face_count = len(detections)
        if face_count == 0:
            return self._rejected(face_count, faces, None, FaceQualityRejection.NO_FACE.value)
        if face_count > 1:
            return self._rejected(
                face_count, faces, None, FaceQualityRejection.MULTIPLE_FACES.value
            )

        detection, points = validated[0]
        bbox = _normalize_bbox(detection.bbox)
        det_score = float(detection.score)
        pre_metrics = build_metrics(
            bbox=bbox,
            frame_width=width,
            frame_height=height,
            det_score=det_score,
            blur_score=0.0,
        )
        pre_quality = evaluate_recognition_quality(pre_metrics, self._thresholds)
        if not pre_quality.passed and pre_quality.reason not in (
            None,
            FaceQualityRejection.BLURRY,
        ):
            return self._rejected(
                face_count, faces, pre_metrics, api_quality_code(pre_quality.reason)
            )

        if points is None:
            return self._rejected(
                face_count, faces, pre_metrics, FaceQualityRejection.BLURRY.value
            )
        aligned = self._aligner.align(image, points)
        if not _is_valid_aligned(aligned):
            return self._rejected(
                face_count, faces, pre_metrics, FaceQualityRejection.BLURRY.value
            )

        blur_score = float(laplacian_variance(aligned))
        metrics = build_metrics(
            bbox=bbox,
            frame_width=width,
            frame_height=height,
            det_score=det_score,
            blur_score=blur_score,
        )
        quality = evaluate_recognition_quality(metrics, self._thresholds)
        if not quality.passed:
            reason = quality.reason or FaceQualityRejection.BLURRY
            return self._rejected(face_count, faces, metrics, api_quality_code(reason))

        expected_dim = int(self._embedder.dim)
        embedding = _normalize_embedding(self._embedder.embed(aligned), expected_dim=expected_dim)
        aligned_jpeg = encode_jpeg(aligned, quality=self._aligned_jpeg_quality)
        log_event(
            self._logger,
            logging.DEBUG,
            "face_extracted",
            "人脸特征提取成功",
            embedding_dim=expected_dim,
            face_size_px=int(round(float(metrics.face_size_px))),
        )
        return ExtractionResult(
            face_count=face_count,
            faces=tuple(faces),
            reason=None,
            metrics=_metrics_dict(metrics),
            aligned_jpeg_b64=base64.b64encode(aligned_jpeg).decode("ascii"),
            embedding=tuple(float(item) for item in embedding),
            embedding_dim=expected_dim,
            embedder_version=self.embedder_version,
        )

    # ------------------------------------------------------------------ 内部
    def _rejected(
        self,
        face_count: int,
        faces: Sequence[Mapping[str, Any]],
        metrics: FaceQualityMetrics | None,
        reason: str,
    ) -> ExtractionResult:
        return ExtractionResult(
            face_count=face_count,
            faces=tuple(dict(item) for item in faces),
            reason=reason,
            metrics=_metrics_dict(metrics) if metrics is not None else None,
            aligned_jpeg_b64=None,
            embedding=None,
            embedding_dim=self.embedding_dim,
            embedder_version=self.embedder_version,
        )

    def log_internal_error(self, exc: BaseException) -> None:
        """记录提取阶段未预期异常（避免把内部细节返回给调用方）。"""
        log_event(
            self._logger,
            logging.ERROR,
            "face_extraction_failed",
            "人脸提取发生内部错误",
            error_type=exc.__class__.__name__,
            error=redact_text(str(exc)),
        )


__all__ = [
    "ExtractionError",
    "ExtractionResult",
    "FaceExtractor",
    "api_quality_code",
]
