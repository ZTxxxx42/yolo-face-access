"""人脸模板注册/查询/删除用例（DESIGN 5.6 / 6.2 人脸注册）。

Web 进程不加载任何模型：上传或抓拍的人脸由推理服务内部接口完成检测、对齐与特征提取，
本服务负责：图片校验、质量阈值判定、对齐图落盘、特征编码入库、尽力通知底库重载。
原始上传图片不落盘，仅保存 112×112 对齐人脸 JPEG（``faces/<person_id>/<template_id>.jpg``）。
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

from face_access.application.ports import (
    Clock,
    ConflictError,
    DataValidationError,
    FaceTemplateRecord,
    FaceTemplateRepository,
    InvalidPathError,
    MediaStore,
    MediaStoreError,
    NotFoundError,
    PersonRepository,
)
from face_access.application.services.embedder import EmbedderVersionTracker
from face_access.application.services.errors import (
    InferenceUnavailableError,
    InvalidImageError,
    NotFoundAppError,
    PayloadTooLargeError,
    QualityRejectedError,
    TemplateLimitError,
    ValidationAppError,
)
from face_access.application.services.notifier import GalleryNotifier
from face_access.application.services.protocols import (
    EmbeddingEncoder,
    FaceExtraction,
    ImageValidator,
    InferenceClient,
)
from face_access.application.services.time_utils import ensure_utc
from face_access.domain.enums import FaceQualityRejection, TemplateSource
from face_access.domain.errors import ValidationError as DomainValidationError
from face_access.domain.quality import (
    FaceQualityMetrics,
    QualityThresholds,
    evaluate_registration_quality,
)

_logger = logging.getLogger("face_access.face")

#: 单个人员最多允许的人脸模板数（DESIGN 未给出具体数值，作为业务安全上限可配置）
DEFAULT_MAX_TEMPLATES_PER_PERSON = 20

_QUALITY_MESSAGES: dict[FaceQualityRejection, str] = {
    FaceQualityRejection.NO_FACE: "未检测到人脸",
    FaceQualityRejection.MULTIPLE_FACES: "检测到多张人脸，请仅使用单人照片",
    FaceQualityRejection.FACE_TOO_SMALL: "人脸尺寸过小",
    FaceQualityRejection.FACE_RATIO_TOO_SMALL: "人脸占画面比例过小",
    FaceQualityRejection.LOW_DET_SCORE: "人脸检测置信度过低",
    FaceQualityRejection.BLURRY: "人脸图像过于模糊",
}


def api_quality_code(reason: FaceQualityRejection) -> str:
    """把领域质量拒绝原因映射为 API 错误码（``low_det_score`` → ``low_detection_score``）。"""
    if reason is FaceQualityRejection.LOW_DET_SCORE:
        return "low_detection_score"
    return reason.value


@dataclass(frozen=True, slots=True)
class FaceView:
    """模板视图：记录 + 是否与当前模型版本一致。"""

    template: FaceTemplateRecord
    is_usable: bool


@dataclass(frozen=True, slots=True)
class FaceListResult:
    """人员的人脸模板列表。"""

    faces: tuple[FaceView, ...]
    current_embedder_version: str | None


@dataclass(frozen=True, slots=True)
class FaceRegistrationResult:
    """模板注册结果。"""

    template: FaceTemplateRecord
    metrics: FaceQualityMetrics
    gallery_reloaded: bool


class FaceService:
    """人脸模板管理用例。"""

    def __init__(
        self,
        *,
        person: PersonRepository,
        face_template: FaceTemplateRepository,
        media: MediaStore,
        inference: InferenceClient,
        image_validator: ImageValidator,
        embedding_encoder: EmbeddingEncoder,
        notifier: GalleryNotifier,
        embedder_tracker: EmbedderVersionTracker,
        clock: Clock,
        thresholds: QualityThresholds,
        max_upload_bytes: int,
        max_templates_per_person: int = DEFAULT_MAX_TEMPLATES_PER_PERSON,
        logger: logging.Logger | None = None,
    ) -> None:
        self._person = person
        self._face_template = face_template
        self._media = media
        self._inference = inference
        self._image_validator = image_validator
        self._encoder = embedding_encoder
        self._notifier = notifier
        self._tracker = embedder_tracker
        self._clock = clock
        self._thresholds = thresholds
        self._max_upload_bytes = max_upload_bytes
        self._max_templates_per_person = max_templates_per_person
        self._logger = logger or _logger

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def list_faces(self, person_id: str) -> FaceListResult:
        self._require_person(person_id)
        templates = self._face_template.list_by_person(person_id)
        version = self._tracker.current()
        views = tuple(
            FaceView(template=tpl, is_usable=_is_usable(tpl.embedder_version, version))
            for tpl in templates
        )
        return FaceListResult(faces=views, current_embedder_version=version)

    def read_face_image(self, person_id: str, template_id: str) -> bytes:
        self._require_person(person_id)
        record = self._face_template.get(template_id)
        if record is None or record.person_id != person_id:
            raise NotFoundAppError("人脸模板不存在")
        try:
            return self._media.read_bytes(record.image_path)
        except (FileNotFoundError, InvalidPathError) as exc:
            raise NotFoundAppError("人脸图片不存在") from exc

    # ------------------------------------------------------------------
    # 注册
    # ------------------------------------------------------------------
    def register_from_upload(
        self,
        person_id: str,
        image_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> FaceRegistrationResult:
        """处理一次上传注册：大小/图片校验 → 推理提取 → 质量校验 → 落盘入库。"""
        self._require_person(person_id)
        if len(image_bytes) > self._max_upload_bytes:
            raise PayloadTooLargeError(
                f"上传图片大小超过上限（{self._max_upload_bytes} 字节）",
                details={"max_bytes": self._max_upload_bytes},
            )
        if not image_bytes:
            raise InvalidImageError("上传文件为空")
        self._image_validator.validate(image_bytes)
        self._check_template_limit(person_id)

        extraction = self._inference.extract_face(
            image_bytes, filename=filename, content_type=content_type
        )
        return self._register_extraction(
            person_id, extraction, source=TemplateSource.UPLOAD.value
        )

    def register_from_capture(self, person_id: str) -> FaceRegistrationResult:
        """处理抓拍注册：调用推理服务抓拍当前最新帧 → 质量校验 → 落盘入库。"""
        self._require_person(person_id)
        self._check_template_limit(person_id)
        extraction = self._inference.capture_face()
        return self._register_extraction(
            person_id, extraction, source=TemplateSource.CAMERA_CAPTURE.value
        )

    # ------------------------------------------------------------------
    # 删除
    # ------------------------------------------------------------------
    def delete_face(self, person_id: str, template_id: str) -> bool:
        """删除模板：先删数据库行（同事务 bump 版本），再删图片文件，最后尽力重载。"""
        self._require_person(person_id)
        record = self._face_template.get(template_id)
        if record is None or record.person_id != person_id:
            raise NotFoundAppError("人脸模板不存在")
        now = ensure_utc(self._clock.now())
        try:
            deleted = self._face_template.delete(template_id, now)
        except DataValidationError as exc:
            raise ValidationAppError({"face_id": str(exc)}) from exc
        if deleted is None:
            raise NotFoundAppError("人脸模板不存在")

        try:
            self._media.delete(record.image_path)
        except MediaStoreError as exc:
            self._logger.warning(
                "删除模板行后清理图片文件失败，已忽略",
                extra={
                    "event": "face_image_delete_failed",
                    "template_id": template_id,
                    "error_type": type(exc).__name__,
                },
            )

        reloaded = self._notifier.notify()
        self._logger.info(
            "已删除人脸模板",
            extra={
                "event": "face_template_deleted",
                "person_id": person_id,
                "template_id": template_id,
                "gallery_reloaded": reloaded,
            },
        )
        return reloaded

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------
    def _require_person(self, person_id: str) -> None:
        if self._person.get(person_id) is None:
            raise NotFoundAppError("人员不存在")

    def _check_template_limit(self, person_id: str) -> None:
        count = self._face_template.count_by_person(person_id)
        if count >= self._max_templates_per_person:
            raise TemplateLimitError(self._max_templates_per_person)

    def _register_extraction(
        self,
        person_id: str,
        extraction: FaceExtraction,
        *,
        source: str,
    ) -> FaceRegistrationResult:
        metrics = self._evaluate_quality(extraction)

        if not extraction.aligned_jpeg:
            raise InferenceUnavailableError("推理服务未返回对齐人脸图片")
        if extraction.embedding is None or extraction.embedding_dim is None:
            raise InferenceUnavailableError("推理服务未返回特征向量")
        if not extraction.embedder_version:
            raise InferenceUnavailableError("推理服务未返回模型版本")
        try:
            embedding_bytes = self._encoder.encode(
                extraction.embedding, dim=extraction.embedding_dim
            )
        except (ValueError, TypeError) as exc:
            raise InferenceUnavailableError("推理服务返回的特征向量格式非法") from exc

        template_id = uuid.uuid4().hex
        image_path = f"faces/{person_id}/{template_id}.jpg"
        self._media.write_bytes(image_path, extraction.aligned_jpeg)

        now = ensure_utc(self._clock.now())
        try:
            record = self._face_template.add(
                template_id=template_id,
                person_id=person_id,
                image_path=image_path,
                embedding=embedding_bytes,
                embedding_dim=extraction.embedding_dim,
                embedder_version=extraction.embedder_version,
                det_score=metrics.det_score,
                blur_score=metrics.blur_score,
                face_size_px=metrics.face_size_px,
                source=source,
                now=now,
            )
        except NotFoundError as exc:
            self._cleanup_written_image(image_path)
            raise NotFoundAppError("人员不存在") from exc
        except ConflictError as exc:
            self._cleanup_written_image(image_path)
            raise ValidationAppError({"file": "模板标识冲突，请重试"}) from exc
        except DataValidationError as exc:
            self._cleanup_written_image(image_path)
            raise ValidationAppError({"file": str(exc)}) from exc

        reloaded = self._notifier.notify()
        self._logger.info(
            "已注册人脸模板",
            extra={
                "event": "face_template_created",
                "person_id": person_id,
                "template_id": template_id,
                "source": source,
                "gallery_reloaded": reloaded,
            },
        )
        return FaceRegistrationResult(
            template=record, metrics=metrics, gallery_reloaded=reloaded
        )

    def _cleanup_written_image(self, image_path: str) -> None:
        try:
            self._media.delete(image_path)
        except MediaStoreError as exc:
            self._logger.warning(
                "入库失败后清理已写入的人脸图片失败",
                extra={
                    "event": "face_image_cleanup_failed",
                    "error_type": type(exc).__name__,
                },
            )

    def _evaluate_quality(self, extraction: FaceExtraction) -> FaceQualityMetrics:
        face_count = extraction.face_count
        metrics: FaceQualityMetrics | None = None
        if face_count == 1:
            if (
                extraction.det_score is None
                or extraction.blur_score is None
                or extraction.face_size_px is None
                or extraction.face_ratio is None
            ):
                raise InferenceUnavailableError("推理服务返回的人脸质量指标不完整")
            try:
                metrics = FaceQualityMetrics(
                    det_score=extraction.det_score,
                    face_size_px=extraction.face_size_px,
                    face_ratio=extraction.face_ratio,
                    blur_score=extraction.blur_score,
                )
            except DomainValidationError as exc:
                raise InferenceUnavailableError("推理服务返回的人脸质量指标非法") from exc

        try:
            result = evaluate_registration_quality(face_count, metrics, self._thresholds)
        except DomainValidationError as exc:
            raise InferenceUnavailableError("推理服务返回的检测结果非法") from exc

        if not result.passed:
            reason = result.reason
            assert reason is not None
            code = api_quality_code(reason)
            message = _QUALITY_MESSAGES.get(reason, "人脸质量校验未通过")
            details: dict[str, object] = {
                "fields": {"file": message},
                "face_count": face_count,
                "thresholds": _thresholds_dict(self._thresholds),
            }
            if metrics is not None:
                details["metrics"] = _metrics_dict(metrics)
            raise QualityRejectedError(code, message, details=details)
        assert metrics is not None
        return metrics


def _is_usable(template_version: str, current_version: str | None) -> bool:
    """当前模型版本未知时保守视为可用（见交接说明）。"""
    if current_version is None:
        return True
    return template_version == current_version


def _metrics_dict(metrics: FaceQualityMetrics) -> dict[str, float]:
    return {
        "det_score": metrics.det_score,
        "blur_score": metrics.blur_score,
        "face_size_px": metrics.face_size_px,
        "face_ratio": metrics.face_ratio,
    }


def _thresholds_dict(thresholds: QualityThresholds) -> dict[str, float]:
    return {
        "min_face_size_px": thresholds.min_face_size_px,
        "min_face_ratio": thresholds.min_face_ratio,
        "min_det_score": thresholds.min_det_score,
        "min_blur_score": thresholds.min_blur_score,
    }


__all__ = [
    "DEFAULT_MAX_TEMPLATES_PER_PERSON",
    "FaceListResult",
    "FaceRegistrationResult",
    "FaceService",
    "FaceView",
    "api_quality_code",
]
