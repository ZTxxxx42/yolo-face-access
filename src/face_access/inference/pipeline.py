"""单帧推理与通行事件流水线（DESIGN 5.2 / 5.3 / 5.6，供 M4 推理服务直接调用）。

单帧处理顺序::

    帧校验（图像/时间戳） → 帧龄检查（超过 max_frame_age_ms 丢弃）
      → 检测（FaceDetector） → 转 Detection 交给 ByteTracker.update
      → 已确认轨迹识别（按 recognition_interval_ms 节流，复用上次结果）
          关键点校验 → 预质量（尺寸/占比/检测分） → 五点对齐 → 清晰度 → 完整质量校验
          → 活体（noop） → ArcFace 特征 → 底库快照匹配
      → 决策 decide_access（face_count = 本帧已确认轨迹数）
      → 轨迹级 event_emitted + 身份级冷却 CooldownTable 去重
      → 抓拍图渲染 + 原子写入 media（写失败仍落库 snapshot_status=missing）
      → events.insert（写失败不置 event_emitted、不记冷却，下一帧重试）
      → 允许通行事件落库成功后调用 actuator.trigger
      → 预览标注发布（按 preview_fps 上限，失败不影响主流程）

失败语义：
- 单帧热路径异常被捕获并跳过该帧，连续异常超过 ``max_consecutive_errors``（默认 20）
  记一次 WARNING ``pipeline_degraded`` 并继续；
- 抓拍/预览/执行器失败只记日志与计数，不影响事件落库；
- 单帧内所有已确认轨迹按 ``track_id`` 升序处理，事件顺序确定。
"""

from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, tzinfo
from typing import Any, Protocol, TypeGuard, cast, runtime_checkable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
from numpy.typing import NDArray

from face_access.application.ports import (
    AccessActuator,
    AccessEventCreate,
    AccessEventRecord,
    Clock,
    EventRepository,
    FaceAligner,
    FaceDetection,
    FaceDetector,
    FaceEmbedder,
    Frame,
    LivenessChecker,
    MediaStore,
)
from face_access.domain.decision import AccessDecisionOutcome, decide_access
from face_access.domain.dedup import CooldownTable, dedup_key_for_match
from face_access.domain.enums import FaceQualityRejection, MatchOutcome, SnapshotStatus
from face_access.domain.errors import ValidationError
from face_access.domain.permission import PermissionSubject, to_local_datetime
from face_access.domain.person import PersonSnapshot
from face_access.domain.quality import (
    QualityThresholds,
    build_metrics,
    evaluate_recognition_quality,
)
from face_access.domain.recognition import RecognitionResult
from face_access.inference.annotate import (
    BoxAnnotation,
    ascii_label,
    render_preview_jpeg,
    render_snapshot_jpeg,
)
from face_access.inference.gallery import GalleryManager, GalleryProvider, GallerySnapshot
from face_access.infrastructure.config import Settings
from face_access.infrastructure.logging_setup import log_event, redact_text
from face_access.infrastructure.media.image_codec import laplacian_variance
from face_access.infrastructure.tracking import ByteTracker, ByteTrackParams
from face_access.infrastructure.tracking.byte_track import Detection as TrackingDetection
from face_access.infrastructure.tracking.byte_track import Track
from face_access.infrastructure.vision import validate_landmarks
from face_access.infrastructure.vision.errors import EmbeddingError

_LOGGER = logging.getLogger("face_access.inference.pipeline")
_ALIGNED_SHAPE = (112, 112, 3)
_MIN_VECTOR_NORM = 1e-12


class PipelineSettingsError(ValueError):
    """流水线参数非法。"""


def _require_aware(value: datetime, name: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} 必须是带时区的 datetime")


def _resolve_local_timezone(name: str | None) -> tzinfo:
    if name is None or not name.strip():
        local = datetime.now().astimezone().tzinfo
        return local if local is not None else UTC
    try:
        return ZoneInfo(name.strip())
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"非法时区名称：{name!r}") from exc


@dataclass(frozen=True, slots=True)
class PipelineSettings:
    """流水线运行参数（由 :meth:`from_settings` 映射自应用配置）。"""

    quality: QualityThresholds = field(default_factory=QualityThresholds)
    similarity_threshold: float = 0.45
    ambiguity_margin: float = 0.0
    cooldown_seconds: float = 5.0
    local_tz: tzinfo = field(
        default_factory=lambda: datetime.now().astimezone().tzinfo or UTC
    )
    snapshot_max_width_px: int = 1280
    snapshot_jpeg_quality: int = 85
    preview_jpeg_quality: int = 80
    preview_fps: float = 10.0
    annotation_font_path: str | None = None
    max_frame_age_ms: int = 1500
    recognition_interval_ms: int = 500
    max_consecutive_errors: int = 20
    stats_log_interval_seconds: float = 60.0

    def __post_init__(self) -> None:
        if not isinstance(self.quality, QualityThresholds):
            raise PipelineSettingsError("quality 必须是 QualityThresholds")
        if not math.isfinite(self.similarity_threshold) or not (
            -1.0 <= self.similarity_threshold <= 1.0
        ):
            raise PipelineSettingsError(
                f"similarity_threshold 必须在 [-1, 1] 内，收到 {self.similarity_threshold!r}"
            )
        if not math.isfinite(self.ambiguity_margin) or self.ambiguity_margin < 0:
            raise PipelineSettingsError(
                f"ambiguity_margin 必须为非负有限数，收到 {self.ambiguity_margin!r}"
            )
        if not math.isfinite(self.cooldown_seconds) or self.cooldown_seconds < 0:
            raise PipelineSettingsError(
                f"cooldown_seconds 必须为非负有限数，收到 {self.cooldown_seconds!r}"
            )
        if self.local_tz is None:
            raise PipelineSettingsError("local_tz 不能为空")
        for name, value in (
            ("snapshot_max_width_px", self.snapshot_max_width_px),
            ("max_frame_age_ms", self.max_frame_age_ms),
            ("recognition_interval_ms", self.recognition_interval_ms),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise PipelineSettingsError(f"{name} 必须为非负整数，收到 {value!r}")
        if isinstance(self.max_consecutive_errors, bool) or not isinstance(
            self.max_consecutive_errors, int
        ) or self.max_consecutive_errors < 1:
            raise PipelineSettingsError(
                f"max_consecutive_errors 必须为正整数，收到 {self.max_consecutive_errors!r}"
            )
        for name, value in (
            ("snapshot_jpeg_quality", self.snapshot_jpeg_quality),
            ("preview_jpeg_quality", self.preview_jpeg_quality),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 100:
                raise PipelineSettingsError(f"{name} 必须在 1..100 内，收到 {value!r}")
        if not math.isfinite(self.preview_fps) or self.preview_fps <= 0:
            raise PipelineSettingsError(f"preview_fps 必须大于 0，收到 {self.preview_fps!r}")
        if not math.isfinite(self.stats_log_interval_seconds):
            raise PipelineSettingsError("stats_log_interval_seconds 必须为有限数")

    @classmethod
    def from_settings(cls, settings: Settings) -> PipelineSettings:
        """由 :class:`Settings` 构造流水线参数（映射各配置节）。"""
        q = settings.quality
        p = settings.pipeline
        return cls(
            quality=QualityThresholds(
                min_face_size_px=float(q.min_face_size_px),
                min_face_ratio=float(q.min_face_ratio),
                min_det_score=float(q.min_det_score),
                min_blur_score=float(q.min_blur_score),
            ),
            similarity_threshold=float(settings.recognition.similarity_threshold),
            ambiguity_margin=float(settings.recognition.ambiguity_margin),
            cooldown_seconds=float(settings.dedup.cooldown_seconds),
            local_tz=_resolve_local_timezone(settings.app.timezone),
            snapshot_max_width_px=int(p.snapshot_max_width_px),
            snapshot_jpeg_quality=int(p.snapshot_jpeg_quality),
            preview_jpeg_quality=int(p.preview_jpeg_quality),
            preview_fps=float(p.preview_fps),
            annotation_font_path=(
                str(p.annotation_font_path) if p.annotation_font_path is not None else None
            ),
            max_frame_age_ms=int(settings.camera.max_frame_age_ms),
            recognition_interval_ms=int(settings.recognition.interval_ms),
        )


@runtime_checkable
class PreviewPublisher(Protocol):
    """预览帧发布端口（:class:`face_access.infrastructure.capture.FrameHub` 满足）。"""

    def publish_annotated(self, jpeg: bytes, captured_at: datetime | None = None) -> int: ...


@dataclass(frozen=True, slots=True)
class FrameResult:
    """单帧处理结果摘要。"""

    processed: bool
    frame_id: int | None
    face_count: int = 0
    detections_count: int = 0
    events_emitted: tuple[AccessEventRecord, ...] = ()
    events_failed: int = 0
    events_suppressed: int = 0
    skipped_reason: str | None = None
    error: str | None = None
    detect_ms: float = 0.0
    track_ms: float = 0.0
    recognize_ms: float = 0.0
    snapshot_ms: float = 0.0
    total_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class PipelineStats:
    """流水线累计统计（供健康检查/日志/测试断言）。"""

    frames_processed: int
    frames_skipped_stale: int
    frames_skipped_invalid: int
    frames_errored: int
    detections_total: int
    recognition_attempts: int
    recognition_reuses: int
    recognition_rejected: int
    events_emitted: int
    events_failed: int
    events_suppressed: int
    snapshot_failures: int
    actuator_failures: int
    preview_published: int
    preview_failures: int
    consecutive_errors: int
    max_consecutive_errors: int
    degraded: bool
    last_frame_ms: float | None
    gallery_version: int
    gallery_stale: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": "degraded" if self.degraded else "ok",
            "degraded": self.degraded,
            "consecutive_errors": self.consecutive_errors,
            "max_consecutive_errors": self.max_consecutive_errors,
            "frames_processed": self.frames_processed,
            "frames_skipped_stale": self.frames_skipped_stale,
            "frames_skipped_invalid": self.frames_skipped_invalid,
            "frames_errored": self.frames_errored,
            "detections_total": self.detections_total,
            "recognition_attempts": self.recognition_attempts,
            "recognition_reuses": self.recognition_reuses,
            "recognition_rejected": self.recognition_rejected,
            "events_emitted": self.events_emitted,
            "events_failed": self.events_failed,
            "events_suppressed": self.events_suppressed,
            "snapshot_failures": self.snapshot_failures,
            "actuator_failures": self.actuator_failures,
            "preview_published": self.preview_published,
            "preview_failures": self.preview_failures,
            "last_frame_ms": self.last_frame_ms,
            "gallery_version": self.gallery_version,
            "gallery_stale": self.gallery_stale,
        }


@dataclass
class _Counters:
    frames_processed: int = 0
    frames_skipped_stale: int = 0
    frames_skipped_invalid: int = 0
    frames_errored: int = 0
    detections_total: int = 0
    recognition_attempts: int = 0
    recognition_reuses: int = 0
    recognition_rejected: int = 0
    events_emitted: int = 0
    events_failed: int = 0
    events_suppressed: int = 0
    snapshot_failures: int = 0
    actuator_failures: int = 0
    preview_published: int = 0
    preview_failures: int = 0


@dataclass(frozen=True, slots=True)
class _TrackAnalysis:
    recognized: bool
    match: RecognitionResult | None
    person: PersonSnapshot | None
    liveness_passed: bool | None
    rejection_reason: str | None


@dataclass(slots=True)
class _TrackState:
    last_attempt_at: datetime | None = None
    analysis: _TrackAnalysis | None = None
    rejection_reason: str | None = None
    last_outcome: AccessDecisionOutcome | None = None


def _default_event_id() -> str:
    return uuid.uuid4().hex


def _identity_label(match: RecognitionResult, person: PersonSnapshot | None) -> str:
    """生成仅含 ASCII 的身份标签：优先姓名，中文姓名降级为工号/人员 ID。"""
    if match.outcome is MatchOutcome.MATCHED:
        if person is not None:
            if person.name.isascii():
                return ascii_label(person.name)
            if person.person_no.isascii():
                return ascii_label(person.person_no)
            return f"person#{person.person_id}"
        return f"person#{match.person_id}"
    if match.outcome is MatchOutcome.STRANGER:
        return "stranger"
    return "ambiguous"


def _is_valid_image(image: object) -> TypeGuard[NDArray[np.uint8]]:
    if not isinstance(image, np.ndarray):
        return False
    return (
        image.dtype == np.uint8
        and image.ndim == 3
        and image.shape[2] == 3
        and image.shape[0] > 0
        and image.shape[1] > 0
        and image.size > 0
    )


def _landmarks_to_array(landmarks: object) -> NDArray[np.float64] | None:
    if landmarks is None:
        return None
    try:
        arr = np.asarray(landmarks, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.shape != (5, 2):
        return None
    return arr


class FramePipeline:
    """单帧流水线：检测 → 跟踪 → 识别 → 决策 → 去重 → 抓拍落库 → 执行器。"""

    def __init__(
        self,
        *,
        detector: FaceDetector,
        embedder: FaceEmbedder,
        aligner: FaceAligner,
        tracker: Any,
        gallery: GallerySnapshot | GalleryProvider | GalleryManager,
        events: EventRepository,
        media: MediaStore,
        actuator: AccessActuator,
        liveness: LivenessChecker,
        clock: Clock,
        params: PipelineSettings | None = None,
        cooldown: CooldownTable | None = None,
        id_factory: Callable[[], str] | None = None,
        snapshot_renderer: Callable[[NDArray[np.uint8], list[BoxAnnotation]], bytes] | None = None,
        logger: logging.Logger | None = None,
        preview_publisher: PreviewPublisher | None = None,
        perf_counter: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._params = params if params is not None else PipelineSettings()
        self._detector = detector
        self._embedder = embedder
        self._aligner = aligner
        self._tracker = tracker
        self._events = events
        self._media = media
        self._actuator = actuator
        self._liveness = liveness
        self._clock = clock
        self._logger = logger if logger is not None else _LOGGER
        self._perf_counter = perf_counter
        self._preview_publisher = preview_publisher
        self._id_factory: Callable[[], str] = id_factory or _default_event_id
        self._gallery_source = gallery
        if isinstance(gallery, GallerySnapshot):
            self._snapshot_provider: Callable[[], GallerySnapshot] = lambda: gallery
        elif callable(getattr(gallery, "current", None)):
            self._snapshot_provider = gallery.current
        else:
            raise TypeError(
                "gallery 必须是 GallerySnapshot、GalleryManager 或提供 current() 的对象"
            )

        current_snapshot = self._snapshot_provider()
        embedder_dim = int(embedder.dim)
        if current_snapshot.embedding_dim != embedder_dim:
            raise ValueError(
                f"底库快照特征维度 {current_snapshot.embedding_dim} "
                f"与特征提取器维度 {embedder_dim} 不一致"
            )

        self._cooldown = (
            cooldown if cooldown is not None else CooldownTable(self._params.cooldown_seconds)
        )
        if snapshot_renderer is not None:
            self._snapshot_renderer = snapshot_renderer
        else:

            def _default_renderer(
                image: NDArray[np.uint8], annotations: list[BoxAnnotation]
            ) -> bytes:
                return render_snapshot_jpeg(
                    image,
                    annotations,
                    max_width_px=self._params.snapshot_max_width_px,
                    jpeg_quality=self._params.snapshot_jpeg_quality,
                    font_path=self._params.annotation_font_path,
                    logger=self._logger,
                )

            self._snapshot_renderer = _default_renderer

        self._lock = threading.RLock()
        self._states: dict[int, _TrackState] = {}
        self._counters = _Counters()
        self._consecutive_errors = 0
        self._last_frame_ms: float | None = None
        self._last_preview_at: datetime | None = None
        self._stats_anchor = self._perf_counter()

    # ------------------------------------------------------------------ 构造
    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        detector: FaceDetector,
        embedder: FaceEmbedder,
        aligner: FaceAligner,
        gallery: GallerySnapshot | GalleryProvider | GalleryManager,
        events: EventRepository,
        media: MediaStore,
        actuator: AccessActuator,
        liveness: LivenessChecker,
        clock: Clock,
        tracker: Any | None = None,
        cooldown: CooldownTable | None = None,
        id_factory: Callable[[], str] | None = None,
        snapshot_renderer: Callable[[NDArray[np.uint8], list[BoxAnnotation]], bytes] | None = None,
        logger: logging.Logger | None = None,
        preview_publisher: PreviewPublisher | None = None,
    ) -> FramePipeline:
        """由应用配置构造流水线；未提供跟踪器时按 ``tracking.*`` 创建 ByteTracker。"""
        params = PipelineSettings.from_settings(settings)
        if tracker is None:
            t = settings.tracking
            tracker = ByteTracker(
                ByteTrackParams(
                    high_thresh=float(t.high_thresh),
                    low_thresh=float(t.low_thresh),
                    new_track_thresh=float(t.new_track_thresh),
                    match_iou_threshold=float(t.match_iou_threshold),
                    confirm_hits=int(t.confirm_hits),
                    track_buffer_frames=int(t.track_buffer_frames),
                    min_box_side_px=float(t.min_box_side_px),
                    matcher=t.matcher,
                )
            )
        return cls(
            detector=detector,
            embedder=embedder,
            aligner=aligner,
            tracker=tracker,
            gallery=gallery,
            events=events,
            media=media,
            actuator=actuator,
            liveness=liveness,
            clock=clock,
            params=params,
            cooldown=cooldown,
            id_factory=id_factory,
            snapshot_renderer=snapshot_renderer,
            logger=logger,
            preview_publisher=preview_publisher,
        )

    # ------------------------------------------------------------------ 属性
    @property
    def params(self) -> PipelineSettings:
        return self._params

    @property
    def tracker(self) -> Any:
        return self._tracker

    @property
    def cooldown(self) -> CooldownTable:
        return self._cooldown

    @property
    def consecutive_errors(self) -> int:
        with self._lock:
            return self._consecutive_errors

    @property
    def degraded(self) -> bool:
        with self._lock:
            return self._consecutive_errors > self._params.max_consecutive_errors

    def reset_tracking(self) -> None:
        """重置跟踪器与逐轨迹缓存（用于输入源循环回到开头时）；保留冷却表。"""
        with self._lock:
            self._tracker.reset()
            self._states.clear()
            self._last_preview_at = None

    def stats(self) -> PipelineStats:
        with self._lock:
            snapshot = self._snapshot_provider()
            c = self._counters
            return PipelineStats(
                frames_processed=c.frames_processed,
                frames_skipped_stale=c.frames_skipped_stale,
                frames_skipped_invalid=c.frames_skipped_invalid,
                frames_errored=c.frames_errored,
                detections_total=c.detections_total,
                recognition_attempts=c.recognition_attempts,
                recognition_reuses=c.recognition_reuses,
                recognition_rejected=c.recognition_rejected,
                events_emitted=c.events_emitted,
                events_failed=c.events_failed,
                events_suppressed=c.events_suppressed,
                snapshot_failures=c.snapshot_failures,
                actuator_failures=c.actuator_failures,
                preview_published=c.preview_published,
                preview_failures=c.preview_failures,
                consecutive_errors=self._consecutive_errors,
                max_consecutive_errors=self._params.max_consecutive_errors,
                degraded=self._consecutive_errors > self._params.max_consecutive_errors,
                last_frame_ms=self._last_frame_ms,
                gallery_version=snapshot.version,
                gallery_stale=bool(getattr(self._gallery_source, "stale", False)),
            )

    def health(self) -> dict[str, Any]:
        """健康检查摘要（供内部 HTTP ``/internal/health`` 合并上报）。"""
        return self.stats().as_dict()

    # ------------------------------------------------------------------ 主流程
    def process_frame(
        self,
        frame: Frame,
        *,
        now_utc: datetime | None = None,
    ) -> FrameResult:
        """处理单帧；热路径异常被捕获并跳过该帧（不向上抛出）。"""
        now = self._clock.now() if now_utc is None else now_utc
        _require_aware(now, "now_utc")
        with self._lock:
            start = self._perf_counter()
            frame_id = getattr(frame, "frame_id", None)
            image = getattr(frame, "image", None)
            if not _is_valid_image(image):
                self._counters.frames_skipped_invalid += 1
                total_ms = (self._perf_counter() - start) * 1000.0
                log_event(
                    self._logger,
                    logging.DEBUG,
                    "frame_dropped",
                    "帧图像非法，已跳过",
                    frame_id=frame_id,
                    reason="invalid_image",
                )
                return FrameResult(
                    processed=False,
                    frame_id=frame_id,
                    skipped_reason="invalid_image",
                    total_ms=total_ms,
                )
            captured_at = getattr(frame, "captured_at", None)
            if (
                not isinstance(captured_at, datetime)
                or captured_at.tzinfo is None
                or captured_at.utcoffset() is None
            ):
                self._counters.frames_skipped_invalid += 1
                total_ms = (self._perf_counter() - start) * 1000.0
                log_event(
                    self._logger,
                    logging.DEBUG,
                    "frame_dropped",
                    "帧时间戳缺失或未带时区，已跳过",
                    frame_id=frame_id,
                    reason="invalid_frame",
                )
                return FrameResult(
                    processed=False,
                    frame_id=frame_id,
                    skipped_reason="invalid_frame",
                    total_ms=total_ms,
                )
            age_ms = (now - captured_at).total_seconds() * 1000.0
            if age_ms > self._params.max_frame_age_ms:
                self._counters.frames_skipped_stale += 1
                total_ms = (self._perf_counter() - start) * 1000.0
                log_event(
                    self._logger,
                    logging.DEBUG,
                    "frame_dropped",
                    "帧龄超过上限，已丢弃",
                    frame_id=frame_id,
                    reason="stale_frame",
                    age_ms=round(age_ms, 3),
                    max_frame_age_ms=self._params.max_frame_age_ms,
                )
                return FrameResult(
                    processed=False,
                    frame_id=frame_id,
                    skipped_reason="stale_frame",
                    total_ms=total_ms,
                )
            try:
                result = self._process_valid_frame(image, frame_id, now, start)
            except Exception as exc:  # noqa: BLE001 - 热路径单帧异常跳过
                self._consecutive_errors += 1
                self._counters.frames_errored += 1
                error_text = redact_text(str(exc)) or exc.__class__.__name__
                total_ms = (self._perf_counter() - start) * 1000.0
                self._last_frame_ms = total_ms
                self._logger.log(
                    logging.ERROR,
                    "单帧处理异常，已跳过该帧",
                    exc_info=True,
                    extra={
                        "event": "unhandled_exception",
                        "frame_id": frame_id,
                        "error": error_text,
                        "error_type": exc.__class__.__name__,
                        "consecutive_errors": self._consecutive_errors,
                    },
                )
                if self._consecutive_errors == self._params.max_consecutive_errors + 1:
                    log_event(
                        self._logger,
                        logging.WARNING,
                        "pipeline_degraded",
                        "流水线连续异常超过阈值，进入降级状态但继续处理后续帧",
                        consecutive_errors=self._consecutive_errors,
                        max_consecutive_errors=self._params.max_consecutive_errors,
                        frame_id=frame_id,
                        last_error=error_text,
                    )
                return FrameResult(
                    processed=False,
                    frame_id=frame_id,
                    skipped_reason="error",
                    error=error_text,
                    total_ms=total_ms,
                )
            self._consecutive_errors = 0
            self._counters.frames_processed += 1
            total_ms = (self._perf_counter() - start) * 1000.0
            self._last_frame_ms = total_ms
            result = replace(result, total_ms=total_ms)
            log_event(
                self._logger,
                logging.DEBUG,
                "frame_processed",
                "单帧处理完成",
                frame_id=frame_id,
                face_count=result.face_count,
                detections=result.detections_count,
                events_emitted=len(result.events_emitted),
                events_failed=result.events_failed,
                events_suppressed=result.events_suppressed,
                detect_ms=round(result.detect_ms, 3),
                track_ms=round(result.track_ms, 3),
                recognize_ms=round(result.recognize_ms, 3),
                snapshot_ms=round(result.snapshot_ms, 3),
                total_ms=round(total_ms, 3),
            )
            self._maybe_log_stats()
            return result

    def _maybe_log_stats(self) -> None:
        interval = self._params.stats_log_interval_seconds
        if interval <= 0:
            return
        now_mono = self._perf_counter()
        if now_mono - self._stats_anchor < interval:
            return
        self._stats_anchor = now_mono
        stats = self.stats()
        log_event(
            self._logger,
            logging.INFO,
            "pipeline_stats",
            "流水线周期统计",
            **stats.as_dict(),
        )

    # ------------------------------------------------------------------ 单帧实现
    def _process_valid_frame(
        self,
        image: NDArray[np.uint8],
        frame_id: int | None,
        now: datetime,
        start: float,
    ) -> FrameResult:
        height, width = int(image.shape[0]), int(image.shape[1])
        snapshot = self._snapshot_provider()
        params = self._params

        # 1) 检测
        t_detect = self._perf_counter()
        raw_detections = self._detector.detect(image)
        tracking_detections: list[TrackingDetection] = []
        for raw in raw_detections:
            converted = self._to_tracking_detection(raw)
            if converted is not None:
                tracking_detections.append(converted)
        detect_ms = (self._perf_counter() - t_detect) * 1000.0
        detections_count = len(tracking_detections)
        self._counters.detections_total += detections_count

        # 2) 跟踪
        t_track = self._perf_counter()
        tracks: list[Track] = sorted(
            self._tracker.update(tracking_detections), key=lambda item: item.track_id
        )
        track_ms = (self._perf_counter() - t_track) * 1000.0
        face_count = len(tracks)
        self._prune_states(tracks)

        # 3) 已确认轨迹识别（按间隔节流）+ 决策
        t_recognize = self._perf_counter()
        now_local = to_local_datetime(now, params.local_tz)
        outcomes: dict[int, AccessDecisionOutcome] = {}
        for track in tracks:
            state = self._states.get(track.track_id)
            if state is None:
                state = _TrackState()
                self._states[track.track_id] = state
            if self._should_recognize(state, now):
                state.last_attempt_at = now
                state.analysis = None
                self._recognize_track(track, image, width, height, snapshot, state, now_local)
                self._counters.recognition_attempts += 1
            else:
                self._counters.recognition_reuses += 1
            analysis = state.analysis
            if analysis is not None and analysis.recognized and analysis.match is not None:
                # PersonSnapshot 为 frozen dataclass（属性只读），而 PermissionSubject
                # 协议声明了可写属性，mypy 不认可其结构兼容；运行时属性齐全，显式转换。
                outcome = decide_access(
                    face_count=face_count,
                    match=analysis.match,
                    person=cast(PermissionSubject | None, analysis.person),
                    now_local=now_local,
                    liveness_passed=analysis.liveness_passed,
                )
                state.last_outcome = outcome
                outcomes[track.track_id] = outcome
            else:
                state.last_outcome = None
        recognize_ms = (self._perf_counter() - t_recognize) * 1000.0

        # 4) 预览与事件
        annotations = self._build_annotations(tracks, outcomes)
        snapshot_ms = 0.0

        if self._preview_publisher is not None and self._preview_due(now):
            t_preview = self._perf_counter()
            self._publish_preview(image, annotations, now, frame_id)
            snapshot_ms += (self._perf_counter() - t_preview) * 1000.0

        events_emitted: list[AccessEventRecord] = []
        events_failed = 0
        events_suppressed = 0
        render_cache: dict[str, Any] = {"ready": False, "data": None, "error": None}
        snapshot_prefix = f"snapshots/{now_local.strftime('%Y/%m/%d')}"

        for track in tracks:
            state = self._states.get(track.track_id)
            if state is None:
                continue
            analysis = state.analysis
            access_outcome = outcomes.get(track.track_id)
            if (
                analysis is None
                or not analysis.recognized
                or analysis.match is None
                or access_outcome is None
            ):
                continue
            match = analysis.match
            key = dedup_key_for_match(match)
            if not self._cooldown.should_trigger(track.event_emitted, key, now):
                events_suppressed += 1
                self._counters.events_suppressed += 1
                continue

            t_snapshot = self._perf_counter()
            jpeg_bytes, render_error = self._render_snapshot_cached(
                image, annotations, render_cache
            )
            event_id = str(self._id_factory())
            rel_path = f"{snapshot_prefix}/{event_id}.jpg"
            snapshot_path: str | None = rel_path
            snapshot_status = SnapshotStatus.STORED.value
            if jpeg_bytes is None:
                snapshot_path = None
                snapshot_status = SnapshotStatus.MISSING.value
                self._counters.snapshot_failures += 1
                log_event(
                    self._logger,
                    logging.WARNING,
                    "snapshot_write_failed",
                    "抓拍图渲染失败，事件仍将落库（snapshot_status=missing）",
                    event_id=event_id,
                    track_id=track.track_id,
                    path=rel_path,
                    error=render_error or "snapshot_render_failed",
                )
            else:
                try:
                    self._media.write_bytes(rel_path, jpeg_bytes)
                except Exception as exc:  # noqa: BLE001 - 抓拍写失败不阻断落库
                    snapshot_path = None
                    snapshot_status = SnapshotStatus.MISSING.value
                    self._counters.snapshot_failures += 1
                    error_text = redact_text(str(exc)) or exc.__class__.__name__
                    log_event(
                        self._logger,
                        logging.WARNING,
                        "snapshot_write_failed",
                        "抓拍图写入失败，事件仍将落库（snapshot_status=missing）",
                        event_id=event_id,
                        track_id=track.track_id,
                        path=rel_path,
                        error=error_text,
                        error_type=exc.__class__.__name__,
                    )
            snapshot_ms += (self._perf_counter() - t_snapshot) * 1000.0

            person = analysis.person if match.matched else None
            event_create = AccessEventCreate(
                id=event_id,
                occurred_at=now,
                person_id=person.person_id if person is not None else None,
                person_no_snapshot=person.person_no if person is not None else None,
                person_name_snapshot=person.name if person is not None else None,
                decision=access_outcome.decision.value,
                decision_reason=access_outcome.reason_code.value,
                similarity=match.similarity,
                threshold_snapshot=params.similarity_threshold,
                face_count=face_count,
                track_id=track.track_id,
                landmarks=None,
                snapshot_path=snapshot_path,
                snapshot_status=snapshot_status,
                created_at=None,
            )
            try:
                record = self._events.insert(event_create)
            except Exception as exc:  # noqa: BLE001 - DB 写失败下一帧重试
                events_failed += 1
                self._counters.events_failed += 1
                error_text = redact_text(str(exc)) or exc.__class__.__name__
                log_event(
                    self._logger,
                    logging.ERROR,
                    "event_write_failed",
                    "通行事件落库失败，未置 event_emitted 且未记冷却，下一帧重试",
                    event_id=event_id,
                    track_id=track.track_id,
                    person_id=event_create.person_id,
                    decision=event_create.decision,
                    decision_reason=event_create.decision_reason,
                    similarity=event_create.similarity,
                    face_count=face_count,
                    snapshot_path=snapshot_path,
                    snapshot_status=snapshot_status,
                    error=error_text,
                    error_type=exc.__class__.__name__,
                )
                continue

            track.event_emitted = True
            self._cooldown.record(key, now)
            events_emitted.append(record)
            self._counters.events_emitted += 1
            log_event(
                self._logger,
                logging.INFO,
                "event_recorded",
                "通行事件已落库",
                event_id=record.id,
                track_id=track.track_id,
                person_id=record.person_id,
                decision=record.decision,
                decision_reason=record.decision_reason,
                similarity=record.similarity,
                face_count=face_count,
                snapshot_path=record.snapshot_path,
                snapshot_status=record.snapshot_status,
            )
            if access_outcome.allowed:
                try:
                    self._actuator.trigger(record)
                except Exception as exc:  # noqa: BLE001 - 执行器异常只记日志
                    self._counters.actuator_failures += 1
                    error_text = redact_text(str(exc)) or exc.__class__.__name__
                    log_event(
                        self._logger,
                        logging.ERROR,
                        "actuator_failed",
                        "通行执行器调用失败（事件已落库）",
                        event_id=record.id,
                        person_id=record.person_id,
                        error=error_text,
                        error_type=exc.__class__.__name__,
                    )

        total_ms = (self._perf_counter() - start) * 1000.0
        return FrameResult(
            processed=True,
            frame_id=frame_id,
            face_count=face_count,
            detections_count=detections_count,
            events_emitted=tuple(events_emitted),
            events_failed=events_failed,
            events_suppressed=events_suppressed,
            detect_ms=detect_ms,
            track_ms=track_ms,
            recognize_ms=recognize_ms,
            snapshot_ms=snapshot_ms,
            total_ms=total_ms,
        )

    # ------------------------------------------------------------------ 辅助
    def _prune_states(self, tracks: Sequence[Track]) -> None:
        all_tracks = getattr(self._tracker, "tracks", None)
        if all_tracks is None:
            all_tracks = tracks
        alive_ids = {int(track.track_id) for track in all_tracks}
        for track_id in [tid for tid in self._states if tid not in alive_ids]:
            del self._states[track_id]

    def _should_recognize(self, state: _TrackState, now: datetime) -> bool:
        if state.analysis is None or state.last_attempt_at is None:
            return True
        interval_ms = self._params.recognition_interval_ms
        if interval_ms <= 0:
            return True
        elapsed_ms = (now - state.last_attempt_at).total_seconds() * 1000.0
        # 时钟回拨（elapsed < 0）视为未到期，沿用上次结果
        return elapsed_ms >= interval_ms

    def _to_tracking_detection(self, detection: FaceDetection) -> TrackingDetection | None:
        try:
            raw_bbox = tuple(float(value) for value in detection.bbox)
            if len(raw_bbox) != 4:
                raise ValueError("bbox 必须包含 4 个坐标")
            bbox = (raw_bbox[0], raw_bbox[1], raw_bbox[2], raw_bbox[3])
            return TrackingDetection(
                bbox=bbox,
                score=float(detection.score),
                landmarks=_landmarks_to_array(detection.landmarks),
            )
        except (ValidationError, TypeError, ValueError) as exc:
            log_event(
                self._logger,
                logging.WARNING,
                "invalid_detection",
                "检测结果非法，已忽略该检测",
                error=redact_text(str(exc)) or exc.__class__.__name__,
                error_type=exc.__class__.__name__,
            )
            return None

    def _recognize_track(
        self,
        track: Track,
        image: NDArray[np.uint8],
        width: int,
        height: int,
        snapshot: GallerySnapshot,
        state: _TrackState,
        now_local: datetime,
    ) -> None:
        del now_local  # 保留参数便于后续按时段调整识别策略
        landmarks, landmark_error = validate_landmarks(
            track.landmarks, width=width, height=height, bbox=track.bbox
        )
        if landmarks is None:
            self._reject_track(track, state, landmark_error or "landmarks_invalid")
            return

        try:
            pre_metrics = build_metrics(
                bbox=track.bbox,
                frame_width=width,
                frame_height=height,
                det_score=float(track.score),
                blur_score=0.0,
            )
        except ValidationError as exc:
            self._reject_track(track, state, f"invalid_quality_metrics:{exc}")
            return
        pre_quality = evaluate_recognition_quality(pre_metrics, self._params.quality)
        if not pre_quality.passed and pre_quality.reason is not FaceQualityRejection.BLURRY:
            reason = pre_quality.reason
            self._reject_track(
                track,
                state,
                reason.value if reason is not None else "quality_rejected",
                det_score=pre_metrics.det_score,
                face_size_px=pre_metrics.face_size_px,
                face_ratio=pre_metrics.face_ratio,
                blur_score=None,
            )
            return

        aligned = self._aligner.align(image, landmarks)
        if not self._is_valid_aligned(aligned):
            self._reject_track(track, state, "alignment_failed")
            return

        blur_score = float(laplacian_variance(aligned))
        metrics = build_metrics(
            bbox=track.bbox,
            frame_width=width,
            frame_height=height,
            det_score=float(track.score),
            blur_score=blur_score,
        )
        quality = evaluate_recognition_quality(metrics, self._params.quality)
        if not quality.passed:
            post_reason = quality.reason
            self._reject_track(
                track,
                state,
                post_reason.value if post_reason is not None else "quality_rejected",
                det_score=metrics.det_score,
                face_size_px=metrics.face_size_px,
                face_ratio=metrics.face_ratio,
                blur_score=metrics.blur_score,
            )
            return

        liveness_result = self._liveness.check(aligned)
        skipped = bool(getattr(liveness_result, "skipped", False))
        liveness_passed: bool | None = None if skipped else bool(liveness_result.passed)

        raw_embedding = self._embedder.embed(aligned)
        embedding = self._normalize_embedding(raw_embedding)
        match = snapshot.match_embedding(
            embedding,
            threshold=self._params.similarity_threshold,
            ambiguity_margin=self._params.ambiguity_margin,
        )
        person = snapshot.person(match.person_id) if match.matched else None
        state.rejection_reason = None
        state.analysis = _TrackAnalysis(
            recognized=True,
            match=match,
            person=person,
            liveness_passed=liveness_passed,
            rejection_reason=None,
        )

    def _reject_track(
        self,
        track: Track,
        state: _TrackState,
        reason: str,
        *,
        det_score: float | None = None,
        face_size_px: float | None = None,
        face_ratio: float | None = None,
        blur_score: float | None = None,
    ) -> None:
        state.rejection_reason = reason
        state.analysis = _TrackAnalysis(
            recognized=False,
            match=None,
            person=None,
            liveness_passed=None,
            rejection_reason=reason,
        )
        self._counters.recognition_rejected += 1
        log_event(
            self._logger,
            logging.INFO,
            "recognition_quality_rejected",
            "人脸未通过识别前质量/对齐校验",
            track_id=track.track_id,
            reason=reason,
            det_score=det_score,
            face_size_px=face_size_px,
            face_ratio=face_ratio,
            blur_score=blur_score,
        )

    def _normalize_embedding(self, raw: object) -> NDArray[np.float32]:
        try:
            vector = np.asarray(raw, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise EmbeddingError(f"特征向量无法转换为 float32：{exc}") from exc
        expected_dim = int(self._embedder.dim)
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

    @staticmethod
    def _is_valid_aligned(aligned: object) -> TypeGuard[NDArray[np.uint8]]:
        return (
            isinstance(aligned, np.ndarray)
            and aligned.dtype == np.uint8
            and aligned.shape == _ALIGNED_SHAPE
        )

    def _build_annotations(
        self,
        tracks: Sequence[Track],
        outcomes: dict[int, AccessDecisionOutcome],
    ) -> list[BoxAnnotation]:
        annotations: list[BoxAnnotation] = []
        for track in tracks:
            state = self._states.get(track.track_id)
            analysis = state.analysis if state is not None else None
            outcome = outcomes.get(track.track_id)
            if (
                analysis is not None
                and analysis.recognized
                and analysis.match is not None
                and outcome is not None
            ):
                identity = _identity_label(analysis.match, analysis.person)
                annotations.append(
                    BoxAnnotation(
                        bbox=track.bbox,
                        label=f"{identity} | {outcome.reason_code.value}",
                        allowed=outcome.allowed,
                        highlight=True,
                        track_id=track.track_id,
                    )
                )
            else:
                reason = state.rejection_reason if state is not None else None
                reason_text = reason or "pending"
                annotations.append(
                    BoxAnnotation(
                        bbox=track.bbox,
                        label=f"face#{track.track_id} | low_quality:{reason_text}",
                        allowed=None,
                        highlight=False,
                        track_id=track.track_id,
                    )
                )
        return annotations

    def _preview_due(self, now: datetime) -> bool:
        if self._last_preview_at is None:
            return True
        min_interval = 1.0 / self._params.preview_fps
        elapsed = (now - self._last_preview_at).total_seconds()
        return elapsed >= min_interval

    def _publish_preview(
        self,
        image: NDArray[np.uint8],
        annotations: list[BoxAnnotation],
        now: datetime,
        frame_id: int | None,
    ) -> None:
        publisher = self._preview_publisher
        if publisher is None:
            return
        try:
            preview_jpeg = render_preview_jpeg(
                image,
                annotations,
                max_width_px=self._params.snapshot_max_width_px,
                jpeg_quality=self._params.preview_jpeg_quality,
                font_path=self._params.annotation_font_path,
                logger=self._logger,
            )
            publisher.publish_annotated(preview_jpeg, captured_at=now)
        except Exception as exc:  # noqa: BLE001 - 预览失败不影响主流程
            self._counters.preview_failures += 1
            log_event(
                self._logger,
                logging.WARNING,
                "preview_publish_failed",
                "预览帧渲染或发布失败",
                frame_id=frame_id,
                error=redact_text(str(exc)) or exc.__class__.__name__,
                error_type=exc.__class__.__name__,
            )
            return
        self._last_preview_at = now
        self._counters.preview_published += 1

    def _render_snapshot_cached(
        self,
        image: NDArray[np.uint8],
        annotations: list[BoxAnnotation],
        cache: dict[str, Any],
    ) -> tuple[bytes | None, str | None]:
        """同帧多条事件复用同一次抓拍渲染结果。"""
        if cache["ready"]:
            return cache["data"], cache["error"]
        cache["ready"] = True
        try:
            data = self._snapshot_renderer(image, annotations)
            if not isinstance(data, (bytes, bytearray)):
                raise TypeError(f"抓拍渲染器必须返回 bytes，收到 {type(data).__name__}")
            cache["data"] = bytes(data)
            cache["error"] = None
        except Exception as exc:  # noqa: BLE001 - 抓拍失败仍落库
            cache["data"] = None
            cache["error"] = redact_text(str(exc)) or exc.__class__.__name__
        return cache["data"], cache["error"]


__all__ = [
    "FramePipeline",
    "FrameResult",
    "PipelineSettings",
    "PipelineSettingsError",
    "PipelineStats",
    "PreviewPublisher",
]
