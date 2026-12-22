"""推理服务内部 HTTP API（DESIGN 6.3，仅绑定 127.0.0.1，无鉴权、不写库）。

端点：

- ``GET  /internal/health``：始终 200，状态体现在 ``status`` 字段；
- ``GET  /internal/preview.mjpg``：MJPEG 流（``multipart/x-mixed-replace; boundary=frame``），
  支持多消费者并发，无帧时每 500 ms 推送一张占位 JPEG；
- ``GET  /internal/preview/frame``：单帧 JPEG（``annotated=1|0``，默认 1），无帧 503 ``no_frame``；
- ``POST /internal/faces/extract``：multipart ``file`` 上传提取（不写库）；
- ``POST /internal/faces/capture``：取当前最新原始帧提取，无新鲜帧 503 ``camera_unavailable``；
- ``POST /internal/gallery/reload``：重载底库快照（加锁串行化，失败 500 ``gallery_load_failed``）；
- ``GET  /internal/gallery/status``：与健康检查 ``gallery`` 节相同。

统一错误信封：``{"error": {"code": "...", "message": "..."}}``（与 M5 ``inference_client``
的 ``_error_code`` 解析兼容）。所有推理调用（HTTP 提取/抓拍与流水线线程）共用
``context.inference_lock`` 串行访问检测/特征模型，HTTP 处理器通过线程池执行同步推理，
避免阻塞事件循环。
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from face_access import __version__
from face_access.domain.quality import QualityThresholds
from face_access.inference.extraction import ExtractionError, ExtractionResult, FaceExtractor
from face_access.inference.multipart import MultipartParseError, parse_multipart
from face_access.inference.runtime import (
    DISK_WARNING_THRESHOLD_BYTES,
    CameraMonitor,
    PipelineMetricsTracker,
    build_models_health,
    default_disk_free,
)
from face_access.infrastructure.logging_setup import log_event, redact_text
from face_access.infrastructure.media.image_codec import encode_jpeg, resize_max_width

_LOGGER = logging.getLogger("face_access.inference.api")

_MJPEG_BOUNDARY = "frame"
_MJPEG_MEDIA_TYPE = f"multipart/x-mixed-replace; boundary={_MJPEG_BOUNDARY}"
_PLACEHOLDER_INTERVAL_SECONDS = 0.5
_PLACEHOLDER_WIDTH = 640
_PLACEHOLDER_HEIGHT = 360
_MAX_FPS = 60.0
_MIN_QUALITY = 1
_MAX_QUALITY = 95
_MULTIPART_OVERHEAD_BYTES = 64 * 1024
_STREAM_POLL_TIMEOUT = 0.05
_STREAM_ANNOTATED = "1"

_HTTP_STATUS_CODES: dict[int, tuple[str, str]] = {
    400: ("bad_request", "请求格式错误"),
    404: ("not_found", "接口不存在"),
    405: ("method_not_allowed", "请求方法不被允许"),
    422: ("validation_error", "请求参数校验失败"),
    500: ("internal_error", "推理服务内部错误"),
    503: ("service_unavailable", "服务暂不可用"),
}


class ApiError(Exception):
    """内部 API 可预期错误（HTTP 状态码 + 统一错误码 + 中文消息）。"""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = code
        self.message = message


@dataclass(slots=True)
class InternalApiContext:
    """内部 API 依赖集合（由组装根注入；测试可构造替身）。"""

    settings: Any
    hub: Any
    monitor: CameraMonitor
    metrics: PipelineMetricsTracker
    pipeline: Any
    gallery: Any
    extractor: FaceExtractor
    models: Any
    liveness: Any
    actuator: Any
    clock: Any
    inference_lock: threading.Lock = field(default_factory=threading.Lock)
    reload_lock: threading.Lock = field(default_factory=threading.Lock)
    logger: logging.Logger = _LOGGER
    disk_free_fn: Callable[[Path], int] = default_disk_free
    monotonic: Callable[[], float] = time.monotonic
    start_monotonic: float = field(default_factory=time.monotonic)
    disk_warning_interval_seconds: float = 3600.0
    placeholder_interval_seconds: float = _PLACEHOLDER_INTERVAL_SECONDS


# --------------------------------------------------------------------------- 工具


def error_response(status_code: int, code: str, message: str) -> JSONResponse:
    """统一错误信封响应。"""
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )


def _parse_annotated(raw: str | None) -> bool:
    """解析 ``annotated`` 参数：缺失/空 → True；``1``/``true``、``0``/``false``；其他非法。"""
    if raw is None:
        return True
    value = raw.strip().lower()
    if value == "":
        return True
    if value in ("1", "true"):
        return True
    if value in ("0", "false"):
        return False
    raise ApiError(400, "invalid_request", "annotated 只能是 1 或 0")


def _parse_fps(raw: str | None, *, default: float, maximum: float) -> float:
    if raw is None or raw.strip() == "":
        return float(min(default, maximum, _MAX_FPS))
    try:
        value = float(raw)
    except ValueError as exc:
        raise ApiError(400, "invalid_request", "fps 必须为正数") from exc
    if not math.isfinite(value) or value <= 0:
        raise ApiError(400, "invalid_request", "fps 必须为正数")
    return float(min(value, maximum, _MAX_FPS))


def _parse_quality(raw: str | None, *, default: int, maximum: int) -> int:
    upper = max(_MIN_QUALITY, min(int(maximum), _MAX_QUALITY))
    if raw is None or raw.strip() == "":
        return max(_MIN_QUALITY, min(int(default), upper))
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ApiError(400, "invalid_request", "quality 必须为整数") from exc
    if value < _MIN_QUALITY:
        raise ApiError(400, "invalid_request", "quality 必须为 1~95 的整数")
    return int(min(value, upper))


def _part_frame(jpeg: bytes) -> bytes:
    header = (
        f"--{_MJPEG_BOUNDARY}\r\n"
        "Content-Type: image/jpeg\r\n"
        f"Content-Length: {len(jpeg)}\r\n\r\n"
    ).encode("ascii")
    return header + jpeg + b"\r\n"


def _is_valid_image(image: Any) -> bool:
    return (
        isinstance(image, np.ndarray)
        and image.dtype == np.uint8
        and image.ndim == 3
        and image.shape[2] == 3
        and image.shape[0] > 0
        and image.shape[1] > 0
    )


def _placeholder_jpeg(state: str, quality: int) -> bytes:
    """生成“无画面/重连中”占位 JPEG（纯 ASCII 文案，避免字体依赖）。"""
    image = np.full((_PLACEHOLDER_HEIGHT, _PLACEHOLDER_WIDTH, 3), 24, dtype=np.uint8)
    labels = {
        "connecting": "CONNECTING...",
        "reconnecting": "RECONNECTING...",
        "idle": "NO SIGNAL",
        "streaming": "NO FRAME",
    }
    subtitle = labels.get(state, "NO SIGNAL")
    cv2.putText(
        image,
        "NO SIGNAL",
        (190, 165),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (200, 200, 200),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        subtitle,
        (235, 215),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (140, 140, 140),
        1,
        cv2.LINE_AA,
    )
    return encode_jpeg(image, quality=quality)


# --------------------------------------------------------------------------- 工厂


def create_internal_app(context: InternalApiContext) -> FastAPI:
    """构造内部 HTTP FastAPI 应用（依赖全部来自 ``context``）。"""
    settings = context.settings
    hub = context.hub
    logger = context.logger

    max_upload_bytes = int(getattr(settings.web, "max_upload_bytes", 10 * 1024 * 1024))
    max_body_bytes = max_upload_bytes + _MULTIPART_OVERHEAD_BYTES
    max_frame_age_s = float(getattr(settings.camera, "max_frame_age_ms", 1500)) / 1000.0
    stall_timeout_s = float(getattr(settings.camera, "stall_timeout_s", 3.0))
    preview_fps_limit = float(getattr(settings.pipeline, "preview_fps", 10.0))
    preview_quality_limit = int(getattr(settings.pipeline, "preview_jpeg_quality", 80))
    snapshot_max_width = int(getattr(settings.pipeline, "snapshot_max_width_px", 1280))
    detect_fps_target = float(getattr(settings.pipeline, "detect_fps", 5.0))

    placeholder_cache: dict[tuple[str, int], bytes] = {}
    placeholder_lock = threading.Lock()
    disk_warning_lock = threading.Lock()
    disk_last_warned_at: list[float | None] = [None]

    # ------------------------------------------------------------- 同步执行体
    def _run_extract_bytes(data: bytes) -> ExtractionResult:
        with context.inference_lock:
            try:
                return context.extractor.extract_bytes(data)
            except ExtractionError:
                raise
            except Exception as exc:  # noqa: BLE001 - 统一转 500，避免泄漏内部细节
                context.extractor.log_internal_error(exc)
                raise ApiError(500, "internal_error", "人脸提取失败") from exc

    def _run_extract_image(image: Any) -> ExtractionResult:
        with context.inference_lock:
            try:
                return context.extractor.extract_image(image)
            except ExtractionError:
                raise
            except Exception as exc:  # noqa: BLE001
                context.extractor.log_internal_error(exc)
                raise ApiError(500, "internal_error", "人脸提取失败") from exc

    def _encode_raw_frame(image: Any, quality: int | None = None) -> bytes:
        if not _is_valid_image(image):
            raise ApiError(503, "no_frame", "当前没有可用的摄像头画面")
        try:
            resized = resize_max_width(image, snapshot_max_width)
            return encode_jpeg(
                resized,
                quality=preview_quality_limit if quality is None else quality,
            )
        except Exception as exc:  # noqa: BLE001
            log_event(
                logger,
                logging.WARNING,
                "preview_encode_failed",
                "原始预览帧编码失败",
                error_type=exc.__class__.__name__,
                error=redact_text(str(exc)),
            )
            raise ApiError(503, "no_frame", "当前没有可用的摄像头画面") from exc

    def _get_placeholder(state: str, quality: int) -> bytes:
        key = (state, quality)
        with placeholder_lock:
            cached = placeholder_cache.get(key)
            if cached is not None:
                return cached
        jpeg = _placeholder_jpeg(state, quality)
        with placeholder_lock:
            placeholder_cache.setdefault(key, jpeg)
            return placeholder_cache[key]

    def _gallery_node() -> dict[str, Any]:
        status = context.gallery.status()
        return {
            "version": int(status.version),
            "persons": int(status.persons),
            "templates": int(status.template_count),
            "usable_templates": int(status.usable_template_count),
            "skipped_model_mismatch": int(status.skipped_model_mismatch),
            "loaded_at": status.loaded_at.isoformat(),
            "stale": bool(status.stale),
        }

    def _disk_warning_message() -> str | None:
        try:
            free = int(context.disk_free_fn(Path(settings.app.media_dir)))
        except OSError:
            return None
        if free >= DISK_WARNING_THRESHOLD_BYTES:
            return None
        now = context.monotonic()
        should_log = False
        with disk_warning_lock:
            last = disk_last_warned_at[0]
            if last is None or now - last >= context.disk_warning_interval_seconds:
                disk_last_warned_at[0] = now
                should_log = True
        if should_log:
            log_event(
                logger,
                logging.WARNING,
                "disk_space_low",
                "媒体目录所在磁盘剩余空间不足 500 MB",
                free_bytes=free,
                threshold_bytes=DISK_WARNING_THRESHOLD_BYTES,
                media_dir=str(settings.app.media_dir),
            )
        free_mb = free // (1024 * 1024)
        return f"媒体目录所在磁盘剩余空间不足 500 MB（当前约 {free_mb} MB）"

    def _health_payload() -> dict[str, Any]:
        camera = context.monitor.snapshot()
        stats = context.pipeline.stats()
        metrics = context.metrics.snapshot()
        gallery_status = context.gallery.status()
        dropped = (
            int(stats.frames_skipped_stale)
            + int(stats.frames_skipped_invalid)
            + int(stats.frames_errored)
            + int(metrics.backlog_dropped)
        )
        warnings: list[str] = []
        disk_message = _disk_warning_message()
        if disk_message is not None:
            warnings.append(disk_message)
        stalled = camera.stall_seconds > stall_timeout_s
        degraded = (
            camera.state != "streaming"
            or stalled
            or bool(stats.degraded)
            or bool(gallery_status.stale)
            or not bool(gallery_status.initialized)
        )
        liveness_enabled = bool(getattr(context.liveness, "enabled", False))
        liveness_provider = str(getattr(settings.liveness, "provider", "noop"))
        actuator_type = str(
            getattr(context.actuator, "actuator_type", getattr(settings.actuator, "type", "noop"))
        )
        uptime = max(0.0, context.monotonic() - context.start_monotonic)
        return {
            "status": "degraded" if degraded else "ok",
            "version": __version__,
            "uptime_s": round(uptime, 3),
            "camera": camera.to_dict(),
            "pipeline": {
                "detect_fps_target": detect_fps_target,
                "avg_detect_ms": metrics.avg_detect_ms,
                "avg_embed_ms": metrics.avg_embed_ms,
                "avg_frame_ms": metrics.avg_frame_ms,
                "frames_processed": int(stats.frames_processed),
                "dropped_frames": dropped,
                "events_emitted_total": int(stats.events_emitted),
                "degraded": bool(stats.degraded),
                "consecutive_errors": int(stats.consecutive_errors),
                "last_frame_ms": stats.last_frame_ms,
            },
            "gallery": _gallery_node(),
            "models": build_models_health(context.models),
            "liveness": {"enabled": liveness_enabled, "provider": liveness_provider},
            "actuator": {"type": actuator_type},
            "warnings": warnings,
        }

    def _frame_is_fresh(frame: Any) -> bool:
        captured_at = getattr(frame, "captured_at", None)
        now = context.clock.now()
        if not isinstance(captured_at, datetime) or captured_at.tzinfo is None:
            return False
        if captured_at.utcoffset() is None:
            return False
        age = (now - captured_at).total_seconds()
        return -1.0 <= age <= max_frame_age_s

    # ------------------------------------------------------------- 应用与处理器
    app = FastAPI(
        title="face-access-inference-internal",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.context = context

    @app.exception_handler(ApiError)
    async def _handle_api_error(_request: Request, exc: ApiError) -> Response:
        if exc.status_code >= 500:
            log_event(
                logger,
                logging.ERROR,
                "internal_api_error",
                "内部 API 处理失败",
                code=exc.code,
                status=exc.status_code,
                detail=exc.message,
            )
        return error_response(exc.status_code, exc.code, exc.message)

    @app.exception_handler(ExtractionError)
    async def _handle_extraction_error(_request: Request, exc: ExtractionError) -> Response:
        if exc.status_code >= 500:
            log_event(
                logger,
                logging.ERROR,
                "internal_api_error",
                "内部 API 处理失败",
                code=exc.code,
                status=exc.status_code,
                detail=exc.message,
            )
        return error_response(exc.status_code, exc.code, exc.message)

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(
        _request: Request, exc: StarletteHTTPException
    ) -> Response:
        status = int(exc.status_code)
        code, message = _HTTP_STATUS_CODES.get(status, ("http_error", f"HTTP 错误（{status}）"))
        headers = dict(exc.headers) if exc.headers else None
        response = error_response(status, code, message)
        if headers:
            response.headers.update(headers)
        return response

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _request: Request, _exc: RequestValidationError
    ) -> Response:
        return error_response(422, "validation_error", "请求参数校验失败")

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception) -> Response:
        log_event(
            logger,
            logging.ERROR,
            "internal_api_unhandled_exception",
            "内部 API 未捕获异常",
            path=request.url.path,
            error_type=exc.__class__.__name__,
            error=redact_text(str(exc)),
        )
        return error_response(500, "internal_error", "推理服务内部错误")

    # ------------------------------------------------------------- 端点
    @app.get("/internal/health")
    async def health() -> Response:
        return JSONResponse(status_code=200, content=_health_payload())

    @app.get("/internal/gallery/status")
    async def gallery_status() -> Response:
        return JSONResponse(status_code=200, content=_gallery_node())

    @app.post("/internal/gallery/reload")
    async def gallery_reload() -> Response:
        def _reload() -> dict[str, Any]:
            with context.reload_lock:
                try:
                    outcome = context.gallery.reload(force=False)
                except Exception as exc:  # noqa: BLE001 - 兜底为 gallery_load_failed
                    message = redact_text(str(exc)) or exc.__class__.__name__
                    log_event(
                        logger,
                        logging.ERROR,
                        "gallery_reload_failed",
                        "底库重载发生未预期异常",
                        error=message,
                        error_type=exc.__class__.__name__,
                    )
                    raise ApiError(500, "gallery_load_failed", "底库重载失败") from exc
                if outcome.error is not None or outcome.stale:
                    detail = redact_text(str(outcome.error or "未知错误"))
                    log_event(
                        logger,
                        logging.ERROR,
                        "gallery_reload_failed",
                        "底库重载失败，保留旧快照",
                        error=detail,
                        stale=bool(outcome.stale),
                    )
                    raise ApiError(500, "gallery_load_failed", f"底库重载失败：{detail}")
                snapshot = outcome.snapshot
                return {
                    "version": int(snapshot.version),
                    "persons": len(snapshot.persons),
                    "templates": int(snapshot.template_count),
                    "usable_templates": int(snapshot.usable_template_count),
                    "skipped_model_mismatch": int(snapshot.skipped_model_mismatch),
                    "loaded_at": snapshot.loaded_at.isoformat(),
                }

        payload = await run_in_threadpool(_reload)
        return JSONResponse(status_code=200, content=payload)

    @app.post("/internal/faces/extract")
    async def faces_extract(request: Request) -> Response:
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                declared = int(content_length)
            except ValueError:
                declared = 0
            if declared > max_body_bytes:
                raise ApiError(400, "image_too_large", "上传内容大小超过上限")
        body = await request.body()
        if len(body) > max_body_bytes:
            raise ApiError(400, "image_too_large", "上传内容大小超过上限")
        content_type = request.headers.get("content-type")
        try:
            form = parse_multipart(content_type, body)
        except MultipartParseError as exc:
            raise ApiError(400, "invalid_multipart", f"multipart 请求体非法：{exc}") from exc
        part = form.get("file")
        if part is None:
            raise ApiError(400, "bad_request", "缺少 file 字段")
        data = bytes(part.data)
        if len(data) > max_upload_bytes:
            raise ApiError(400, "image_too_large", "图片大小超过上限")
        result = await run_in_threadpool(_run_extract_bytes, data)
        return JSONResponse(status_code=200, content=result.to_dict())

    @app.post("/internal/faces/capture")
    async def faces_capture() -> Response:
        latest = hub.latest()
        if latest is None or not _frame_is_fresh(latest[1]):
            raise ApiError(503, "camera_unavailable", "当前没有可用的摄像头画面，请稍后重试")
        frame = latest[1]
        result = await run_in_threadpool(_run_extract_image, frame.image)
        return JSONResponse(status_code=200, content=result.to_dict())

    @app.get("/internal/preview/frame")
    async def preview_frame(request: Request) -> Response:
        annotated = _parse_annotated(request.query_params.get("annotated"))
        if annotated:
            item = hub.latest_annotated()
            if item is None:
                raise ApiError(503, "no_frame", "当前没有可用的摄像头画面")
            jpeg = bytes(item[1])
        else:
            latest = hub.latest()
            if latest is None:
                raise ApiError(503, "no_frame", "当前没有可用的摄像头画面")
            jpeg = await run_in_threadpool(_encode_raw_frame, latest[1].image)
        return Response(
            content=jpeg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/internal/preview.mjpg")
    async def preview_mjpeg(request: Request) -> Response:
        annotated = _parse_annotated(request.query_params.get("annotated"))
        fps = _parse_fps(
            request.query_params.get("fps"),
            default=preview_fps_limit,
            maximum=preview_fps_limit,
        )
        quality = _parse_quality(
            request.query_params.get("quality"),
            default=preview_quality_limit,
            maximum=preview_quality_limit,
        )
        min_interval = 1.0 / fps if fps > 0 else 0.0
        placeholder_interval = float(context.placeholder_interval_seconds)

        def _latest(seq_after: int) -> tuple[int, bytes] | None:
            if annotated:
                item = hub.latest_annotated()
                if item is not None and item[0] > seq_after:
                    return int(item[0]), bytes(item[1])
                return None
            latest = hub.latest()
            if latest is not None and latest[0] > seq_after:
                return int(latest[0]), _encode_raw_frame(latest[1].image, quality)
            return None

        def _wait(seq_after: int, timeout: float) -> tuple[int, bytes] | None:
            if annotated:
                item = hub.wait_for_annotated(seq_after, timeout)
                if item is None:
                    return None
                return int(item[0]), bytes(item[1])
            latest = hub.wait_for_frame(seq_after, timeout)
            if latest is None:
                return None
            return int(latest[0]), _encode_raw_frame(latest[1].image, quality)

        async def _event_stream() -> AsyncIterator[bytes]:
            loop = asyncio.get_running_loop()
            last_seq = -1
            last_sent: float | None = None
            try:
                while not hub.closed:
                    if await request.is_disconnected():
                        break
                    now = loop.time()
                    if last_sent is not None and now - last_sent < min_interval:
                        await asyncio.sleep(
                            min(min_interval - (now - last_sent), _STREAM_POLL_TIMEOUT)
                        )
                        continue
                    try:
                        item = await run_in_threadpool(_latest, last_seq)
                    except ApiError:
                        item = None
                    if item is not None and item[0] > last_seq:
                        last_seq = item[0]
                        last_sent = loop.time()
                        yield _part_frame(item[1])
                        continue
                    waited: tuple[int, bytes] | None
                    try:
                        waited = await asyncio.to_thread(_wait, last_seq, _STREAM_POLL_TIMEOUT)
                    except ApiError:
                        waited = None
                    if waited is not None and waited[0] > last_seq:
                        last_seq = waited[0]
                        last_sent = loop.time()
                        yield _part_frame(waited[1])
                        continue
                    now = loop.time()
                    if last_sent is None or now - last_sent >= placeholder_interval:
                        state = context.monitor.state
                        placeholder = _get_placeholder(state, quality)
                        last_sent = now
                        yield _part_frame(placeholder)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - 流内异常记录后结束
                log_event(
                    logger,
                    logging.WARNING,
                    "preview_stream_failed",
                    "预览流异常结束",
                    error_type=exc.__class__.__name__,
                    error=redact_text(str(exc)),
                )

        return StreamingResponse(
            _event_stream(),
            media_type=_MJPEG_MEDIA_TYPE,
            headers={
                "Cache-Control": "no-cache, no-store",
                "Pragma": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def build_extractor(
    *,
    settings: Any,
    detector: Any,
    embedder: Any,
    aligner: Any,
    logger: logging.Logger | None = None,
) -> FaceExtractor:
    """按配置构造 :class:`FaceExtractor`。"""
    thresholds = QualityThresholds(
        min_face_size_px=float(settings.quality.min_face_size_px),
        min_face_ratio=float(settings.quality.min_face_ratio),
        min_det_score=float(settings.quality.min_det_score),
        min_blur_score=float(settings.quality.min_blur_score),
    )
    return FaceExtractor(
        detector=detector,
        embedder=embedder,
        aligner=aligner,
        thresholds=thresholds,
        max_upload_pixels=int(settings.quality.max_upload_pixels),
        aligned_jpeg_quality=int(settings.pipeline.snapshot_jpeg_quality),
        logger=logger,
    )


__all__ = [
    "ApiError",
    "InternalApiContext",
    "build_extractor",
    "create_internal_app",
    "error_response",
]
