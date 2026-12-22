"""推理服务进程组装根（DESIGN 5.7 / 6.3 / 9.3）。

职责：

1. 校验推理服务只绑定 ``127.0.0.1``（内部 HTTP 无鉴权，禁止对外暴露）；
2. 校验数据库 schema 版本（迁移由 Web 服务独占执行，不匹配立即以中文错误退出）；
3. 组装数据库/仓储/媒体存储/模型/底库/活体/执行器/对齐器/流水线/内部 HTTP；
4. 启动三个后台线程与 uvicorn 事件循环线程：
   - 采集线程：``source.read()`` → ``FrameHub.publish``，异常记日志并自动重试不崩溃；
   - 流水线线程：按 ``pipeline.detect_fps`` 节流取最新帧 → ``pipeline.process_frame``；
   - 底库轮询线程：``gallery.poll_forever`` 兜底重载；
5. 处理 SIGINT/SIGTERM，按 ``stop_event → hub.close → source.close → 置 uvicorn
   should_exit → join 线程 → db.dispose`` 的顺序优雅关闭（总预算小于 systemd
   ``TimeoutStopSec=20``）；
6. 所有日志经 :func:`log_event` 输出，错误文本统一 :func:`redact_text` 脱敏。

依赖全部通过 :class:`ServiceDependencies` 可注入，便于单元/集成测试在无真实权重、
无摄像头的情况下驱动完整进程生命周期。HTTP 提取/抓拍与流水线线程共用
``InternalApiContext.inference_lock``，保证检测/特征模型串行访问。
"""

from __future__ import annotations

import contextlib
import logging
import math
import signal
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from face_access.inference.gallery import GalleryManager
from face_access.inference.internal_api import (
    InternalApiContext,
    build_extractor,
    create_internal_app,
)
from face_access.inference.pipeline import FramePipeline
from face_access.inference.runtime import (
    CameraMonitor,
    PipelineMetricsTracker,
    default_disk_free,
)
from face_access.infrastructure.capture.frame_hub import FrameHub
from face_access.infrastructure.capture.rtsp_source import create_frame_source
from face_access.infrastructure.clock import SystemClock
from face_access.infrastructure.config import Settings
from face_access.infrastructure.db.engine import Database
from face_access.infrastructure.db.repository import Repositories, create_repositories
from face_access.infrastructure.db.schema_version import (
    SchemaVersionError,
    verify_schema_version,
)
from face_access.infrastructure.logging_setup import (
    log_event,
    redact_text,
    setup_logging,
)
from face_access.infrastructure.media.local_store import LocalMediaStore
from face_access.infrastructure.vision.actuator import create_actuator
from face_access.infrastructure.vision.face_aligner import FivePointFaceAligner
from face_access.infrastructure.vision.liveness import create_liveness_checker
from face_access.infrastructure.vision.loader import load_vision_models

_LOGGER = logging.getLogger("face_access.inference")

_ALLOWED_BIND_HOSTS = frozenset({"127.0.0.1"})
_CAPTURE_IDLE_WAIT_SECONDS = 0.02
_SERVER_POLL_INTERVAL_SECONDS = 0.05


@dataclass(slots=True)
class ServiceDependencies:
    """可注入的依赖工厂/对象（全部可选，默认使用生产实现）。"""

    clock: Any = None
    monotonic: Callable[[], float] = time.monotonic
    logger: logging.Logger | None = None
    hub: Any = None
    stop_event: threading.Event | None = None
    configure_logging: bool = True

    load_models: Callable[[Settings, logging.Logger], Any] | None = None
    create_database: Callable[[Settings], Any] | None = None
    create_repositories: Callable[[Any], Any] | None = None
    create_media_store: Callable[[Path], Any] | None = None
    create_source: Callable[[Settings, Any, logging.Logger], Any] | None = None
    create_gallery: Callable[[Settings, Any, Any, Any, logging.Logger], Any] | None = None
    create_pipeline: Callable[[Settings, Mapping[str, Any]], Any] | None = None
    create_extractor: Callable[[Settings, Mapping[str, Any]], Any] | None = None
    create_liveness: Callable[[Settings], Any] | None = None
    create_actuator: Callable[[Settings, logging.Logger], Any] | None = None
    create_aligner: Callable[[Settings], Any] | None = None
    create_app: Callable[[InternalApiContext], Any] | None = None
    create_server: Callable[[Any, Settings, float], Any] | None = None
    disk_free_fn: Callable[[Path], int] | None = None

    gallery_init_max_attempts: int = 3
    gallery_init_retry_delay_s: float = 0.5
    capture_error_retry_delay_s: float | None = None
    stats_log_interval_seconds: float = 60.0
    join_timeout_seconds: float = 3.0
    shutdown_budget_seconds: float = 12.0
    uvicorn_graceful_shutdown_seconds: float = 3.0
    install_signal_handlers: bool = True


# --------------------------------------------------------------------------- 默认工厂


def _default_load_models(settings: Settings, logger: logging.Logger) -> Any:
    return load_vision_models(settings, logger=logger)


def _default_create_source(
    settings: Settings, clock: Any, logger: logging.Logger
) -> Any:
    return create_frame_source(settings.camera, clock=clock, logger=logger)


def _default_create_gallery(
    settings: Settings,
    repos: Repositories,
    models: Any,
    clock: Any,
    logger: logging.Logger,
) -> GalleryManager:
    embedder_version = str(
        getattr(models.embedder, "version", None)
        or getattr(models.manifest, "embedder_version", "")
    )
    return GalleryManager(
        repos.face_template,
        repos.gallery_state,
        embedder_version=embedder_version,
        embedding_dim=int(models.embedder.dim),
        clock=clock,
        logger=logger,
        poll_interval_seconds=float(settings.gallery.poll_interval_seconds),
    )


def _default_create_pipeline(settings: Settings, kwargs: Mapping[str, Any]) -> Any:
    return FramePipeline.from_settings(settings, **kwargs)


def _default_create_aligner(_settings: Settings) -> Any:
    return FivePointFaceAligner()


def _default_create_liveness(settings: Settings) -> Any:
    return create_liveness_checker(settings.liveness)


def _default_create_actuator(settings: Settings, logger: logging.Logger) -> Any:
    return create_actuator(settings.actuator, logger=logger)


def _default_create_server(app: Any, settings: Settings, graceful_timeout_s: float) -> Any:
    import uvicorn

    config = uvicorn.Config(
        app,
        host=str(settings.inference.host).strip(),
        port=int(settings.inference.port),
        log_config=None,
        access_log=False,
        timeout_graceful_shutdown=max(1, int(math.ceil(graceful_timeout_s))),
    )
    return uvicorn.Server(config)


# --------------------------------------------------------------------------- 启动校验


def validate_bind_host(settings: Settings) -> str:
    """校验推理服务绑定地址；仅允许回环 ``127.0.0.1``，否则返回中文错误消息。"""
    host = str(settings.inference.host).strip()
    if host not in _ALLOWED_BIND_HOSTS:
        return (
            f"推理服务内部 HTTP 无鉴权，只允许绑定 127.0.0.1"
            f"（当前配置 inference.host={host!r}），拒绝启动"
        )
    return ""


# --------------------------------------------------------------------------- 线程体


def _source_state(source: Any) -> str | None:
    state = getattr(source, "state", None)
    return state if isinstance(state, str) else None


def _capture_loop(
    *,
    source: Any,
    hub: Any,
    monitor: CameraMonitor,
    stop_event: threading.Event,
    tracking_reset_event: threading.Event,
    logger: logging.Logger,
    retry_delay_s: float,
) -> None:
    """采集线程：读帧 → 发布到 FrameHub；异常记录并自动恢复，不因单次失败退出。"""
    opened = False
    last_frame_id: int | None = None
    try:
        while not stop_event.is_set():
            try:
                if not opened:
                    source.open()
                    opened = True
                    source_state = _source_state(source)
                    if source_state is not None:
                        monitor.sync_source(
                            state=source_state,
                            reconnect_count=getattr(source, "reconnect_count", None),
                        )
                frame = source.read()
            except Exception as exc:  # noqa: BLE001 - 采集线程不得因输入源异常退出
                safe_message = redact_text(str(exc)) or exc.__class__.__name__
                log_event(
                    logger,
                    logging.WARNING,
                    "capture_read_failed",
                    "采集帧读取失败，将自动重试",
                    error_type=exc.__class__.__name__,
                    error=safe_message,
                    retry_delay_s=retry_delay_s,
                )
                monitor.record_error(safe_message)
                tracking_reset_event.set()
                opened = False
                with contextlib.suppress(Exception):
                    source.close()
                if stop_event.wait(retry_delay_s):
                    break
                continue

            source_state = _source_state(source)
            if source_state is not None:
                monitor.sync_source(
                    state=source_state,
                    reconnect_count=getattr(source, "reconnect_count", None),
                )
            if frame is None:
                if bool(getattr(source, "at_eof", False)):
                    monitor.set_state("idle")
                    if stop_event.wait(_CAPTURE_IDLE_WAIT_SECONDS):
                        break
                elif stop_event.wait(_CAPTURE_IDLE_WAIT_SECONDS):
                    break
                continue

            hub.publish(frame)
            monitor.record_frame(frame.captured_at)
            frame_id = getattr(frame, "frame_id", None)
            if isinstance(frame_id, int) and not isinstance(frame_id, bool):
                if last_frame_id is not None and frame_id <= last_frame_id:
                    tracking_reset_event.set()
                last_frame_id = frame_id
    except Exception as exc:  # noqa: BLE001 - 兜底，避免线程静默死亡
        log_event(
            logger,
            logging.ERROR,
            "capture_thread_failed",
            "采集线程发生未预期异常",
            error_type=exc.__class__.__name__,
            error=redact_text(str(exc)),
        )
        stop_event.set()
    finally:
        with contextlib.suppress(Exception):
            source.close()


def _pipeline_loop(
    *,
    pipeline: Any,
    hub: Any,
    metrics: PipelineMetricsTracker,
    inference_lock: threading.Lock,
    stop_event: threading.Event,
    tracking_reset_event: threading.Event,
    logger: logging.Logger,
    detect_fps: float,
    fatal_errors: list[BaseException],
) -> None:
    """流水线线程：按 ``detect_fps`` 节流取最新帧处理，丢弃积压旧帧。"""
    interval = 1.0 / detect_fps if detect_fps > 0 else 0.0
    last_seq = -1
    next_due = 0.0
    try:
        while not stop_event.is_set():
            if tracking_reset_event.is_set():
                tracking_reset_event.clear()
                with inference_lock:
                    pipeline.reset_tracking()
                log_event(
                    logger,
                    logging.INFO,
                    "pipeline_tracking_reset",
                    "输入源帧序号回退或采集重连，已重置跟踪器",
                )
            now = time.monotonic()
            if next_due > now:
                stop_event.wait(min(next_due - now, _SERVER_POLL_INTERVAL_SECONDS))
                continue

            frame = None
            latest = hub.latest()
            if latest is not None and latest[0] > last_seq:
                seq, frame = latest
                if last_seq >= 0 and seq > last_seq + 1:
                    metrics.record_backlog_dropped(seq - last_seq - 1)
                last_seq = seq
            else:
                waited = hub.wait_for_frame(last_seq, timeout=0.1)
                if waited is not None and waited[0] > last_seq:
                    seq, frame = waited
                    if last_seq >= 0 and seq > last_seq + 1:
                        metrics.record_backlog_dropped(seq - last_seq - 1)
                    last_seq = seq
                elif stop_event.is_set() or hub.closed:
                    break
                else:
                    if tracking_reset_event.is_set():
                        continue
                    stop_event.wait(_CAPTURE_IDLE_WAIT_SECONDS)
                    continue
            if frame is None:
                continue

            try:
                with inference_lock:
                    result = pipeline.process_frame(frame)
            except Exception as exc:  # noqa: BLE001 - 流水线意外异常视为致命
                log_event(
                    logger,
                    logging.ERROR,
                    "pipeline_thread_failed",
                    "流水线线程发生未预期异常，服务将停止",
                    error_type=exc.__class__.__name__,
                    error=redact_text(str(exc)),
                )
                fatal_errors.append(exc)
                stop_event.set()
                break
            metrics.record_result(result)
            next_due = time.monotonic() + interval
    except Exception as exc:  # noqa: BLE001 - 兜底
        log_event(
            logger,
            logging.ERROR,
            "pipeline_thread_failed",
            "流水线线程发生未预期异常，服务将停止",
            error_type=exc.__class__.__name__,
            error=redact_text(str(exc)),
        )
        fatal_errors.append(exc)
        stop_event.set()


def _gallery_loop(
    *, gallery: Any, stop_event: threading.Event, logger: logging.Logger
) -> None:
    try:
        gallery.poll_forever(stop_event)
    except Exception as exc:  # noqa: BLE001 - 轮询线程不得静默死亡
        log_event(
            logger,
            logging.ERROR,
            "gallery_thread_failed",
            "底库轮询线程发生未预期异常",
            error_type=exc.__class__.__name__,
            error=redact_text(str(exc)),
        )


# --------------------------------------------------------------------------- 服务主体


def _log_stats(
    *,
    logger: logging.Logger,
    pipeline: Any,
    metrics: PipelineMetricsTracker,
    monitor: CameraMonitor,
) -> None:
    try:
        stats = pipeline.stats()
        snapshot = metrics.snapshot()
        camera = monitor.snapshot()
    except Exception:  # noqa: BLE001 - 统计日志失败不影响主循环
        logger.debug("采集运行统计失败", exc_info=True)
        return
    dropped = (
        int(stats.frames_skipped_stale)
        + int(stats.frames_skipped_invalid)
        + int(stats.frames_errored)
        + int(snapshot.backlog_dropped)
    )
    log_event(
        logger,
        logging.INFO,
        "pipeline_stats",
        "推理服务运行统计",
        frames_processed=int(stats.frames_processed),
        dropped_frames=dropped,
        events_emitted=int(stats.events_emitted),
        avg_detect_ms=snapshot.avg_detect_ms,
        avg_embed_ms=snapshot.avg_embed_ms,
        avg_frame_ms=snapshot.avg_frame_ms,
        camera_state=camera.state,
        camera_fps=camera.fps_est,
        reconnects_total=camera.reconnects_total,
        degraded=bool(stats.degraded),
    )


def _report_startup_failure(logger: logging.Logger, message: str) -> int:
    safe = redact_text(message)
    print(f"推理服务启动失败：{safe}", file=sys.stderr)
    log_event(
        logger,
        logging.ERROR,
        "inference_startup_failed",
        "推理服务启动失败",
        error=safe,
    )
    return 1


def run_inference_service(
    config: Settings,
    *,
    dependencies: ServiceDependencies | None = None,
) -> int:
    """启动推理服务并阻塞直到停止信号；返回进程退出码（0 正常，1 失败）。"""
    deps = dependencies if dependencies is not None else ServiceDependencies()
    if deps.configure_logging:
        setup_logging(config, "inference")
    logger = deps.logger if deps.logger is not None else _LOGGER

    host_message = validate_bind_host(config)
    if host_message:
        return _report_startup_failure(logger, host_message)

    try:
        verify_schema_version(config.app.db_path)
    except SchemaVersionError as exc:
        return _report_startup_failure(logger, str(exc))
    except Exception as exc:  # noqa: BLE001 - 校验阶段异常同样中文退出
        return _report_startup_failure(
            logger, f"数据库 schema 校验失败：{redact_text(str(exc))}"
        )

    resource_label = "初始化"
    database: Any = None
    source: Any = None
    hub: Any = None
    monitor: CameraMonitor | None = None
    metrics: PipelineMetricsTracker | None = None
    pipeline: Any = None
    stop_event: threading.Event | None = None

    try:
        resource_label = "数据库连接"
        factory_database = deps.create_database or (lambda s: Database.from_config(s))
        database = factory_database(config)

        resource_label = "仓储"
        factory_repos = deps.create_repositories or create_repositories
        repos = factory_repos(database)

        resource_label = "媒体存储"
        factory_media = deps.create_media_store or LocalMediaStore
        media = factory_media(config.app.media_dir)

        clock = deps.clock if deps.clock is not None else SystemClock()

        resource_label = "模型加载"
        factory_models = deps.load_models or _default_load_models
        models = factory_models(config, logger)

        resource_label = "底库初始化"
        factory_gallery = deps.create_gallery or _default_create_gallery
        gallery = factory_gallery(config, repos, models, clock, logger)
        gallery.initialize(
            max_attempts=deps.gallery_init_max_attempts,
            retry_delay_s=deps.gallery_init_retry_delay_s,
        )

        resource_label = "活体/执行器/对齐器"
        factory_liveness = deps.create_liveness or _default_create_liveness
        liveness = factory_liveness(config)
        factory_actuator = deps.create_actuator or _default_create_actuator
        actuator = factory_actuator(config, logger)
        factory_aligner = deps.create_aligner or _default_create_aligner
        aligner = factory_aligner(config)

        resource_label = "帧交换区"
        hub = deps.hub if deps.hub is not None else FrameHub()
        stop_event = deps.stop_event if deps.stop_event is not None else threading.Event()

        resource_label = "识别流水线"
        pipeline_kwargs: dict[str, Any] = {
            "detector": models.detector,
            "embedder": models.embedder,
            "aligner": aligner,
            "gallery": gallery,
            "events": repos.event,
            "media": media,
            "actuator": actuator,
            "liveness": liveness,
            "clock": clock,
            "logger": logger,
            "preview_publisher": hub,
        }
        factory_pipeline = deps.create_pipeline or _default_create_pipeline
        pipeline = factory_pipeline(config, pipeline_kwargs)

        resource_label = "提取器与内部 API"
        extractor_kwargs: dict[str, Any] = {
            "detector": models.detector,
            "embedder": models.embedder,
            "aligner": aligner,
            "logger": logger,
        }
        if deps.create_extractor is not None:
            extractor = deps.create_extractor(config, extractor_kwargs)
        else:
            extractor = build_extractor(settings=config, **extractor_kwargs)

        monitor = CameraMonitor(
            source_type=str(config.camera.source_type),
            monotonic=deps.monotonic,
        )
        metrics = PipelineMetricsTracker()
        context = InternalApiContext(
            settings=config,
            hub=hub,
            monitor=monitor,
            metrics=metrics,
            pipeline=pipeline,
            gallery=gallery,
            extractor=extractor,
            models=models,
            liveness=liveness,
            actuator=actuator,
            clock=clock,
            logger=logger,
            disk_free_fn=deps.disk_free_fn or default_disk_free,
            monotonic=deps.monotonic,
        )
        factory_app = deps.create_app or create_internal_app
        app = factory_app(context)

        resource_label = "帧源"
        factory_source = deps.create_source or _default_create_source
        source = factory_source(config, clock, logger)

        resource_label = "HTTP 服务器"
        factory_server = deps.create_server or _default_create_server
        server = factory_server(app, config, deps.uvicorn_graceful_shutdown_seconds)

        resource_label = "后台线程"
        inference_lock = context.inference_lock
        tracking_reset_event = threading.Event()
        retry_delay = (
            deps.capture_error_retry_delay_s
            if deps.capture_error_retry_delay_s is not None
            else min(float(config.camera.reconnect.min_delay_s), 1.0)
        )
        fatal_errors: list[BaseException] = []
        server_errors: list[BaseException] = []

        def _run_server() -> None:
            try:
                server.run()
            except SystemExit as exc:
                code = exc.code
                if code not in (None, 0):
                    server_errors.append(exc)
            except BaseException as exc:  # noqa: BLE001 - 启动/运行异常转主线程处理
                server_errors.append(exc)

        capture_thread = threading.Thread(
            target=_capture_loop,
            kwargs={
                "source": source,
                "hub": hub,
                "monitor": monitor,
                "stop_event": stop_event,
                "tracking_reset_event": tracking_reset_event,
                "logger": logger,
                "retry_delay_s": retry_delay,
            },
            name="inference-capture",
            daemon=True,
        )
        pipeline_thread = threading.Thread(
            target=_pipeline_loop,
            kwargs={
                "pipeline": pipeline,
                "hub": hub,
                "metrics": metrics,
                "inference_lock": inference_lock,
                "stop_event": stop_event,
                "tracking_reset_event": tracking_reset_event,
                "logger": logger,
                "detect_fps": float(config.pipeline.detect_fps),
                "fatal_errors": fatal_errors,
            },
            name="inference-pipeline",
            daemon=True,
        )
        gallery_thread = threading.Thread(
            target=_gallery_loop,
            kwargs={"gallery": gallery, "stop_event": stop_event, "logger": logger},
            name="inference-gallery",
            daemon=True,
        )
        server_thread = threading.Thread(
            target=_run_server,
            name="inference-http",
            daemon=True,
        )
    except Exception as exc:  # noqa: BLE001 - 启动阶段任何异常均中文退出
        safe = redact_text(str(exc)) or exc.__class__.__name__
        if database is not None:
            with contextlib.suppress(Exception):
                dispose = getattr(database, "dispose", None)
                if callable(dispose):
                    dispose()
        if source is not None:
            with contextlib.suppress(Exception):
                source.close()
        return _report_startup_failure(
            logger, f"{resource_label}失败：{safe}（{exc.__class__.__name__}）"
        )

    assert stop_event is not None  # noqa: S101 - 类型收窄
    assert monitor is not None  # noqa: S101
    assert metrics is not None  # noqa: S101
    assert pipeline is not None  # noqa: S101

    previous_handlers: dict[signal.Signals, Any] = {}
    can_install_signals = (
        deps.install_signal_handlers
        and threading.current_thread() is threading.main_thread()
    )
    if can_install_signals:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                previous_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _make_signal_handler(stop_event, logger))
            except (ValueError, OSError, RuntimeError):
                previous_handlers.pop(sig, None)

    exit_code = 0
    gallery_exit_logged = False
    try:
        log_event(
            logger,
            logging.INFO,
            "inference_service_starting",
            "推理服务正在启动",
            host=str(config.inference.host).strip(),
            port=int(config.inference.port),
            camera_source_type=str(config.camera.source_type),
            detect_fps=float(config.pipeline.detect_fps),
        )
        for thread in (capture_thread, pipeline_thread, gallery_thread, server_thread):
            thread.start()

        stats_interval = float(deps.stats_log_interval_seconds)
        last_stats_at = deps.monotonic()
        while True:
            # 先判致命错误：流水线线程会同时置 stop_event 并记录 fatal_errors
            if fatal_errors:
                exit_code = 1
                break
            if stop_event.is_set():
                break
            if not server_thread.is_alive():
                if not stop_event.is_set():
                    exit_code = 1
                    if server_errors:
                        server_exc = server_errors[0]
                        detail = (
                            redact_text(str(server_exc)) or server_exc.__class__.__name__
                        )
                    else:
                        detail = "HTTP 服务器意外退出"
                    log_event(
                        logger,
                        logging.ERROR,
                        "inference_http_failed",
                        "推理服务 HTTP 监听失败或意外退出",
                        host=str(config.inference.host).strip(),
                        port=int(config.inference.port),
                        error=detail,
                    )
                    print(
                        "推理服务启动失败：无法监听 "
                        f"{str(config.inference.host).strip()}:{int(config.inference.port)}"
                        f"（{detail}），请检查端口是否被占用",
                        file=sys.stderr,
                    )
                break
            if not capture_thread.is_alive() and not stop_event.is_set():
                exit_code = 1
                log_event(
                    logger,
                    logging.ERROR,
                    "inference_capture_stopped",
                    "采集线程意外退出，服务将停止",
                )
                break
            if (
                not gallery_thread.is_alive()
                and not stop_event.is_set()
                and not gallery_exit_logged
            ):
                gallery_exit_logged = True
                log_event(
                    logger,
                    logging.WARNING,
                    "inference_gallery_poll_stopped",
                    "底库轮询线程已退出（HTTP 重载仍可用）",
                )
            now = deps.monotonic()
            if stats_interval > 0 and now - last_stats_at >= stats_interval:
                last_stats_at = now
                _log_stats(
                    logger=logger,
                    pipeline=pipeline,
                    metrics=metrics,
                    monitor=monitor,
                )
            stop_event.wait(_SERVER_POLL_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        exit_code = 0
    finally:
        _shutdown_service(
            stop_event=stop_event,
            hub=hub,
            source=source,
            server=server,
            server_thread=server_thread,
            pipeline_thread=pipeline_thread,
            capture_thread=capture_thread,
            gallery_thread=gallery_thread,
            database=database,
            logger=logger,
            monotonic=deps.monotonic,
            join_timeout=deps.join_timeout_seconds,
            budget=deps.shutdown_budget_seconds,
        )
        for sig, handler in previous_handlers.items():
            with contextlib.suppress(ValueError, OSError, RuntimeError):
                signal.signal(sig, handler)

    return exit_code


def _make_signal_handler(
    stop_event: threading.Event, logger: logging.Logger
) -> Callable[[int, Any], None]:
    def _handler(signum: int, _frame: Any) -> None:
        try:
            name = signal.Signals(signum).name
        except ValueError:
            name = str(signum)
        stop_event.set()
        with contextlib.suppress(Exception):
            log_event(
                logger,
                logging.INFO,
                "inference_signal_received",
                "收到停止信号，准备优雅关闭",
                signal=name,
            )

    return _handler


def _shutdown_service(
    *,
    stop_event: threading.Event,
    hub: Any,
    source: Any,
    server: Any,
    server_thread: threading.Thread,
    pipeline_thread: threading.Thread,
    capture_thread: threading.Thread,
    gallery_thread: threading.Thread,
    database: Any,
    logger: logging.Logger,
    monotonic: Callable[[], float],
    join_timeout: float,
    budget: float,
) -> None:
    """优雅关闭：置 stop → 唤醒等待者 → 关帧源/HTTP → 限时 join → 释放数据库。"""
    started_at = monotonic()
    stop_event.set()
    if hub is not None:
        with contextlib.suppress(Exception):
            hub.close()
    if source is not None:
        with contextlib.suppress(Exception):
            source.close()
    if server is not None:
        with contextlib.suppress(Exception):
            server.should_exit = True

    deadline = started_at + max(0.0, float(budget))
    for thread, name in (
        (server_thread, "http"),
        (pipeline_thread, "pipeline"),
        (capture_thread, "capture"),
        (gallery_thread, "gallery"),
    ):
        if thread is None or not thread.is_alive():
            continue
        remaining = deadline - monotonic()
        if remaining <= 0:
            log_event(
                logger,
                logging.WARNING,
                "inference_shutdown_timeout",
                "关闭预算已耗尽，线程未退出",
                thread_name=name,
            )
            continue
        thread.join(timeout=min(float(join_timeout), remaining))
        if thread.is_alive():
            log_event(
                logger,
                logging.WARNING,
                "inference_shutdown_timeout",
                "线程未在时限内退出",
                thread_name=name,
                timeout_s=round(float(join_timeout), 3),
            )

    if database is not None:
        try:
            dispose = getattr(database, "dispose", None)
            if callable(dispose):
                dispose()
        except Exception as exc:  # noqa: BLE001 - 关闭失败仅记录
            log_event(
                logger,
                logging.WARNING,
                "database_dispose_failed",
                "释放数据库连接池失败",
                error_type=exc.__class__.__name__,
                error=redact_text(str(exc)),
            )
    log_event(
        logger,
        logging.INFO,
        "inference_service_stopped",
        "推理服务已停止",
        duration_ms=round((monotonic() - started_at) * 1000.0, 3),
    )


__all__ = [
    "ServiceDependencies",
    "run_inference_service",
    "validate_bind_host",
]
