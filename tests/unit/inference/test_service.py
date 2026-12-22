"""推理服务组装根与线程体单元测试（DESIGN 5.7 / 6.3 / 9.3）。

覆盖：绑定地址/schema/模型/底库/帧源/HTTP 监听失败的中文退出路径、
采集线程异常恢复与帧号回退、流水线线程节流/积压丢帧/跟踪重置/致命错误、
关闭顺序与预算超时、信号处理安装与恢复、日志事件、``__main__`` 入口。
"""

from __future__ import annotations

import logging
import signal
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _helpers import (
    DEFAULT_NOW,
    DIM,
    EMBEDDER_VERSION,
    VEC_A,
    FakeClock,
    FakeEventRepository,
    FakeGalleryStateRepository,
    FakeMediaStore,
    FakeTemplateRepository,
    make_detection,
    make_gallery,
    make_template_record,
)
from fastapi.testclient import TestClient

from face_access.application.ports import Frame
from face_access.inference import __main__ as inference_main
from face_access.inference.gallery import (
    GalleryManager,
    GalleryStatus,
    ReloadOutcome,
)
from face_access.inference.runtime import CameraMonitor, PipelineMetricsTracker
from face_access.inference.service import (
    ServiceDependencies,
    _capture_loop,
    _default_create_gallery,
    _default_create_server,
    _gallery_loop,
    _make_signal_handler,
    _pipeline_loop,
    run_inference_service,
    validate_bind_host,
)
from face_access.infrastructure.capture.frame_hub import FrameHub
from face_access.infrastructure.config import Settings, load_config
from face_access.infrastructure.db.schema_version import EXPECTED_SCHEMA_VERSION
from face_access.infrastructure.vision import (
    FakeFaceDetector,
    FakeFaceEmbedder,
    FivePointFaceAligner,
    NoopAccessActuator,
    NoopLivenessChecker,
)

_BIG_DISK = 10 * 1024**3


# --------------------------------------------------------------------------- 基础替身


class _LogCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []
        self._lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        with self._lock:
            self.records.append(record)

    def events(self, event: str) -> list[logging.LogRecord]:
        with self._lock:
            return [r for r in self.records if getattr(r, "event", None) == event]


_LOGGER_COUNTER = {"n": 0}


def make_test_logger(prefix: str) -> tuple[logging.Logger, _LogCapture]:
    _LOGGER_COUNTER["n"] += 1
    logger = logging.getLogger(f"face_access.test.service.{prefix}.{_LOGGER_COUNTER['n']}")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    capture = _LogCapture()
    logger.handlers = [capture]
    return logger, capture


class _MonotonicClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.value = float(start)
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self.value

    def advance(self, seconds: float) -> float:
        with self._lock:
            self.value += float(seconds)
            return self.value


@dataclass
class FakeDatabase:
    events: list[str] | None = None
    dispose_error: BaseException | None = None
    disposed: int = 0

    def dispose(self) -> None:
        self.disposed += 1
        if self.events is not None:
            self.events.append("db.dispose")
        if self.dispose_error is not None:
            raise self.dispose_error


class RecordingHub(FrameHub):
    def __init__(self, events: list[str] | None = None) -> None:
        super().__init__()
        self.events = events
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        if self.events is not None:
            self.events.append("hub.close")
        super().close()


class FakeSource:
    """可脚本控制的帧源：可注入指定次数的读取失败与自定义 frame_id 序列。"""

    def __init__(
        self,
        *,
        image: Any = None,
        frame_ids: list[int] | None = None,
        fail_reads: int = 0,
        clock: FakeClock | None = None,
        events: list[str] | None = None,
        read_interval: float = 0.004,
        at_eof: bool = False,
        state: str | None = None,
    ) -> None:
        self.image = image if image is not None else np.zeros((48, 64, 3), dtype=np.uint8)
        self.frame_ids = list(frame_ids) if frame_ids is not None else None
        self.fail_reads = fail_reads
        self.clock = clock if clock is not None else FakeClock()
        self.events = events
        self.read_interval = read_interval
        self.at_eof = at_eof
        self.state = state
        self.reconnect_count = 0
        self.opened = 0
        self.close_calls = 0
        self.read_count = 0
        self._index = 0
        self._next_id = 0

    def open(self) -> None:
        self.opened += 1

    def read(self) -> Frame | None:
        self.read_count += 1
        if self.fail_reads > 0:
            self.fail_reads -= 1
            raise RuntimeError("模拟取流失败")
        if self.read_interval > 0:
            time.sleep(self.read_interval)
        if self.frame_ids is not None:
            if self._index >= len(self.frame_ids):
                return None
            frame_id = self.frame_ids[self._index]
        else:
            frame_id = self._next_id
        self._index += 1
        self._next_id += 1
        return Frame(image=self.image, captured_at=self.clock.now(), frame_id=frame_id)

    def close(self) -> None:
        self.close_calls += 1
        if self.events is not None:
            self.events.append("source.close")


class FakeServer:
    """替换 uvicorn.Server 的替身：记录应退出标记并在收到后结束 run()。"""

    def __init__(
        self,
        *,
        events: list[str] | None = None,
        fail_with: BaseException | None = None,
        system_exit_code: int | None = None,
        shutdown_wait: threading.Event | None = None,
        wait_until_exit: bool = False,
    ) -> None:
        self._should_exit = False
        self.events = events
        self.app: Any = None
        self.fail_with = fail_with
        self.system_exit_code = system_exit_code
        self.shutdown_wait = shutdown_wait
        self.wait_until_exit = wait_until_exit
        self.thread: threading.Thread | None = None
        self.started = threading.Event()

    @property
    def should_exit(self) -> bool:
        return self._should_exit

    @should_exit.setter
    def should_exit(self, value: bool) -> None:
        if value and not self._should_exit and self.events is not None:
            self.events.append("server.should_exit")
        self._should_exit = bool(value)

    def run(self) -> None:
        self.thread = threading.current_thread()
        self.started.set()
        if self.fail_with is not None:
            raise self.fail_with
        if self.system_exit_code is not None:
            raise SystemExit(self.system_exit_code)
        while not self._should_exit:
            time.sleep(0.005)
        if self.wait_until_exit and self.shutdown_wait is not None:
            self.shutdown_wait.wait(5.0)


class SignalTriggeringServer(FakeServer):
    """在 run() 内读取已安装的 SIGTERM 处理器并触发它（不发送真实 OS 信号）。"""

    def __init__(self) -> None:
        super().__init__()
        self.installed_sigterm: Any = None

    def run(self) -> None:
        self.thread = threading.current_thread()
        self.installed_sigterm = signal.getsignal(signal.SIGTERM)
        self.started.set()

        def _trigger() -> None:
            time.sleep(0.08)
            handler = self.installed_sigterm
            if callable(handler):
                handler(signal.SIGTERM, None)

        threading.Thread(target=_trigger, name="test-signal-trigger", daemon=True).start()
        while not self._should_exit:
            time.sleep(0.005)


class FakeGallery:
    def __init__(
        self,
        *,
        status: GalleryStatus | None = None,
        poll_until_stopped: bool = True,
        poll_error: BaseException | None = None,
    ) -> None:
        self.status_obj = status or make_gallery_status()
        self.poll_until_stopped = poll_until_stopped
        self.poll_error = poll_error
        self.init_error: BaseException | None = None
        self.initialized_calls: list[tuple[int, float]] = []
        self.reload_calls: list[bool] = []
        self.reload_error: BaseException | None = None
        self.poll_calls = 0
        self.poll_stopped = threading.Event()

    def initialize(self, *, max_attempts: int = 3, retry_delay_s: float = 0.5) -> None:
        self.initialized_calls.append((max_attempts, retry_delay_s))
        if self.init_error is not None:
            raise self.init_error

    def status(self) -> GalleryStatus:
        return self.status_obj

    def reload(self, *, force: bool = False) -> ReloadOutcome:
        self.reload_calls.append(bool(force))
        if self.reload_error is not None:
            raise self.reload_error
        return ReloadOutcome(
            snapshot=make_gallery(),
            reloaded=True,
            duration_ms=1.0,
            error=None,
            stale=False,
        )

    def poll_forever(self, stop_event: threading.Event) -> None:
        self.poll_calls += 1
        if self.poll_error is not None:
            raise self.poll_error
        if self.poll_until_stopped:
            stop_event.wait(3.0)
        self.poll_stopped.set()


class FakePipeline:
    def __init__(
        self,
        *,
        delay: float = 0.0,
        fail_with: BaseException | None = None,
        stats: Any | None = None,
    ) -> None:
        self.delay = delay
        self.fail_with = fail_with
        self.stats_obj = stats or make_pipeline_stats()
        self.processed_frames: list[Frame] = []
        self.reset_calls = 0
        self.started = threading.Event()
        self.lock_held: list[bool] = []
        self.lock: threading.Lock | None = None

    def process_frame(self, frame: Frame) -> Any:
        self.started.set()
        if self.lock is not None:
            acquired = self.lock.acquire(blocking=False)
            if acquired:
                self.lock.release()
            self.lock_held.append(not acquired)
        if self.delay > 0:
            time.sleep(self.delay)
        if self.fail_with is not None:
            raise self.fail_with
        self.processed_frames.append(frame)
        self.stats_obj.frames_processed = len(self.processed_frames)
        return SimpleNamespace(
            processed=True, detect_ms=10.0, recognize_ms=5.0, total_ms=20.0
        )

    def stats(self) -> Any:
        return self.stats_obj

    def reset_tracking(self) -> None:
        self.reset_calls += 1


def make_pipeline_stats(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        "frames_processed": 0,
        "frames_skipped_stale": 0,
        "frames_skipped_invalid": 0,
        "frames_errored": 0,
        "events_emitted": 0,
        "degraded": False,
        "consecutive_errors": 0,
        "last_frame_ms": 0.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def make_gallery_status(**overrides: Any) -> GalleryStatus:
    values: dict[str, Any] = {
        "version": 1,
        "initialized": True,
        "stale": False,
        "persons": 2,
        "template_count": 2,
        "usable_template_count": 2,
        "skipped_model_mismatch": 0,
        "skipped_invalid": 0,
        "loaded_at": DEFAULT_NOW,
        "embedder_version": EMBEDDER_VERSION,
        "embedding_dim": DIM,
        "last_error": None,
        "last_reload_duration_ms": 1.0,
        "reload_count": 1,
    }
    values.update(overrides)
    return GalleryStatus(**values)


def make_models() -> SimpleNamespace:
    detector = FakeFaceDetector(default=(make_detection(),))
    embedder = FakeFaceEmbedder(dim=DIM, version=EMBEDDER_VERSION, default_vector=VEC_A)
    manifest = SimpleNamespace(
        detector=SimpleNamespace(
            id="fake-detector",
            sha256="a" * 64,
            input=SimpleNamespace(shape=(1, 3, 640, 640)),
        ),
        embedder=SimpleNamespace(
            id="fake-embedder",
            sha256="b" * 64,
            input=SimpleNamespace(shape=(1, 3, 112, 112)),
        ),
        embedder_version=EMBEDDER_VERSION,
    )
    return SimpleNamespace(detector=detector, embedder=embedder, manifest=manifest)


# --------------------------------------------------------------------------- 环境构建


def _merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


_SETTINGS_COUNTER = {"n": 0}


def _load_settings(
    write_config: Any,
    tmp_path: Path,
    overrides: dict[str, Any] | None = None,
) -> Settings:
    _SETTINGS_COUNTER["n"] += 1
    data: dict[str, Any] = {
        "app": {"data_dir": str(tmp_path / "data")},
        "logging": {"level": "DEBUG"},
        "inference": {"host": "127.0.0.1", "port": 8123},
        "pipeline": {"detect_fps": 120.0},
        "gallery": {"poll_interval_seconds": 10.0},
    }
    if overrides:
        data = _merge(data, overrides)
    path = write_config(data, directory=tmp_path / f"cfg-{_SETTINGS_COUNTER['n']}")
    return load_config(path)


def make_db(data_dir: Path, version: str | None = EXPECTED_SCHEMA_VERSION) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "face_access.db"
    con = sqlite3.connect(db_path)
    try:
        if version is not None:
            con.execute("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)")
            con.execute("INSERT INTO alembic_version (version_num) VALUES (?)", (version,))
        con.commit()
    finally:
        con.close()
    return db_path


@dataclass
class ServiceStack:
    settings: Settings
    deps: ServiceDependencies
    database: FakeDatabase
    repos: SimpleNamespace
    media: FakeMediaStore
    clock: FakeClock
    models: Any
    gallery: FakeGallery
    pipeline: FakePipeline
    hub: RecordingHub
    source: FakeSource
    server: FakeServer
    stop_event: threading.Event
    events: list[str]
    logs: _LogCapture
    logger: logging.Logger

    def run(self) -> int:
        return run_inference_service(self.settings, dependencies=self.deps)


@dataclass
class _ServiceRun:
    thread: threading.Thread
    result: dict[str, Any] = field(default_factory=dict)

    def join(self, timeout: float = 5.0) -> int:
        self.thread.join(timeout=timeout)
        assert not self.thread.is_alive(), "推理服务线程未在时限内退出"
        assert "code" in self.result, "推理服务线程未返回退出码"
        return int(self.result["code"])


def wait_until(predicate: Any, *, timeout: float = 4.0, message: str = "等待条件超时") -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError(message)


def start_service(stack: ServiceStack) -> _ServiceRun:
    holder: dict[str, Any] = {}

    def _target() -> None:
        holder["code"] = stack.run()

    thread = threading.Thread(target=_target, name="test-inference-service", daemon=True)
    thread.start()
    # result 字典与线程共享：join 时读取 holder
    run = _ServiceRun(thread=thread)
    run.result = holder
    return run


def build_service_stack(
    tmp_path: Path,
    write_config: Any,
    *,
    settings_overrides: dict[str, Any] | None = None,
    migrated: bool = True,
    schema_version: str | None = EXPECTED_SCHEMA_VERSION,
    source: FakeSource | None = None,
    pipeline: FakePipeline | None = None,
    gallery: FakeGallery | None = None,
    server: FakeServer | None = None,
    database: FakeDatabase | None = None,
    models: Any | None = None,
    deps_overrides: dict[str, Any] | None = None,
    install_signal_handlers: bool = False,
) -> ServiceStack:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    if migrated:
        make_db(data_dir, schema_version)
    settings = _load_settings(write_config, tmp_path, settings_overrides)
    logger, logs = make_test_logger("stack")
    events: list[str] = []
    clock = FakeClock()
    database = database if database is not None else FakeDatabase(events=events)
    repos = SimpleNamespace(
        event=FakeEventRepository(),
        face_template=FakeTemplateRepository(),
        gallery_state=FakeGalleryStateRepository(),
    )
    media = FakeMediaStore()
    models = models if models is not None else make_models()
    gallery = gallery if gallery is not None else FakeGallery()
    pipeline = pipeline if pipeline is not None else FakePipeline()
    source = source if source is not None else FakeSource(clock=clock, events=events)
    server = server if server is not None else FakeServer(events=events)
    hub = RecordingHub(events=events)
    stop_event = threading.Event()

    def _create_server(app: Any, _config: Settings, _timeout: float) -> FakeServer:
        server.app = app
        return server

    deps_kwargs: dict[str, Any] = {
        "clock": clock,
        "logger": logger,
        "hub": hub,
        "stop_event": stop_event,
        "configure_logging": False,
        "load_models": lambda _cfg, _log: models,
        "create_database": lambda _cfg: database,
        "create_repositories": lambda _db: repos,
        "create_media_store": lambda _path: media,
        "create_source": lambda _cfg, _clk, _log: source,
        "create_gallery": lambda _cfg, _r, _m, _c, _log: gallery,
        "create_pipeline": lambda _cfg, _kwargs: pipeline,
        "create_liveness": lambda _cfg: NoopLivenessChecker(),
        "create_actuator": lambda _cfg, _log: NoopAccessActuator(),
        "create_aligner": lambda _cfg: FivePointFaceAligner(),
        "create_server": _create_server,
        "disk_free_fn": lambda _path: _BIG_DISK,
        "gallery_init_max_attempts": 1,
        "gallery_init_retry_delay_s": 0.0,
        "capture_error_retry_delay_s": 0.004,
        "stats_log_interval_seconds": 0.02,
        "join_timeout_seconds": 1.0,
        "shutdown_budget_seconds": 5.0,
        "install_signal_handlers": install_signal_handlers,
    }
    if deps_overrides:
        deps_kwargs.update(deps_overrides)
    deps = ServiceDependencies(**deps_kwargs)
    return ServiceStack(
        settings=settings,
        deps=deps,
        database=database,
        repos=repos,
        media=media,
        clock=clock,
        models=models,
        gallery=gallery,
        pipeline=pipeline,
        hub=hub,
        source=source,
        server=server,
        stop_event=stop_event,
        events=events,
        logs=logs,
        logger=logger,
    )


def _unexpected(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("不应到达该依赖")


# --------------------------------------------------------------------------- 启动校验


def test_validate_bind_host_only_allows_loopback(write_config: Any, tmp_path: Path) -> None:
    assert validate_bind_host(_load_settings(write_config, tmp_path)) == ""
    assert validate_bind_host(
        _load_settings(write_config, tmp_path, {"inference": {"host": " 127.0.0.1 "}})
    ) == ""
    for host in ("0.0.0.0", "::1", "localhost", "192.168.1.10", "127.0.0.2"):
        settings = _load_settings(write_config, tmp_path, {"inference": {"host": host}})
        message = validate_bind_host(settings)
        assert "只允许绑定 127.0.0.1" in message
        assert host in message
        assert "拒绝启动" in message


def test_startup_rejects_non_loopback_host(
    write_config: Any, tmp_path: Path, capsys: Any
) -> None:
    settings = _load_settings(write_config, tmp_path, {"inference": {"host": "0.0.0.0"}})
    logger, logs = make_test_logger("bad_host")
    deps = ServiceDependencies(
        logger=logger,
        configure_logging=False,
        install_signal_handlers=False,
        create_database=_unexpected,
        create_source=_unexpected,
    )
    code = run_inference_service(settings, dependencies=deps)
    assert code == 1
    stderr = capsys.readouterr().err
    assert "推理服务启动失败：推理服务内部 HTTP 无鉴权，只允许绑定 127.0.0.1" in stderr
    assert "'0.0.0.0'" in stderr
    failures = logs.events("inference_startup_failed")
    assert len(failures) == 1
    assert failures[0].levelno == logging.ERROR
    assert "0.0.0.0" in failures[0].error
    assert logs.events("inference_service_starting") == []


def test_startup_rejects_uninitialized_database(
    write_config: Any, tmp_path: Path, capsys: Any
) -> None:
    settings = _load_settings(write_config, tmp_path)
    logger, logs = make_test_logger("no_db")
    deps = ServiceDependencies(
        logger=logger,
        configure_logging=False,
        install_signal_handlers=False,
        create_database=_unexpected,
    )
    code = run_inference_service(settings, dependencies=deps)
    assert code == 1
    stderr = capsys.readouterr().err
    assert "数据库结构版本不匹配：当前 未初始化" in stderr
    assert EXPECTED_SCHEMA_VERSION in stderr
    assert "请先启动 Web 管理服务完成数据库迁移" in stderr
    assert logs.events("inference_startup_failed")


def test_startup_rejects_wrong_schema_version(
    write_config: Any, tmp_path: Path, capsys: Any
) -> None:
    data_dir = tmp_path / "data"
    make_db(data_dir, version="0001_old_schema")
    settings = _load_settings(write_config, tmp_path)
    logger, _logs = make_test_logger("old_schema")
    deps = ServiceDependencies(
        logger=logger,
        configure_logging=False,
        install_signal_handlers=False,
        create_database=_unexpected,
    )
    code = run_inference_service(settings, dependencies=deps)
    assert code == 1
    stderr = capsys.readouterr().err
    assert "当前 0001_old_schema" in stderr
    assert f"期望 {EXPECTED_SCHEMA_VERSION}" in stderr
    assert "Traceback" not in stderr


def test_startup_model_load_failure(
    write_config: Any, tmp_path: Path, capsys: Any
) -> None:
    def bad_models(_cfg: Settings, _log: logging.Logger) -> Any:
        raise RuntimeError("模型清单文件不存在")

    stack = build_service_stack(
        tmp_path, write_config, deps_overrides={"load_models": bad_models}
    )
    code = stack.run()
    assert code == 1
    stderr = capsys.readouterr().err
    assert "推理服务启动失败：模型加载失败：模型清单文件不存在（RuntimeError）" in stderr
    assert stack.database.disposed == 1
    assert stack.source.opened == 0
    assert stack.hub.close_calls == 0
    failures = stack.logs.events("inference_startup_failed")
    assert len(failures) == 1
    assert "模型加载失败" in failures[0].error
    assert stack.logs.events("inference_service_starting") == []


def test_startup_gallery_init_failure(
    write_config: Any, tmp_path: Path, capsys: Any
) -> None:
    gallery = FakeGallery()
    gallery.init_error = RuntimeError("底库初始化失败（已尝试 1 次）：数据库锁定")
    stack = build_service_stack(tmp_path, write_config, gallery=gallery)
    code = stack.run()
    assert code == 1
    stderr = capsys.readouterr().err
    assert "底库初始化失败：底库初始化失败（已尝试 1 次）：数据库锁定" in stderr
    assert gallery.initialized_calls == [(1, 0.0)]
    assert stack.database.disposed == 1
    assert stack.logs.events("inference_service_starting") == []


def test_startup_source_failure_disposes_database(
    write_config: Any, tmp_path: Path, capsys: Any
) -> None:
    def bad_source(_cfg: Settings, _clk: Any, _log: logging.Logger) -> Any:
        raise RuntimeError("视频文件不存在")

    stack = build_service_stack(
        tmp_path, write_config, deps_overrides={"create_source": bad_source}
    )
    code = stack.run()
    assert code == 1
    stderr = capsys.readouterr().err
    assert "推理服务启动失败：帧源失败：视频文件不存在" in stderr
    assert stack.database.disposed == 1
    assert stack.server.app is None
    assert stack.logs.events("inference_service_starting") == []


def test_startup_http_bind_failure_reports_chinese_error(
    write_config: Any, tmp_path: Path, capsys: Any
) -> None:
    server = FakeServer(fail_with=OSError("地址已被占用"))
    stack = build_service_stack(tmp_path, write_config, server=server)
    run = start_service(stack)
    code = run.join(timeout=4.0)
    assert code == 1
    stderr = capsys.readouterr().err
    assert "推理服务启动失败：无法监听 127.0.0.1:8123（地址已被占用）" in stderr
    assert "请检查端口是否被占用" in stderr
    http_failed = stack.logs.events("inference_http_failed")
    assert len(http_failed) == 1
    assert http_failed[0].levelno == logging.ERROR
    assert http_failed[0].host == "127.0.0.1"
    assert http_failed[0].port == 8123
    assert "地址已被占用" in http_failed[0].error
    assert stack.database.disposed == 1
    assert stack.logs.events("inference_service_stopped")
    assert stack.source.close_calls >= 1


def test_startup_server_system_exit_nonzero_is_failure(
    write_config: Any, tmp_path: Path, capsys: Any
) -> None:
    server = FakeServer(system_exit_code=2)
    stack = build_service_stack(tmp_path, write_config, server=server)
    run = start_service(stack)
    assert run.join(timeout=4.0) == 1
    stderr = capsys.readouterr().err
    assert "推理服务启动失败：无法监听 127.0.0.1:8123（2）" in stderr
    assert stack.logs.events("inference_http_failed")


def test_default_create_server_builds_isolated_uvicorn_config(
    write_config: Any, tmp_path: Path
) -> None:
    settings = _load_settings(write_config, tmp_path)
    server = _default_create_server(object(), settings, 2.3)
    assert server.config.host == "127.0.0.1"
    assert server.config.port == 8123
    assert server.config.access_log is False
    assert server.config.log_config is None
    assert server.config.timeout_graceful_shutdown == 3


def test_default_create_gallery_uses_embedder_metadata(
    write_config: Any, tmp_path: Path
) -> None:
    settings = _load_settings(write_config, tmp_path)
    clock = FakeClock()
    logger, _logs = make_test_logger("gallery_factory")
    templates = FakeTemplateRepository(
        [make_template_record("p1", person_no="E001", person_name="Alice", vector=VEC_A)]
    )
    state = FakeGalleryStateRepository(version=1, clock=clock)
    repos = SimpleNamespace(face_template=templates, gallery_state=state)
    gallery = _default_create_gallery(settings, repos, make_models(), clock, logger)
    assert isinstance(gallery, GalleryManager)
    gallery.initialize(max_attempts=1, retry_delay_s=0.0)
    status = gallery.status()
    assert status.initialized is True
    assert status.version == 1
    assert status.template_count == 1
    assert status.embedder_version == EMBEDDER_VERSION
    assert status.embedding_dim == DIM


def test_configure_logging_invoked_when_enabled(
    write_config: Any, tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    settings = _load_settings(write_config, tmp_path, {"inference": {"host": "0.0.0.0"}})
    calls: list[tuple[Any, Any]] = []

    def fake_setup_logging(config: Any, service: Any) -> None:
        calls.append((config, service))

    monkeypatch.setattr("face_access.inference.service.setup_logging", fake_setup_logging)
    logger, _logs = make_test_logger("setup_logging")
    code = run_inference_service(
        settings,
        dependencies=ServiceDependencies(
            configure_logging=True,
            logger=logger,
            install_signal_handlers=False,
        ),
    )
    assert code == 1
    assert calls == [(settings, "inference")]
    assert "拒绝启动" in capsys.readouterr().err


# --------------------------------------------------------------------------- 服务生命周期


def test_service_runs_and_shuts_down_cleanly(
    write_config: Any, tmp_path: Path
) -> None:
    stack = build_service_stack(tmp_path, write_config)
    run = start_service(stack)
    wait_until(
        lambda: stack.pipeline.stats().frames_processed >= 2,
        message="流水线未处理任何帧",
    )
    wait_until(lambda: len(stack.logs.events("pipeline_stats")) >= 1, message="未输出统计日志")

    health = TestClient(stack.server.app).get("/internal/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["camera"]["state"] == "streaming"
    assert body["pipeline"]["frames_processed"] >= 2
    assert body["gallery"]["version"] == 1
    assert body["models"]["detector"]["id"] == "fake-detector"

    stack.stop_event.set()
    assert run.join(timeout=5.0) == 0

    starting = stack.logs.events("inference_service_starting")
    assert len(starting) == 1
    assert starting[0].host == "127.0.0.1"
    assert starting[0].port == 8123
    assert starting[0].camera_source_type == "file"
    assert starting[0].detect_fps == pytest.approx(120.0)

    stopped = stack.logs.events("inference_service_stopped")
    assert len(stopped) == 1
    assert stopped[0].duration_ms >= 0.0

    stats = stack.logs.events("pipeline_stats")
    assert stats[0].frames_processed >= 0
    assert stats[0].camera_state == "streaming"
    for attr in (
        "frames_processed",
        "dropped_frames",
        "events_emitted",
        "avg_detect_ms",
        "avg_embed_ms",
        "avg_frame_ms",
        "camera_state",
        "camera_fps",
        "reconnects_total",
        "degraded",
    ):
        assert hasattr(stats[0], attr)

    assert stack.database.disposed == 1
    assert stack.hub.closed is True
    assert stack.hub.close_calls == 1
    assert stack.source.close_calls >= 1
    assert stack.gallery.poll_calls == 1
    assert stack.gallery.poll_stopped.is_set()
    assert stack.server.should_exit is True
    assert stack.events[-1] == "db.dispose"
    assert stack.events.index("hub.close") < stack.events.index("server.should_exit")
    assert stack.events.index("server.should_exit") < stack.events.index("db.dispose")
    assert not any(
        thread.name.startswith("inference-") for thread in threading.enumerate()
    )


def test_service_recovers_from_capture_read_errors(
    write_config: Any, tmp_path: Path
) -> None:
    source = FakeSource(fail_reads=3, clock=FakeClock())
    stack = build_service_stack(tmp_path, write_config, source=source)
    run = start_service(stack)
    wait_until(
        lambda: stack.pipeline.stats().frames_processed >= 2,
        message="采集异常后未恢复发布帧",
    )
    wait_until(lambda: len(stack.logs.events("capture_read_failed")) == 3)
    assert source.opened >= 4  # 首次打开 + 每次失败后重新打开

    stack.stop_event.set()
    assert run.join(timeout=5.0) == 0

    context = stack.server.app.state.context
    snapshot = context.monitor.snapshot()
    assert snapshot.state == "streaming"
    assert snapshot.reconnects_total == 3
    assert snapshot.last_error is None
    failures = stack.logs.events("capture_read_failed")
    assert all(record.levelno == logging.WARNING for record in failures)
    assert all(record.error == "模拟取流失败" for record in failures)
    assert stack.pipeline.reset_calls >= 1
    assert stack.logs.events("pipeline_tracking_reset")


def test_service_frame_id_rollback_triggers_tracking_reset(
    write_config: Any, tmp_path: Path
) -> None:
    source = FakeSource(frame_ids=[1, 2, 3, 2, 3, 4], clock=FakeClock())
    stack = build_service_stack(tmp_path, write_config, source=source)
    run = start_service(stack)
    wait_until(
        lambda: stack.pipeline.reset_calls >= 1
        and len(stack.logs.events("pipeline_tracking_reset")) >= 1,
        message="frame_id 回退未触发跟踪重置",
    )
    stack.stop_event.set()
    assert run.join(timeout=5.0) == 0
    resets = stack.logs.events("pipeline_tracking_reset")
    assert resets[0].levelno == logging.INFO
    assert stack.logs.events("capture_read_failed") == []


def test_service_pipeline_fatal_error_stops_with_code_1(
    write_config: Any, tmp_path: Path
) -> None:
    pipeline = FakePipeline(fail_with=RuntimeError("流水线内部故障"))
    stack = build_service_stack(tmp_path, write_config, pipeline=pipeline)
    run = start_service(stack)
    assert run.join(timeout=5.0) == 1
    failed = stack.logs.events("pipeline_thread_failed")
    assert len(failed) == 1
    assert failed[0].levelno == logging.ERROR
    assert failed[0].error_type == "RuntimeError"
    assert failed[0].error == "流水线内部故障"
    assert stack.logs.events("inference_service_stopped")
    assert stack.database.disposed == 1
    assert stack.hub.closed is True


def test_service_gallery_poll_exit_is_nonfatal_and_logged_once(
    write_config: Any, tmp_path: Path
) -> None:
    gallery = FakeGallery(poll_until_stopped=False)
    stack = build_service_stack(tmp_path, write_config, gallery=gallery)
    run = start_service(stack)
    wait_until(lambda: len(stack.logs.events("inference_gallery_poll_stopped")) >= 1)
    time.sleep(0.15)
    warnings = stack.logs.events("inference_gallery_poll_stopped")
    assert len(warnings) == 1
    assert warnings[0].levelno == logging.WARNING

    # 轮询线程退出后 HTTP 重载仍可用
    response = TestClient(stack.server.app).post("/internal/gallery/reload", json={})
    assert response.status_code == 200
    assert gallery.reload_calls == [False]

    stack.stop_event.set()
    assert run.join(timeout=5.0) == 0


def test_service_gallery_poll_exception_logged(
    write_config: Any, tmp_path: Path
) -> None:
    gallery = FakeGallery(poll_error=RuntimeError("轮询异常"))
    stack = build_service_stack(tmp_path, write_config, gallery=gallery)
    run = start_service(stack)
    wait_until(lambda: len(stack.logs.events("gallery_thread_failed")) == 1)
    failed = stack.logs.events("gallery_thread_failed")[0]
    assert failed.levelno == logging.ERROR
    assert failed.error == "轮询异常"
    stack.stop_event.set()
    assert run.join(timeout=5.0) == 0


def test_service_shutdown_timeout_logs_warning_and_disposes_db(
    write_config: Any, tmp_path: Path
) -> None:
    release = threading.Event()
    server = FakeServer(shutdown_wait=release, wait_until_exit=True)
    stack = build_service_stack(
        tmp_path,
        write_config,
        server=server,
        deps_overrides={"join_timeout_seconds": 0.05, "shutdown_budget_seconds": 0.5},
    )
    run = start_service(stack)
    wait_until(lambda: stack.pipeline.stats().frames_processed >= 1)
    stack.stop_event.set()
    assert run.join(timeout=4.0) == 0

    warnings = stack.logs.events("inference_shutdown_timeout")
    assert any(
        record.thread_name == "http" and record.timeout_s == pytest.approx(0.05)
        for record in warnings
    )
    assert all(record.levelno == logging.WARNING for record in warnings)
    assert stack.database.disposed == 1
    assert stack.events[-1] == "db.dispose"

    release.set()
    assert server.thread is not None
    server.thread.join(timeout=2.0)
    assert not server.thread.is_alive()


def test_service_shutdown_budget_exhausted_logs_warning(
    write_config: Any, tmp_path: Path
) -> None:
    release = threading.Event()
    server = FakeServer(shutdown_wait=release, wait_until_exit=True)
    stack = build_service_stack(
        tmp_path,
        write_config,
        server=server,
        deps_overrides={"join_timeout_seconds": 1.0, "shutdown_budget_seconds": 0.0},
    )
    run = start_service(stack)
    wait_until(lambda: stack.pipeline.stats().frames_processed >= 1)
    stack.stop_event.set()
    assert run.join(timeout=4.0) == 0
    warnings = stack.logs.events("inference_shutdown_timeout")
    http_warnings = [record for record in warnings if record.thread_name == "http"]
    assert http_warnings
    assert "timeout_s" not in http_warnings[0].__dict__
    assert stack.database.disposed == 1
    release.set()
    assert server.thread is not None
    server.thread.join(timeout=2.0)
    assert not server.thread.is_alive()


def test_service_database_dispose_failure_is_logged_not_raised(
    write_config: Any, tmp_path: Path
) -> None:
    events: list[str] = []
    database = FakeDatabase(events=events, dispose_error=RuntimeError("释放连接池失败"))
    stack = build_service_stack(tmp_path, write_config, database=database)
    run = start_service(stack)
    wait_until(lambda: stack.pipeline.stats().frames_processed >= 1)
    stack.stop_event.set()
    assert run.join(timeout=5.0) == 0
    failures = stack.logs.events("database_dispose_failed")
    assert len(failures) == 1
    assert failures[0].levelno == logging.WARNING
    assert failures[0].error == "释放连接池失败"
    assert stack.logs.events("inference_service_stopped")


def test_run_installs_signal_handler_and_restores_previous(
    write_config: Any, tmp_path: Path
) -> None:
    server = SignalTriggeringServer()
    stack = build_service_stack(
        tmp_path, write_config, server=server, install_signal_handlers=True
    )
    previous_int = signal.getsignal(signal.SIGINT)
    previous_term = signal.getsignal(signal.SIGTERM)
    try:
        code = stack.run()
    finally:
        restored_int = signal.getsignal(signal.SIGINT)
        restored_term = signal.getsignal(signal.SIGTERM)
    assert code == 0
    assert restored_int is previous_int
    assert restored_term is previous_term
    assert callable(server.installed_sigterm)
    received = stack.logs.events("inference_signal_received")
    assert len(received) == 1
    assert received[0].levelno == logging.INFO
    assert received[0].signal == "SIGTERM"
    assert stack.database.disposed == 1


# --------------------------------------------------------------------------- 信号处理器


def test_make_signal_handler_sets_stop_event_and_logs() -> None:
    logger, logs = make_test_logger("signal")
    stop_event = threading.Event()
    handler = _make_signal_handler(stop_event, logger)
    assert not stop_event.is_set()

    handler(signal.SIGTERM, None)
    assert stop_event.is_set()
    received = logs.events("inference_signal_received")
    assert len(received) == 1
    assert received[0].signal == "SIGTERM"
    assert received[0].levelno == logging.INFO

    handler(signal.SIGINT, None)
    assert logs.events("inference_signal_received")[1].signal == "SIGINT"

    handler(999, None)
    assert logs.events("inference_signal_received")[2].signal == "999"


# --------------------------------------------------------------------------- 采集线程


def test_capture_loop_recovers_from_read_error() -> None:
    logger, logs = make_test_logger("capture_recover")
    hub = FrameHub()
    monitor = CameraMonitor(source_type="rtsp", monotonic=_MonotonicClock())
    stop_event = threading.Event()
    reset_event = threading.Event()
    source = FakeSource(frame_ids=[10, 11], fail_reads=2, read_interval=0.002)
    thread = threading.Thread(
        target=_capture_loop,
        kwargs={
            "source": source,
            "hub": hub,
            "monitor": monitor,
            "stop_event": stop_event,
            "tracking_reset_event": reset_event,
            "logger": logger,
            "retry_delay_s": 0.004,
        },
        name="test-capture-recover",
        daemon=True,
    )
    thread.start()
    wait_until(lambda: (latest := hub.latest()) is not None and latest[1].frame_id == 11)
    assert source.opened == 3
    assert source.close_calls == 2
    assert monitor.state == "streaming"
    snapshot = monitor.snapshot()
    assert snapshot.reconnects_total == 2
    assert snapshot.last_error is None
    assert snapshot.last_frame_at == DEFAULT_NOW
    assert reset_event.is_set()
    failures = logs.events("capture_read_failed")
    assert len(failures) == 2
    assert all(record.levelno == logging.WARNING for record in failures)
    assert failures[0].error_type == "RuntimeError"
    assert failures[0].error == "模拟取流失败"
    assert failures[0].retry_delay_s == pytest.approx(0.004)

    stop_event.set()
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert source.close_calls >= 3


def test_capture_loop_no_tracking_reset_for_monotonic_ids() -> None:
    logger, _logs = make_test_logger("capture_monotonic")
    hub = FrameHub()
    monitor = CameraMonitor(source_type="file", monotonic=_MonotonicClock())
    stop_event = threading.Event()
    reset_event = threading.Event()
    source = FakeSource(frame_ids=[1, 2, 3], read_interval=0.002)
    thread = threading.Thread(
        target=_capture_loop,
        kwargs={
            "source": source,
            "hub": hub,
            "monitor": monitor,
            "stop_event": stop_event,
            "tracking_reset_event": reset_event,
            "logger": logger,
            "retry_delay_s": 0.004,
        },
        daemon=True,
    )
    thread.start()
    wait_until(lambda: (latest := hub.latest()) is not None and latest[1].frame_id == 3)
    assert not reset_event.is_set()
    stop_event.set()
    thread.join(timeout=3.0)
    assert not thread.is_alive()


def test_capture_loop_marks_tracking_reset_on_rollback() -> None:
    logger, _logs = make_test_logger("capture_rollback")
    hub = FrameHub()
    monitor = CameraMonitor(source_type="file", monotonic=_MonotonicClock())
    stop_event = threading.Event()
    reset_event = threading.Event()
    source = FakeSource(frame_ids=[5, 6, 2, 2], read_interval=0.002)
    thread = threading.Thread(
        target=_capture_loop,
        kwargs={
            "source": source,
            "hub": hub,
            "monitor": monitor,
            "stop_event": stop_event,
            "tracking_reset_event": reset_event,
            "logger": logger,
            "retry_delay_s": 0.004,
        },
        daemon=True,
    )
    thread.start()
    wait_until(lambda: (latest := hub.latest()) is not None and latest[0] >= 3)
    assert reset_event.is_set()
    stop_event.set()
    thread.join(timeout=3.0)
    assert not thread.is_alive()


def test_capture_loop_marks_idle_at_eof() -> None:
    logger, _logs = make_test_logger("capture_eof")
    hub = FrameHub()
    monitor = CameraMonitor(source_type="file", monotonic=_MonotonicClock())
    stop_event = threading.Event()
    source = FakeSource(frame_ids=[], at_eof=True, read_interval=0.0)
    thread = threading.Thread(
        target=_capture_loop,
        kwargs={
            "source": source,
            "hub": hub,
            "monitor": monitor,
            "stop_event": stop_event,
            "tracking_reset_event": threading.Event(),
            "logger": logger,
            "retry_delay_s": 0.004,
        },
        daemon=True,
    )
    thread.start()
    wait_until(lambda: monitor.state == "idle", timeout=2.0)
    stop_event.set()
    thread.join(timeout=3.0)
    assert not thread.is_alive()


def test_capture_loop_fatal_publish_error_stops_service() -> None:
    logger, logs = make_test_logger("capture_fatal")

    class BrokenHub:
        def publish(self, _frame: Any) -> int:
            raise RuntimeError("帧交换区已损坏")

    stop_event = threading.Event()
    source = FakeSource(frame_ids=[1], read_interval=0.0)
    thread = threading.Thread(
        target=_capture_loop,
        kwargs={
            "source": source,
            "hub": BrokenHub(),
            "monitor": CameraMonitor(source_type="file", monotonic=_MonotonicClock()),
            "stop_event": stop_event,
            "tracking_reset_event": threading.Event(),
            "logger": logger,
            "retry_delay_s": 0.004,
        },
        daemon=True,
    )
    thread.start()
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert stop_event.is_set()
    failures = logs.events("capture_thread_failed")
    assert len(failures) == 1
    assert failures[0].levelno == logging.ERROR
    assert failures[0].error == "帧交换区已损坏"
    assert source.close_calls >= 1


# --------------------------------------------------------------------------- 流水线线程


def _run_pipeline_loop(
    pipeline: Any,
    hub: FrameHub,
    *,
    logger: logging.Logger,
    stop_event: threading.Event,
    reset_event: threading.Event | None = None,
    metrics: PipelineMetricsTracker | None = None,
    lock: threading.Lock | None = None,
    detect_fps: float = 0.0,
    fatal_errors: list[BaseException] | None = None,
) -> tuple[threading.Thread, PipelineMetricsTracker, list[BaseException]]:
    metrics = metrics if metrics is not None else PipelineMetricsTracker()
    fatal = fatal_errors if fatal_errors is not None else []
    thread = threading.Thread(
        target=_pipeline_loop,
        kwargs={
            "pipeline": pipeline,
            "hub": hub,
            "metrics": metrics,
            "inference_lock": lock if lock is not None else threading.Lock(),
            "stop_event": stop_event,
            "tracking_reset_event": reset_event if reset_event is not None else threading.Event(),
            "logger": logger,
            "detect_fps": detect_fps,
            "fatal_errors": fatal,
        },
        daemon=True,
    )
    thread.start()
    return thread, metrics, fatal


def test_pipeline_loop_counts_backlog_drops_and_keeps_lock() -> None:
    logger, _logs = make_test_logger("pipeline_backlog")
    hub = FrameHub()
    stop_event = threading.Event()
    metrics = PipelineMetricsTracker()
    lock = threading.Lock()
    entered = threading.Event()
    release = threading.Event()

    class ControlledPipeline:
        def __init__(self) -> None:
            self.frame_ids: list[int | None] = []
            self.lock_held: list[bool] = []

        def process_frame(self, frame: Frame) -> Any:
            acquired = lock.acquire(blocking=False)
            if acquired:
                lock.release()
            self.lock_held.append(not acquired)
            self.frame_ids.append(frame.frame_id)
            if len(self.frame_ids) == 1:
                entered.set()
                release.wait(3.0)
            return SimpleNamespace(processed=True, detect_ms=4.0, recognize_ms=6.0, total_ms=12.0)

    pipeline = ControlledPipeline()
    hub.publish(Frame(image="img-1", captured_at=DEFAULT_NOW, frame_id=1))
    thread, metrics, fatal = _run_pipeline_loop(
        pipeline, hub, logger=logger, stop_event=stop_event, metrics=metrics, lock=lock
    )
    assert entered.wait(2.0)
    for frame_id in (2, 3, 4):
        hub.publish(Frame(image=f"img-{frame_id}", captured_at=DEFAULT_NOW, frame_id=frame_id))
    release.set()
    wait_until(lambda: len(pipeline.frame_ids) >= 2)
    stop_event.set()
    hub.close()
    thread.join(timeout=3.0)
    assert not thread.is_alive()

    assert pipeline.frame_ids == [1, 4]
    assert pipeline.lock_held == [True, True]
    snapshot = metrics.snapshot()
    assert snapshot.backlog_dropped == 2
    assert snapshot.avg_detect_ms == pytest.approx(4.0)
    assert snapshot.avg_embed_ms == pytest.approx(6.0)
    assert snapshot.avg_frame_ms == pytest.approx(12.0)
    assert fatal == []


def test_pipeline_loop_throttles_to_detect_fps() -> None:
    logger, _logs = make_test_logger("pipeline_throttle")
    hub = FrameHub()
    stop_event = threading.Event()
    times: list[float] = []
    calls = threading.Event()
    release = threading.Event()

    class TimedPipeline:
        def process_frame(self, frame: Frame) -> Any:
            if frame.frame_id == 1:
                release.wait(2.0)
            times.append(time.monotonic())
            if len(times) >= 2:
                calls.set()
            return SimpleNamespace(processed=True, detect_ms=1.0, recognize_ms=1.0, total_ms=2.0)

    hub.publish(Frame(image="img-1", captured_at=DEFAULT_NOW, frame_id=1))
    thread, _metrics, _fatal = _run_pipeline_loop(
        TimedPipeline(), hub, logger=logger, stop_event=stop_event, detect_fps=10.0
    )
    wait_until(lambda: len(times) >= 1, message="首帧未处理")
    hub.publish(Frame(image="img-2", captured_at=DEFAULT_NOW, frame_id=2))
    release.set()
    assert calls.wait(2.0), "第二帧未在时限内处理"
    assert times[1] - times[0] >= 0.08
    stop_event.set()
    hub.close()
    thread.join(timeout=3.0)
    assert not thread.is_alive()


def test_pipeline_loop_resets_tracking_when_event_set() -> None:
    logger, logs = make_test_logger("pipeline_reset")
    hub = FrameHub()
    stop_event = threading.Event()
    reset_event = threading.Event()
    reset_event.set()

    class ResettablePipeline:
        def __init__(self) -> None:
            self.reset_calls = 0

        def reset_tracking(self) -> None:
            self.reset_calls += 1

    pipeline = ResettablePipeline()
    thread, _metrics, fatal = _run_pipeline_loop(
        pipeline, hub, logger=logger, stop_event=stop_event, reset_event=reset_event
    )
    wait_until(lambda: pipeline.reset_calls == 1)
    wait_until(lambda: len(logs.events("pipeline_tracking_reset")) == 1)
    assert not reset_event.is_set()
    record = logs.events("pipeline_tracking_reset")[0]
    assert record.levelno == logging.INFO
    stop_event.set()
    hub.close()
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert fatal == []


def test_pipeline_loop_fatal_error_stops_and_records() -> None:
    logger, logs = make_test_logger("pipeline_fatal")
    hub = FrameHub()
    stop_event = threading.Event()

    class FailingPipeline:
        def process_frame(self, _frame: Frame) -> Any:
            raise RuntimeError("识别模型崩溃")

    hub.publish(Frame(image="img", captured_at=DEFAULT_NOW, frame_id=1))
    thread, _metrics, fatal = _run_pipeline_loop(
        FailingPipeline(), hub, logger=logger, stop_event=stop_event
    )
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert stop_event.is_set()
    assert len(fatal) == 1
    assert isinstance(fatal[0], RuntimeError)
    failures = logs.events("pipeline_thread_failed")
    assert len(failures) == 1
    assert failures[0].levelno == logging.ERROR
    assert failures[0].error_type == "RuntimeError"
    assert failures[0].error == "识别模型崩溃"
    assert hub.closed is False


def test_pipeline_loop_exits_when_hub_closed_without_frames() -> None:
    logger, logs = make_test_logger("pipeline_closed")
    hub = FrameHub()
    stop_event = threading.Event()

    class NoopPipeline:
        def process_frame(self, _frame: Frame) -> Any:  # pragma: no cover - 不应被调用
            raise AssertionError("不应处理帧")

    thread, _metrics, fatal = _run_pipeline_loop(
        NoopPipeline(), hub, logger=logger, stop_event=stop_event
    )
    time.sleep(0.03)
    hub.close()
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert fatal == []
    assert not stop_event.is_set()
    assert logs.events("pipeline_thread_failed") == []


# --------------------------------------------------------------------------- 底库线程与统计


def test_gallery_loop_logs_exception() -> None:
    logger, logs = make_test_logger("gallery_loop")
    gallery = FakeGallery(poll_error=RuntimeError("底库轮询崩溃"))
    _gallery_loop(gallery=gallery, stop_event=threading.Event(), logger=logger)
    failures = logs.events("gallery_thread_failed")
    assert len(failures) == 1
    assert failures[0].levelno == logging.ERROR
    assert failures[0].error == "底库轮询崩溃"


def test_gallery_loop_normal_exit_on_stop() -> None:
    logger, logs = make_test_logger("gallery_loop_ok")
    gallery = FakeGallery()
    stop_event = threading.Event()
    stop_event.set()
    _gallery_loop(gallery=gallery, stop_event=stop_event, logger=logger)
    assert gallery.poll_calls == 1
    assert gallery.poll_stopped.is_set()
    assert logs.events("gallery_thread_failed") == []


# --------------------------------------------------------------------------- __main__ 入口


def _write_config_file(
    write_config: Any, tmp_path: Path, data: dict[str, Any] | None = None
) -> Path:
    payload = {"app": {"data_dir": str(tmp_path / "data")}}
    if data:
        payload.update(data)
    return write_config(payload, directory=tmp_path / "cfg-main")


def test_main_check_config_valid(write_config: Any, tmp_path: Path, capsys: Any) -> None:
    path = _write_config_file(write_config, tmp_path)
    code = inference_main.main(["--check-config", "--config", str(path)])
    captured = capsys.readouterr()
    assert code == 0
    assert "service=inference" in captured.out
    assert captured.err == ""


def test_main_check_config_missing_file(tmp_path: Path, capsys: Any) -> None:
    code = inference_main.main(
        ["--check-config", "--config", str(tmp_path / "missing.yaml")]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "配置校验失败" in captured.err
    assert "配置文件不存在" in captured.err
    assert captured.out == ""


def test_main_invalid_config_prints_chinese_errors(
    write_config: Any, tmp_path: Path, capsys: Any, monkeypatch: Any
) -> None:
    path = write_config(
        {"retention": {"events_days": 0}}, directory=tmp_path / "cfg-invalid"
    )
    called: list[Any] = []
    monkeypatch.setattr(
        inference_main, "run_inference_service", lambda settings: called.append(settings) or 0
    )
    code = inference_main.main(["--config", str(path)])
    captured = capsys.readouterr()
    assert code == 1
    assert "配置校验失败（共 1 项）：" in captured.err
    assert "  - retention.events_days:" in captured.err
    assert "Traceback" not in captured.err
    assert called == []


def test_main_delegates_to_run_inference_service(
    write_config: Any, tmp_path: Path, monkeypatch: Any
) -> None:
    path = _write_config_file(write_config, tmp_path)
    received: list[Any] = []

    def fake_run(settings: Settings) -> int:
        received.append(settings)
        return 0

    monkeypatch.setattr(inference_main, "run_inference_service", fake_run)
    assert inference_main.main(["--config", str(path)]) == 0
    assert len(received) == 1
    assert isinstance(received[0], Settings)
    assert received[0].inference.host == "127.0.0.1"


def test_main_converts_unexpected_service_exception_to_chinese_error(
    write_config: Any, tmp_path: Path, capsys: Any, monkeypatch: Any
) -> None:
    path = _write_config_file(write_config, tmp_path)

    def fake_run(_settings: Settings) -> int:
        raise RuntimeError("启动时意外崩溃")

    monkeypatch.setattr(inference_main, "run_inference_service", fake_run)
    code = inference_main.main(["--config", str(path)])
    captured = capsys.readouterr()
    assert code == 1
    assert captured.err.strip() == "推理服务启动失败：启动时意外崩溃"
    assert "Traceback" not in captured.err


def test_main_returns_run_failure_code(
    write_config: Any, tmp_path: Path, monkeypatch: Any
) -> None:
    path = _write_config_file(write_config, tmp_path)
    monkeypatch.setattr(inference_main, "run_inference_service", lambda settings: 1)
    assert inference_main.main(["--config", str(path)]) == 1
