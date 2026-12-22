"""推理服务内部 HTTP API 单元测试（DESIGN 6.3）。

覆盖：健康检查全字段与降级规则、磁盘告警限流、底库状态/重载（幂等、失败、
并发串行化）、人脸提取（成功/多脸/无脸/各类低质量/超大/格式错误）、抓拍、
单帧预览（标注/原始/无帧）、MJPEG 多消费者流式与占位帧、统一错误信封。
"""

from __future__ import annotations

import asyncio
import base64
import logging
import threading
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import httpx
import numpy as np
import pytest
from _helpers import (
    DEFAULT_NOW,
    DIM,
    EMBEDDER_VERSION,
    VEC_A,
    FakeClock,
    FakeGalleryStateRepository,
    FakeTemplateRepository,
    make_detection,
    make_gallery,
    make_image,
    make_template_record,
)
from fastapi.testclient import TestClient

from face_access import __version__
from face_access.application.ports import Frame
from face_access.inference.gallery import (
    GalleryManager,
    GalleryStatus,
    ReloadOutcome,
)
from face_access.inference.internal_api import (
    InternalApiContext,
    build_extractor,
    create_internal_app,
    error_response,
)
from face_access.inference.runtime import CameraMonitor, PipelineMetricsTracker
from face_access.infrastructure.capture.frame_hub import FrameHub
from face_access.infrastructure.config import Settings, load_config
from face_access.infrastructure.vision import (
    FakeFaceDetector,
    FakeFaceEmbedder,
    FivePointFaceAligner,
    NoopAccessActuator,
    NoopLivenessChecker,
)

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

_BIG_DISK = 10 * 1024**3
_SMALL_DISK = 100 * 1024**2


# --------------------------------------------------------------------------- 替身


class _LogCapture(logging.Handler):
    """线程安全地收集日志记录。"""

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


class _MonotonicClock:
    """可控单调时钟。"""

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
class _StubPipeline:
    stats_obj: Any

    def stats(self) -> Any:
        return self.stats_obj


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


class _StubGallery:
    def __init__(
        self,
        status: GalleryStatus | None = None,
        *,
        outcome: ReloadOutcome | None = None,
        raises: BaseException | None = None,
    ) -> None:
        self._status = status or make_gallery_status()
        self.outcome = outcome
        self.raises = raises
        self.reload_calls: list[bool] = []

    def status(self) -> GalleryStatus:
        return self._status

    def set_status(self, **overrides: Any) -> None:
        self._status = make_gallery_status(
            **{**self._status.__dict__, **overrides}  # type: ignore[arg-type]
        )

    def reload(self, *, force: bool = False) -> ReloadOutcome:
        self.reload_calls.append(bool(force))
        if self.raises is not None:
            raise self.raises
        if self.outcome is not None:
            return self.outcome
        return ReloadOutcome(
            snapshot=make_gallery(),
            reloaded=True,
            duration_ms=1.5,
            error=None,
            stale=False,
        )


class _SlowGallery:
    """记录并发重入次数的重载替身（验证 reload_lock 串行化）。"""

    def __init__(self, *, delay: float = 0.05) -> None:
        self.delay = delay
        self.active = 0
        self.max_active = 0
        self.calls = 0
        self._lock = threading.Lock()

    def status(self) -> GalleryStatus:
        return make_gallery_status()

    def reload(self, *, force: bool = False) -> ReloadOutcome:
        with self._lock:
            self.active += 1
            self.calls += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        with self._lock:
            self.active -= 1
        return ReloadOutcome(
            snapshot=make_gallery(),
            reloaded=True,
            duration_ms=self.delay * 1000.0,
            error=None,
            stale=False,
        )


def make_models(detector: Any, embedder: Any) -> SimpleNamespace:
    return SimpleNamespace(
        detector=detector,
        embedder=embedder,
        manifest=SimpleNamespace(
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
        ),
    )


@dataclass
class Harness:
    settings: Settings
    context: InternalApiContext
    app: Any
    hub: FrameHub
    monitor: CameraMonitor
    metrics: PipelineMetricsTracker
    pipeline: _StubPipeline
    gallery: Any
    detector: FakeFaceDetector
    embedder: FakeFaceEmbedder
    clock: FakeClock
    mono: _MonotonicClock
    logs: _LogCapture
    client: TestClient


_SETTINGS_COUNTER = {"n": 0}


def _merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_settings(
    write_config: Any,
    tmp_path: Path,
    overrides: dict[str, Any] | None = None,
) -> Settings:
    _SETTINGS_COUNTER["n"] += 1
    data: dict[str, Any] = {
        "app": {"data_dir": str(tmp_path / "data")},
        "logging": {"level": "DEBUG"},
    }
    if overrides:
        data = _merge(data, overrides)
    path = write_config(data, directory=tmp_path / f"cfg-{_SETTINGS_COUNTER['n']}")
    return load_config(path)


@pytest.fixture
def harness_factory(
    tmp_path: Path, write_config: Any
) -> Any:
    clients: list[TestClient] = []

    def _make(
        *,
        settings_overrides: dict[str, Any] | None = None,
        detector: FakeFaceDetector | None = None,
        embedder: FakeFaceEmbedder | None = None,
        gallery: Any | None = None,
        pipeline_stats: SimpleNamespace | None = None,
        disk_free_fn: Any = None,
        monitor_state: str = "streaming",
        placeholder_interval_seconds: float = 0.05,
        start_monotonic: float = 1000.0,
        initial_metrics: dict[str, Any] | None = None,
    ) -> Harness:
        settings = _load_settings(write_config, tmp_path, settings_overrides)
        detector = detector or FakeFaceDetector(default=(make_detection(),))
        embedder = embedder or FakeFaceEmbedder(
            dim=DIM, version=EMBEDDER_VERSION, default_vector=VEC_A
        )
        gallery = gallery or _StubGallery()
        logger = logging.getLogger(f"face_access.test.internal_api.{id(gallery)}")
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        logs = _LogCapture()
        logger.handlers = [logs]

        hub = FrameHub()
        mono = _MonotonicClock(start_monotonic)
        monitor = CameraMonitor(source_type="file", monotonic=mono)
        if monitor_state != "connecting":
            monitor.set_state(monitor_state)
        metrics = PipelineMetricsTracker()
        if initial_metrics:
            if initial_metrics.get("detect_ms"):
                metrics.record_result(
                    SimpleNamespace(
                        processed=True,
                        detect_ms=initial_metrics["detect_ms"],
                        recognize_ms=initial_metrics.get("recognize_ms", 0.0),
                        total_ms=initial_metrics.get("total_ms", 0.0),
                    )
                )
            if initial_metrics.get("backlog_dropped"):
                metrics.record_backlog_dropped(initial_metrics["backlog_dropped"])
        pipeline = _StubPipeline(stats_obj=pipeline_stats or make_pipeline_stats())
        aligner = FivePointFaceAligner()
        extractor = build_extractor(
            settings=settings,
            detector=detector,
            embedder=embedder,
            aligner=aligner,
            logger=logger,
        )
        models = make_models(detector, embedder)
        clock = FakeClock()
        context = InternalApiContext(
            settings=settings,
            hub=hub,
            monitor=monitor,
            metrics=metrics,
            pipeline=pipeline,
            gallery=gallery,
            extractor=extractor,
            models=models,
            liveness=NoopLivenessChecker(),
            actuator=NoopAccessActuator(),
            clock=clock,
            logger=logger,
            disk_free_fn=disk_free_fn or (lambda _path: _BIG_DISK),
            monotonic=mono,
            start_monotonic=start_monotonic,
            placeholder_interval_seconds=placeholder_interval_seconds,
        )
        app = create_internal_app(context)
        client = TestClient(app)
        clients.append(client)
        return Harness(
            settings=settings,
            context=context,
            app=app,
            hub=hub,
            monitor=monitor,
            metrics=metrics,
            pipeline=pipeline,
            gallery=gallery,
            detector=detector,
            embedder=embedder,
            clock=clock,
            mono=mono,
            logs=logs,
            client=client,
        )

    yield _make
    for client in clients:
        client.close()


# --------------------------------------------------------------------------- 工具


def assert_error(response: httpx.Response, status_code: int, code: str) -> dict[str, Any]:
    assert response.status_code == status_code, response.text
    payload = response.json()
    assert set(payload) == {"error"}, payload
    error = payload["error"]
    assert set(error) == {"code", "message"}
    assert error["code"] == code
    assert isinstance(error["message"], str) and error["message"]
    return error


def make_multipart(
    data: bytes,
    *,
    field_name: str = "file",
    filename: str = "face.jpg",
    content_type: str = "image/jpeg",
    extra_fields: dict[str, str] | None = None,
    boundary: str = "testboundary1234",
) -> tuple[bytes, dict[str, str]]:
    chunks: list[bytes] = []
    for key, value in (extra_fields or {}).items():
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{key}"\r\n\r\n'
                f"{value}\r\n"
            ).encode()
        )
    chunks.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode()
        + data
        + b"\r\n"
    )
    chunks.append(f"--{boundary}--\r\n".encode())
    body = b"".join(chunks)
    return body, {"content-type": f"multipart/form-data; boundary={boundary}"}


def encode_jpeg_bytes(image: np.ndarray, quality: int = 90) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    assert ok
    return encoded.tobytes()


_GOOD_IMAGE_BYTES: bytes | None = None
_SMALL_IMAGE_BYTES: bytes | None = None


def good_image_bytes() -> bytes:
    """640x480 随机噪声 JPEG（可通过全部质量门槛，缓存避免重复编码）。"""
    global _GOOD_IMAGE_BYTES
    if _GOOD_IMAGE_BYTES is None:
        _GOOD_IMAGE_BYTES = encode_jpeg_bytes(make_image(640, 480, seed=1), quality=95)
    return _GOOD_IMAGE_BYTES


def small_image_bytes() -> bytes:
    """160x120 随机噪声 JPEG（体积远小于 64 KiB，用于字节上限测试）。"""
    global _SMALL_IMAGE_BYTES
    if _SMALL_IMAGE_BYTES is None:
        _SMALL_IMAGE_BYTES = encode_jpeg_bytes(make_image(160, 120, seed=2), quality=80)
    return _SMALL_IMAGE_BYTES


def post_extract(
    client: TestClient,
    data: bytes,
    *,
    extra_fields: dict[str, str] | None = None,
    **kwargs: Any,
) -> httpx.Response:
    body, headers = make_multipart(data, extra_fields=extra_fields, **kwargs)
    return client.post("/internal/faces/extract", content=body, headers=headers)


def parse_mjpeg_parts(raw: bytes) -> list[bytes]:
    """把 MJPEG 字节流拆为各 part 的 JPEG 载荷。"""
    parts: list[bytes] = []
    marker = b"--frame\r\n"
    position = 0
    while True:
        start = raw.find(marker, position)
        if start < 0:
            break
        header_end = raw.find(b"\r\n\r\n", start)
        assert header_end > 0
        header_text = raw[start + len(marker) : header_end].decode("ascii")
        headers: dict[str, str] = {}
        for line in header_text.split("\r\n"):
            key, _, value = line.partition(":")
            headers[key.strip().lower()] = value.strip()
        assert headers["content-type"] == "image/jpeg"
        length = int(headers["content-length"])
        payload_start = header_end + 4
        payload = raw[payload_start : payload_start + length]
        assert len(payload) == length
        assert raw[payload_start + length : payload_start + length + 2] == b"\r\n"
        assert payload[:2] == b"\xff\xd8"
        parts.append(payload)
        position = payload_start + length + 2
    return parts


# --------------------------------------------------------------------------- 健康检查


def test_health_full_payload_ok(harness_factory: Any) -> None:
    harness = harness_factory(
        pipeline_stats=make_pipeline_stats(
            frames_processed=12,
            events_emitted=3,
            last_frame_ms=45.5,
            consecutive_errors=0,
        ),
        initial_metrics={"detect_ms": 20.0, "recognize_ms": 10.0, "total_ms": 40.0},
    )
    harness.mono.advance(12.345)
    response = harness.client.get("/internal/health")
    assert response.status_code == 200
    body = response.json()

    assert set(body) == {
        "status",
        "version",
        "uptime_s",
        "camera",
        "pipeline",
        "gallery",
        "models",
        "liveness",
        "actuator",
        "warnings",
    }
    assert body["status"] == "ok"
    assert body["version"] == __version__
    assert body["uptime_s"] == pytest.approx(12.345)
    assert body["warnings"] == []

    assert set(body["camera"]) == {
        "state",
        "source_type",
        "last_frame_at",
        "fps_est",
        "reconnects_total",
        "stall_seconds",
    }
    assert body["camera"]["state"] == "streaming"
    assert body["camera"]["source_type"] == "file"
    assert body["camera"]["last_frame_at"] is None
    assert body["camera"]["fps_est"] == 0.0
    assert body["camera"]["reconnects_total"] == 0
    assert body["camera"]["stall_seconds"] == 0.0

    pipeline = body["pipeline"]
    assert set(pipeline) == {
        "detect_fps_target",
        "avg_detect_ms",
        "avg_embed_ms",
        "avg_frame_ms",
        "frames_processed",
        "dropped_frames",
        "events_emitted_total",
        "degraded",
        "consecutive_errors",
        "last_frame_ms",
    }
    assert pipeline["detect_fps_target"] == pytest.approx(5.0)
    assert pipeline["avg_detect_ms"] == pytest.approx(20.0)
    assert pipeline["avg_embed_ms"] == pytest.approx(10.0)
    assert pipeline["avg_frame_ms"] == pytest.approx(40.0)
    assert pipeline["frames_processed"] == 12
    assert pipeline["dropped_frames"] == 0
    assert pipeline["events_emitted_total"] == 3
    assert pipeline["degraded"] is False
    assert pipeline["consecutive_errors"] == 0
    assert pipeline["last_frame_ms"] == pytest.approx(45.5)

    assert set(body["gallery"]) == {
        "version",
        "persons",
        "templates",
        "usable_templates",
        "skipped_model_mismatch",
        "loaded_at",
        "stale",
    }
    assert body["gallery"] == {
        "version": 1,
        "persons": 2,
        "templates": 2,
        "usable_templates": 2,
        "skipped_model_mismatch": 0,
        "loaded_at": DEFAULT_NOW.isoformat(),
        "stale": False,
    }

    assert body["models"] == {
        "detector": {
            "id": "fake-detector",
            "sha256_prefix": "a" * 12,
            "input_size": 640,
            "providers": [],
        },
        "embedder": {
            "id": "fake-embedder",
            "sha256_prefix": "b" * 12,
            "version": EMBEDDER_VERSION,
            "input_size": 112,
            "dim": DIM,
            "providers": [],
        },
    }
    assert body["liveness"] == {"enabled": False, "provider": "noop"}
    assert body["actuator"] == {"type": "noop"}


def test_health_dropped_frames_aggregates_all_sources(harness_factory: Any) -> None:
    harness = harness_factory(
        pipeline_stats=make_pipeline_stats(
            frames_skipped_stale=2,
            frames_skipped_invalid=3,
            frames_errored=5,
        ),
        initial_metrics={"backlog_dropped": 7},
    )
    pipeline = harness.client.get("/internal/health").json()["pipeline"]
    assert pipeline["dropped_frames"] == 17


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        ("connecting", "degraded"),
        ("reconnecting", "degraded"),
        ("idle", "degraded"),
        ("stalled", "degraded"),
        ("pipeline_degraded", "degraded"),
        ("gallery_stale", "degraded"),
        ("gallery_uninitialized", "degraded"),
        ("healthy", "ok"),
    ],
)
def test_health_degraded_rules(
    harness_factory: Any, scenario: str, expected: str
) -> None:
    gallery = _StubGallery()
    if scenario == "gallery_stale":
        gallery = _StubGallery(status=make_gallery_status(stale=True))
    elif scenario == "gallery_uninitialized":
        gallery = _StubGallery(status=make_gallery_status(initialized=False))
    stats = make_pipeline_stats(degraded=(scenario == "pipeline_degraded"))
    state = {
        "connecting": "connecting",
        "reconnecting": "reconnecting",
        "idle": "idle",
    }.get(scenario, "streaming")
    harness = harness_factory(gallery=gallery, pipeline_stats=stats, monitor_state=state)
    if scenario == "stalled":
        harness.monitor.record_frame(DEFAULT_NOW)
        harness.mono.advance(4.0)
        assert harness.client.get("/internal/health").json()["camera"]["stall_seconds"] == 4.0
    body = harness.client.get("/internal/health").json()
    assert body["status"] == expected


def test_health_stall_within_timeout_stays_ok(harness_factory: Any) -> None:
    harness = harness_factory()
    harness.monitor.record_frame(DEFAULT_NOW)
    harness.mono.advance(3.0)
    assert harness.client.get("/internal/health").json()["status"] == "ok"


# --------------------------------------------------------------------------- 磁盘告警


def test_health_low_disk_warning_and_log_throttle(harness_factory: Any) -> None:
    seen_paths: list[Path] = []

    def disk_free(path: Path) -> int:
        seen_paths.append(path)
        return _SMALL_DISK

    harness = harness_factory(disk_free_fn=disk_free)
    first = harness.client.get("/internal/health").json()
    assert first["warnings"] == [
        "媒体目录所在磁盘剩余空间不足 500 MB（当前约 100 MB）"
    ]
    assert seen_paths and seen_paths[0] == Path(harness.settings.app.media_dir)
    low_logs = harness.logs.events("disk_space_low")
    assert len(low_logs) == 1
    assert low_logs[0].levelno == logging.WARNING

    # 同一告警间隔内重复查询不再重复记日志，但 warnings 仍然上报
    harness.mono.advance(100.0)
    second = harness.client.get("/internal/health").json()
    assert second["warnings"] == first["warnings"]
    assert len(harness.logs.events("disk_space_low")) == 1

    # 超过间隔（默认 3600s）后再次记录
    harness.mono.advance(3600.0)
    harness.client.get("/internal/health")
    assert len(harness.logs.events("disk_space_low")) == 2


def test_health_disk_check_oserror_no_warning(harness_factory: Any) -> None:
    def disk_free(_path: Path) -> int:
        raise OSError("磁盘不可访问")

    harness = harness_factory(disk_free_fn=disk_free)
    body = harness.client.get("/internal/health").json()
    assert body["warnings"] == []
    assert harness.logs.events("disk_space_low") == []


# --------------------------------------------------------------------------- 底库状态与重载


def test_gallery_status_matches_health_node(harness_factory: Any) -> None:
    harness = harness_factory(
        gallery=_StubGallery(
            status=make_gallery_status(
                version=7,
                persons=5,
                template_count=9,
                usable_template_count=8,
                skipped_model_mismatch=1,
                stale=True,
            )
        )
    )
    status_response = harness.client.get("/internal/gallery/status")
    assert status_response.status_code == 200
    health_response = harness.client.get("/internal/health")
    assert status_response.json() == health_response.json()["gallery"]
    assert status_response.json()["version"] == 7
    assert status_response.json()["templates"] == 9
    assert status_response.json()["usable_templates"] == 8
    assert status_response.json()["skipped_model_mismatch"] == 1
    assert status_response.json()["stale"] is True


def test_gallery_reload_success_payload(harness_factory: Any) -> None:
    gallery = _StubGallery()
    harness = harness_factory(gallery=gallery)
    response = harness.client.post("/internal/gallery/reload", json={})
    assert response.status_code == 200
    body = response.json()
    assert body == {
        "version": 1,
        "persons": 2,
        "templates": 2,
        "usable_templates": 2,
        "skipped_model_mismatch": 0,
        "loaded_at": DEFAULT_NOW.isoformat(),
    }
    assert gallery.reload_calls == [False]


def test_gallery_reload_failure_outcome_returns_500(harness_factory: Any) -> None:
    outcome = ReloadOutcome(
        snapshot=make_gallery(),
        reloaded=False,
        duration_ms=2.0,
        error="数据库锁定",
        stale=True,
    )
    harness = harness_factory(gallery=_StubGallery(outcome=outcome))
    response = harness.client.post("/internal/gallery/reload", json={})
    error = assert_error(response, 500, "gallery_load_failed")
    assert "数据库锁定" in error["message"]
    logs = harness.logs.events("gallery_reload_failed")
    assert len(logs) == 1
    assert logs[0].levelno == logging.ERROR


def test_gallery_reload_unexpected_exception_returns_500(harness_factory: Any) -> None:
    harness = harness_factory(gallery=_StubGallery(raises=RuntimeError("意外故障")))
    response = harness.client.post("/internal/gallery/reload", json={})
    error = assert_error(response, 500, "gallery_load_failed")
    assert error["message"]
    assert harness.logs.events("gallery_reload_failed")


def test_gallery_reload_idempotent_with_real_manager(harness_factory: Any) -> None:
    clock = FakeClock()
    templates = FakeTemplateRepository(
        [make_template_record("p1", person_no="E001", person_name="Alice", vector=VEC_A)]
    )
    state = FakeGalleryStateRepository(version=1, clock=clock)
    logger = logging.getLogger("face_access.test.gallery.real")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    gallery = GalleryManager(
        templates,
        state,
        embedder_version=EMBEDDER_VERSION,
        embedding_dim=DIM,
        clock=clock,
        logger=logger,
        poll_interval_seconds=0.01,
    )
    gallery.initialize(max_attempts=1, retry_delay_s=0.0)
    harness = harness_factory(gallery=gallery)

    first = harness.client.post("/internal/gallery/reload", json={})
    assert first.status_code == 200
    first_body = first.json()
    assert first_body["version"] == 1
    assert first_body["persons"] == 1
    assert first_body["templates"] == 1
    # 首次 initialize 已构建版本 1 快照，未变化的 reload 直接复用（幂等）
    assert templates.calls == 1
    reload_count = gallery.status().reload_count
    second = harness.client.post("/internal/gallery/reload", json={})
    assert second.status_code == 200
    assert second.json() == first_body
    assert templates.calls == 1
    assert gallery.status().reload_count == reload_count

    # 版本变化后重载生效
    templates.records.append(
        make_template_record("p2", person_no="E002", person_name="Bob", vector=VEC_A)
    )
    state.bump(clock.now())
    third = harness.client.post("/internal/gallery/reload", json={})
    assert third.status_code == 200
    third_body = third.json()
    assert third_body["version"] == 2
    assert third_body["persons"] == 2
    assert third_body["templates"] == 2
    assert templates.calls == 2
    assert gallery.status().reload_count == reload_count + 1

    # 重载失败：保留旧快照、标记 stale、接口 500
    templates.error = RuntimeError("模板表读取失败")
    state.bump(clock.now())
    failed = harness.client.post("/internal/gallery/reload", json={})
    assert_error(failed, 500, "gallery_load_failed")
    assert gallery.status().stale is True
    assert gallery.status().version == 2
    assert harness.client.get("/internal/health").json()["status"] == "degraded"


def test_gallery_reload_serialized_under_concurrency(harness_factory: Any) -> None:
    gallery = _SlowGallery(delay=0.08)
    harness = harness_factory(gallery=gallery)

    async def scenario() -> list[httpx.Response]:
        transport = httpx.ASGITransport(app=harness.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return list(
                await asyncio.gather(
                    client.post("/internal/gallery/reload", json={}),
                    client.post("/internal/gallery/reload", json={}),
                    client.post("/internal/gallery/reload", json={}),
                )
            )

    responses = asyncio.run(scenario())
    assert [r.status_code for r in responses] == [200, 200, 200]
    assert gallery.calls == 3
    assert gallery.max_active == 1


# --------------------------------------------------------------------------- 人脸提取


def test_extract_success_full_contract(harness_factory: Any) -> None:
    harness = harness_factory()
    response = post_extract(
        harness.client,
        good_image_bytes(),
        extra_fields={"save_aligned": "false"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {
        "face_count",
        "faces",
        "reason",
        "metrics",
        "aligned_jpeg_b64",
        "embedding",
        "embedding_dim",
        "embedder_version",
    }
    assert body["face_count"] == 1
    assert body["reason"] is None
    assert len(body["faces"]) == 1
    face = body["faces"][0]
    assert set(face) == {"bbox", "det_score", "landmarks_valid"}
    assert face["bbox"] == [100.0, 100.0, 300.0, 300.0]
    assert face["det_score"] == pytest.approx(0.9)
    assert face["landmarks_valid"] is True

    metrics = body["metrics"]
    assert set(metrics) == {"det_score", "blur_score", "face_size_px", "face_ratio"}
    assert metrics["det_score"] == pytest.approx(0.9)
    assert metrics["blur_score"] >= 60.0
    assert isinstance(metrics["face_size_px"], int)
    assert metrics["face_size_px"] == 200
    assert metrics["face_ratio"] == pytest.approx(200.0 / 480.0)

    aligned = base64.b64decode(body["aligned_jpeg_b64"], validate=True)
    decoded = cv2.imdecode(np.frombuffer(aligned, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (112, 112, 3)

    embedding = np.asarray(body["embedding"], dtype=np.float64)
    assert embedding.shape == (DIM,)
    assert float(np.linalg.norm(embedding)) == pytest.approx(1.0, abs=1e-5)
    assert body["embedding_dim"] == DIM
    assert body["embedder_version"] == EMBEDDER_VERSION
    assert len(harness.detector.calls) == 1
    assert len(harness.embedder.calls) == 1


def test_extract_multiple_faces(harness_factory: Any) -> None:
    detector = FakeFaceDetector(
        default=(
            make_detection((100.0, 100.0, 300.0, 300.0)),
            make_detection((360.0, 100.0, 560.0, 300.0)),
        )
    )
    harness = harness_factory(detector=detector)
    response = post_extract(harness.client, good_image_bytes())
    assert response.status_code == 200
    body = response.json()
    assert body["face_count"] == 2
    assert body["reason"] == "multiple_faces"
    assert len(body["faces"]) == 2
    assert all(item["landmarks_valid"] for item in body["faces"])
    assert body["metrics"] is None
    assert body["aligned_jpeg_b64"] is None
    assert body["embedding"] is None
    assert body["embedding_dim"] == DIM
    assert body["embedder_version"] == EMBEDDER_VERSION
    assert harness.embedder.calls == []


def test_extract_no_face(harness_factory: Any) -> None:
    harness = harness_factory(detector=FakeFaceDetector(default=()))
    response = post_extract(harness.client, good_image_bytes())
    assert response.status_code == 200
    body = response.json()
    assert body["face_count"] == 0
    assert body["reason"] == "no_face"
    assert body["faces"] == []
    assert body["metrics"] is None
    assert body["aligned_jpeg_b64"] is None
    assert body["embedding"] is None
    assert body["embedding_dim"] == DIM
    assert body["embedder_version"] == EMBEDDER_VERSION


def test_extract_face_too_small(harness_factory: Any) -> None:
    bbox = (10.0, 10.0, 50.0, 50.0)
    harness = harness_factory(detector=FakeFaceDetector(default=(make_detection(bbox),)))
    body = post_extract(harness.client, good_image_bytes()).json()
    assert body["face_count"] == 1
    assert body["reason"] == "face_too_small"
    assert body["metrics"]["face_size_px"] == 40
    assert body["metrics"]["blur_score"] == 0.0
    assert body["aligned_jpeg_b64"] is None
    assert body["embedding"] is None
    assert harness.embedder.calls == []


def test_extract_face_ratio_too_small(harness_factory: Any) -> None:
    harness = harness_factory(
        settings_overrides={"quality": {"min_face_ratio": 0.5}},
        detector=FakeFaceDetector(default=(make_detection((100.0, 100.0, 300.0, 300.0)),)),
    )
    body = post_extract(harness.client, good_image_bytes()).json()
    assert body["face_count"] == 1
    assert body["reason"] == "face_ratio_too_small"
    assert body["metrics"]["face_size_px"] == 200
    assert body["metrics"]["face_ratio"] == pytest.approx(200.0 / 480.0)


def test_extract_low_det_score_maps_to_api_code(harness_factory: Any) -> None:
    detector = FakeFaceDetector(
        default=(make_detection((100.0, 100.0, 300.0, 300.0), score=0.3),)
    )
    harness = harness_factory(detector=detector)
    body = post_extract(harness.client, good_image_bytes()).json()
    assert body["face_count"] == 1
    assert body["reason"] == "low_detection_score"
    assert body["metrics"]["det_score"] == pytest.approx(0.3)
    assert body["metrics"]["face_size_px"] == 200
    assert body["embedding"] is None
    assert harness.embedder.calls == []


def test_extract_blurry_image(harness_factory: Any) -> None:
    black = np.zeros((480, 640, 3), dtype=np.uint8)
    harness = harness_factory()
    body = post_extract(harness.client, encode_jpeg_bytes(black)).json()
    assert body["face_count"] == 1
    assert body["reason"] == "blurry"
    assert body["metrics"]["blur_score"] < 60.0
    assert body["metrics"]["face_size_px"] == 200
    assert body["aligned_jpeg_b64"] is None
    assert body["embedding"] is None
    assert harness.embedder.calls == []


def test_extract_invalid_landmarks_rejected_as_blurry(harness_factory: Any) -> None:
    detector = FakeFaceDetector(
        default=(make_detection((100.0, 100.0, 300.0, 300.0), landmarks=None),)
    )
    harness = harness_factory(detector=detector)
    body = post_extract(harness.client, good_image_bytes()).json()
    assert body["face_count"] == 1
    assert body["faces"][0]["landmarks_valid"] is False
    assert body["reason"] == "blurry"
    assert body["metrics"]["blur_score"] == 0.0
    assert body["aligned_jpeg_b64"] is None
    assert body["embedding"] is None
    assert harness.embedder.calls == []


def test_extract_invalid_image_returns_400(harness_factory: Any) -> None:
    harness = harness_factory()
    response = post_extract(harness.client, b"this is not an image")
    assert_error(response, 400, "invalid_image")
    assert harness.detector.calls == []


def test_extract_pixel_limit_returns_400(harness_factory: Any) -> None:
    harness = harness_factory(
        settings_overrides={"quality": {"max_upload_pixels": 100}},
    )
    response = post_extract(harness.client, small_image_bytes())
    error = assert_error(response, 400, "image_too_large")
    assert "像素" in error["message"]
    assert harness.detector.calls == []


def test_extract_upload_bytes_limit_returns_400(harness_factory: Any) -> None:
    harness = harness_factory(settings_overrides={"web": {"max_upload_bytes": 100}})
    data = small_image_bytes()
    assert len(data) > 100
    response = post_extract(harness.client, data)
    error = assert_error(response, 400, "image_too_large")
    assert "图片大小超过上限" in error["message"]


def test_extract_body_limit_returns_400(harness_factory: Any) -> None:
    harness = harness_factory(settings_overrides={"web": {"max_upload_bytes": 10}})
    body, headers = make_multipart(b"x" * 70_000)
    response = harness.client.post("/internal/faces/extract", content=body, headers=headers)
    error = assert_error(response, 400, "image_too_large")
    assert "上传内容大小" in error["message"]


def test_extract_invalid_multipart_returns_400(harness_factory: Any) -> None:
    harness = harness_factory()
    response = harness.client.post(
        "/internal/faces/extract",
        content=b"garbage",
        headers={"content-type": "application/json"},
    )
    assert_error(response, 400, "invalid_multipart")


def test_extract_missing_file_field_returns_400(harness_factory: Any) -> None:
    harness = harness_factory()
    response = post_extract(harness.client, good_image_bytes(), field_name="image")
    error = assert_error(response, 400, "bad_request")
    assert "file" in error["message"]


def test_extract_internal_error_logged_and_hidden(harness_factory: Any) -> None:
    detector = FakeFaceDetector(default=(RuntimeError("模型内部崩溃"),))
    harness = harness_factory(detector=detector)
    response = post_extract(harness.client, good_image_bytes())
    error = assert_error(response, 500, "internal_error")
    assert "模型内部崩溃" not in error["message"]
    logs = harness.logs.events("face_extraction_failed")
    assert len(logs) == 1
    assert logs[0].levelno == logging.ERROR
    assert harness.logs.events("internal_api_error")


# --------------------------------------------------------------------------- 抓拍


def test_capture_without_frame_returns_503(harness_factory: Any) -> None:
    harness = harness_factory()
    response = harness.client.post("/internal/faces/capture", json={})
    assert_error(response, 503, "camera_unavailable")


def test_capture_with_fresh_frame_succeeds(harness_factory: Any) -> None:
    harness = harness_factory()
    image = cv2.imdecode(
        np.frombuffer(good_image_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    harness.hub.publish(Frame(image=image, captured_at=DEFAULT_NOW, frame_id=1))
    response = harness.client.post("/internal/faces/capture", json={})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["face_count"] == 1
    assert body["reason"] is None
    assert body["embedding_dim"] == DIM
    assert body["aligned_jpeg_b64"]


def test_capture_with_stale_frame_returns_503(harness_factory: Any) -> None:
    harness = harness_factory()
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    stale_at = DEFAULT_NOW - timedelta(seconds=5)
    harness.hub.publish(Frame(image=image, captured_at=stale_at, frame_id=1))
    response = harness.client.post("/internal/faces/capture", json={})
    assert_error(response, 503, "camera_unavailable")
    assert harness.detector.calls == []


def test_capture_with_future_frame_beyond_tolerance_returns_503(harness_factory: Any) -> None:
    harness = harness_factory()
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    future_at = DEFAULT_NOW + timedelta(seconds=3)
    harness.hub.publish(Frame(image=image, captured_at=future_at, frame_id=1))
    response = harness.client.post("/internal/faces/capture", json={})
    assert_error(response, 503, "camera_unavailable")


def test_capture_with_naive_timestamp_returns_503(harness_factory: Any) -> None:
    harness = harness_factory()
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    harness.hub.publish(
        Frame(image=image, captured_at=DEFAULT_NOW.replace(tzinfo=None), frame_id=1)
    )
    response = harness.client.post("/internal/faces/capture", json={})
    assert_error(response, 503, "camera_unavailable")


# --------------------------------------------------------------------------- 单帧预览


def test_preview_frame_without_data_returns_503(harness_factory: Any) -> None:
    harness = harness_factory()
    assert_error(harness.client.get("/internal/preview/frame"), 503, "no_frame")
    assert_error(
        harness.client.get("/internal/preview/frame?annotated=0"), 503, "no_frame"
    )


def test_preview_frame_annotated_and_raw(harness_factory: Any) -> None:
    harness = harness_factory()
    annotated = encode_jpeg_bytes(make_image(64, 48, seed=5))
    raw_image = make_image(640, 480, seed=3)
    harness.hub.publish(Frame(image=raw_image, captured_at=DEFAULT_NOW, frame_id=1))
    harness.hub.publish_annotated(annotated, DEFAULT_NOW)

    for query in ("", "?annotated=1", "?annotated=true"):
        response = harness.client.get(f"/internal/preview/frame{query}")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"
        assert response.headers["cache-control"] == "no-store"
        assert response.content == annotated

    raw_response = harness.client.get("/internal/preview/frame?annotated=0")
    assert raw_response.status_code == 200
    assert raw_response.headers["content-type"] == "image/jpeg"
    decoded = cv2.imdecode(
        np.frombuffer(raw_response.content, dtype=np.uint8), cv2.IMREAD_COLOR
    )
    assert decoded is not None
    assert decoded.shape == (480, 640, 3)


def test_preview_frame_raw_respects_snapshot_max_width(harness_factory: Any) -> None:
    harness = harness_factory(
        settings_overrides={"pipeline": {"snapshot_max_width_px": 320}}
    )
    raw_image = make_image(640, 480, seed=3)
    harness.hub.publish(Frame(image=raw_image, captured_at=DEFAULT_NOW, frame_id=1))
    response = harness.client.get("/internal/preview/frame?annotated=0")
    assert response.status_code == 200
    decoded = cv2.imdecode(
        np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_COLOR
    )
    assert decoded is not None
    assert decoded.shape == (240, 320, 3)


def test_preview_frame_annotated_missing_but_raw_present(harness_factory: Any) -> None:
    harness = harness_factory()
    harness.hub.publish(
        Frame(image=make_image(320, 240, seed=4), captured_at=DEFAULT_NOW, frame_id=1)
    )
    assert_error(
        harness.client.get("/internal/preview/frame?annotated=1"), 503, "no_frame"
    )
    raw = harness.client.get("/internal/preview/frame?annotated=0")
    assert raw.status_code == 200


def test_preview_frame_invalid_annotated_returns_400(harness_factory: Any) -> None:
    harness = harness_factory()
    response = harness.client.get("/internal/preview/frame?annotated=yes")
    assert_error(response, 400, "invalid_request")


def test_preview_frame_corrupt_raw_image_returns_503(harness_factory: Any) -> None:
    harness = harness_factory()
    harness.hub.publish(
        Frame(
            image=np.zeros((10, 10), dtype=np.uint8),  # 非三通道，编码前校验拒绝
            captured_at=DEFAULT_NOW,
            frame_id=1,
        )
    )
    assert_error(
        harness.client.get("/internal/preview/frame?annotated=0"), 503, "no_frame"
    )


# --------------------------------------------------------------------------- MJPEG


@pytest.mark.parametrize(
    "query",
    [
        "fps=abc",
        "fps=0",
        "fps=-5",
        "fps=nan",
        "quality=abc",
        "quality=0",
        "quality=-1",
        "annotated=maybe",
    ],
)
def test_preview_mjpeg_invalid_query_returns_400(harness_factory: Any, query: str) -> None:
    harness = harness_factory()
    response = harness.client.get(f"/internal/preview.mjpg?{query}")
    assert_error(response, 400, "invalid_request")


def test_preview_mjpeg_streams_annotated_frames_and_stops(harness_factory: Any) -> None:
    harness = harness_factory(placeholder_interval_seconds=0.05)
    frames = [encode_jpeg_bytes(make_image(32, 24, seed=10 + index)) for index in range(4)]
    published: list[bytes] = []
    done = threading.Event()

    def publisher() -> None:
        for jpeg in frames:
            published.append(jpeg)
            harness.hub.publish_annotated(jpeg, DEFAULT_NOW)
            time.sleep(0.02)
        time.sleep(0.3)
        harness.hub.close()
        done.set()

    thread = threading.Thread(target=publisher, daemon=True)
    thread.start()
    chunks: list[bytes] = []
    with harness.client.stream(
        "GET", "/internal/preview.mjpg?fps=60&quality=90"
    ) as response:
        assert response.status_code == 200
        content_type = response.headers["content-type"]
        assert content_type.startswith("multipart/x-mixed-replace")
        assert "boundary=frame" in content_type
        assert "no-store" in response.headers["cache-control"]
        assert response.headers["x-accel-buffering"] == "no"
        for chunk in response.iter_raw():
            chunks.append(chunk)
            if len(parse_mjpeg_parts(b"".join(chunks))) >= 2:
                break
    thread.join(timeout=3.0)
    assert not thread.is_alive()

    parts = parse_mjpeg_parts(b"".join(chunks))
    assert len(parts) >= 2
    assert all(part in frames for part in parts)


def test_preview_mjpeg_raw_mode_encodes_latest_frame(harness_factory: Any) -> None:
    harness = harness_factory(placeholder_interval_seconds=0.05)
    raw_image = make_image(320, 240, seed=6)
    harness.hub.publish(Frame(image=raw_image, captured_at=DEFAULT_NOW, frame_id=1))
    chunks: list[bytes] = []
    with harness.client.stream(
        "GET", "/internal/preview.mjpg?annotated=0&fps=30"
    ) as response:
        assert response.status_code == 200
        for chunk in response.iter_raw():
            chunks.append(chunk)
            parts = parse_mjpeg_parts(b"".join(chunks))
            if parts:
                break
    parts = parse_mjpeg_parts(b"".join(chunks))
    assert parts
    decoded = cv2.imdecode(np.frombuffer(parts[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (240, 320, 3)


def test_preview_mjpeg_placeholder_when_no_frames(harness_factory: Any) -> None:
    harness = harness_factory(placeholder_interval_seconds=0.04, monitor_state="idle")
    result: dict[str, Any] = {}

    def reader() -> None:
        chunks: list[bytes] = []
        with harness.client.stream("GET", "/internal/preview.mjpg") as response:
            result["status"] = response.status_code
            for chunk in response.iter_raw():
                chunks.append(chunk)
        result["raw"] = b"".join(chunks)

    def closer() -> None:
        time.sleep(0.22)
        harness.hub.close()

    reader_thread = threading.Thread(target=reader, daemon=True)
    closer_thread = threading.Thread(target=closer, daemon=True)
    reader_thread.start()
    closer_thread.start()
    reader_thread.join(timeout=5.0)
    closer_thread.join(timeout=5.0)
    assert not reader_thread.is_alive(), "占位流未在关闭后结束"
    assert result["status"] == 200
    parts = parse_mjpeg_parts(result["raw"])
    assert len(parts) >= 2
    decoded = cv2.imdecode(np.frombuffer(parts[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (360, 640, 3)


def test_preview_mjpeg_supports_multiple_concurrent_consumers(
    harness_factory: Any,
) -> None:
    harness = harness_factory(placeholder_interval_seconds=0.05)
    stop_publishing = threading.Event()
    received: dict[str, list[bytes]] = {"a": [], "b": []}

    def publisher() -> None:
        index = 0
        while not stop_publishing.is_set():
            index += 1
            harness.hub.publish_annotated(
                encode_jpeg_bytes(make_image(32, 24, seed=100 + index)), DEFAULT_NOW
            )
            time.sleep(0.01)
        harness.hub.close()

    def consume(name: str) -> None:
        client = TestClient(harness.app)
        try:
            with client.stream("GET", "/internal/preview.mjpg?fps=60") as response:
                assert response.status_code == 200
                raw = b""
                for chunk in response.iter_raw():
                    raw += chunk
                    parts = parse_mjpeg_parts(raw)
                    if len(parts) >= 2:
                        received[name] = parts
                        break
        finally:
            client.close()

    publisher_thread = threading.Thread(target=publisher, daemon=True)
    consumers = [
        threading.Thread(target=consume, args=(name,), daemon=True) for name in ("a", "b")
    ]
    publisher_thread.start()
    for thread in consumers:
        thread.start()
    for thread in consumers:
        thread.join(timeout=5.0)
        assert not thread.is_alive()
    stop_publishing.set()
    publisher_thread.join(timeout=3.0)
    assert not publisher_thread.is_alive()
    for name in ("a", "b"):
        assert len(received[name]) >= 2
        for part in received[name]:
            assert part[:2] == b"\xff\xd8"


# --------------------------------------------------------------------------- 统一错误信封


def test_unknown_path_returns_unified_404(harness_factory: Any) -> None:
    harness = harness_factory()
    assert_error(harness.client.get("/internal/not-exist"), 404, "not_found")


def test_method_not_allowed_returns_unified_405(harness_factory: Any) -> None:
    harness = harness_factory()
    assert_error(harness.client.post("/internal/health", json={}), 405, "method_not_allowed")
    assert_error(harness.client.get("/internal/faces/extract"), 405, "method_not_allowed")


def test_error_response_helper_shape() -> None:
    response = error_response(418, "teapot", "我是茶壶")
    assert response.status_code == 418
    payload = response.body
    assert b'"code":"teapot"' in payload
    assert b'"message"' in payload


def test_openapi_docs_disabled(harness_factory: Any) -> None:
    harness = harness_factory()
    assert_error(harness.client.get("/docs"), 404, "not_found")
    assert_error(harness.client.get("/openapi.json"), 404, "not_found")
