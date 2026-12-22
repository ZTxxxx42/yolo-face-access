"""推理服务进程集成测试（DESIGN 2.2 / 5.7 / 6.3 / 9.3）。

用真实 SQLite（临时目录 + Alembic 迁移）+ 真实媒体存储 + 目录图片帧源 + 假检测器/假
嵌入器，在进程内线程中运行完整 ``run_inference_service``，通过真实 HTTP 验证内部 API
与 M5 ``HttpInferenceClient`` 的端到端契约；另以子进程方式验证启动失败路径的中文输出
与退出码。

不依赖真实模型权重、摄像头或 RTSP 源；不修改 ``tests/conftest.py``。
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import httpx
import numpy as np
import pytest
from alembic import command
from helpers import make_alembic_config

from face_access import __version__
from face_access.application.ports import FaceDetection
from face_access.application.services.errors import InvalidImageError
from face_access.application.services.protocols import FaceExtraction
from face_access.inference.service import ServiceDependencies, run_inference_service
from face_access.infrastructure.config import Settings, load_config
from face_access.infrastructure.db.embedding import encode_embedding
from face_access.infrastructure.db.engine import Database
from face_access.infrastructure.db.repository import Repositories, create_repositories
from face_access.infrastructure.inference_client import HttpInferenceClient
from face_access.infrastructure.vision.fakes import FakeFaceDetector, FakeFaceEmbedder

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"

DIM = 512
EMBEDDER_VERSION = "fake-embedder:000000000000"
DETECTOR_SHA = "a" * 64
EMBEDDER_SHA = "b" * 64
FACE_BBOX = (100.0, 100.0, 300.0, 300.0)
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FRAME_COUNT = 40

_VEC_A = np.zeros(DIM, dtype=np.float32)
_VEC_A[0] = 1.0
_VEC_B = np.zeros(DIM, dtype=np.float32)
_VEC_B[1] = 1.0


# --------------------------------------------------------------------------- 基础辅助


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _landmarks_for(bbox: tuple[float, float, float, float]) -> tuple[tuple[float, float], ...]:
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    return (
        (x1 + 0.25 * w, y1 + 0.30 * h),
        (x1 + 0.75 * w, y1 + 0.30 * h),
        (x1 + 0.50 * w, y1 + 0.52 * h),
        (x1 + 0.35 * w, y1 + 0.75 * h),
        (x1 + 0.65 * w, y1 + 0.75 * h),
    )


def _make_detection() -> FaceDetection:
    return FaceDetection(
        bbox=FACE_BBOX,
        score=0.9,
        landmarks=_landmarks_for(FACE_BBOX),
        source="yolo",
    )


def _make_models(_settings: Settings, _logger: logging.Logger) -> SimpleNamespace:
    detector = FakeFaceDetector(default=(_make_detection(),))
    embedder = FakeFaceEmbedder(dim=DIM, version=EMBEDDER_VERSION, default_vector=_VEC_A)
    manifest = SimpleNamespace(
        detector=SimpleNamespace(
            id="fake-detector",
            sha256=DETECTOR_SHA,
            input=SimpleNamespace(shape=(1, 3, 640, 640)),
        ),
        embedder=SimpleNamespace(
            id="fake-embedder",
            sha256=EMBEDDER_SHA,
            input=SimpleNamespace(shape=(1, 3, 112, 112)),
        ),
        embedder_version=EMBEDDER_VERSION,
    )
    return SimpleNamespace(detector=detector, embedder=embedder, manifest=manifest)


def _noise_frame_bytes(seed: int = 1) -> bytes:
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, size=(FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    return bytes(buf.tobytes())


def _write_frames_dir(directory: Path, count: int = FRAME_COUNT) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    data = _noise_frame_bytes()
    for index in range(count):
        (directory / f"frame_{index:03d}.jpg").write_bytes(data)
    return directory


def _decode_jpeg(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert image is not None, "JPEG 解码失败"
    return image


def _base_config(tmp_path: Path, port: int) -> dict[str, Any]:
    base_url = f"http://127.0.0.1:{port}"
    return {
        "app": {"data_dir": str(tmp_path / "data")},
        "logging": {"level": "WARNING", "format": "text"},
        "inference": {"host": "127.0.0.1", "port": port, "internal_base_url": base_url},
        "camera": {
            "source_type": "file",
            "file": {
                "path": str(tmp_path / "frames"),
                "loop": True,
                "realtime": True,
                "fps": 30.0,
            },
            "max_frame_age_ms": 1500,
            "stall_timeout_s": 3.0,
        },
        "pipeline": {"detect_fps": 20.0, "preview_fps": 20.0},
        "recognition": {"interval_ms": 100},
        "dedup": {"cooldown_seconds": 0.0},
        "gallery": {"poll_interval_seconds": 3600.0},
        "models": {"manifest_path": str(tmp_path / "models" / "manifest.json")},
    }


def _upgrade_db(config_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FACE_ACCESS_CONFIG", str(config_path))
    command.upgrade(make_alembic_config(), "head")


def _seed_person(
    repos: Repositories,
    *,
    person_id: str,
    person_no: str,
    name: str,
    template_id: str,
    vector: np.ndarray,
) -> None:
    now = datetime.now(UTC)
    repos.person.create(
        person_id=person_id,
        person_no=person_no,
        name=name,
        now=now,
    )
    repos.face_template.add(
        template_id=template_id,
        person_id=person_id,
        image_path=f"faces/{person_id}/{template_id}.jpg",
        embedding=encode_embedding(vector, dim=DIM),
        embedding_dim=DIM,
        embedder_version=EMBEDDER_VERSION,
        det_score=0.9,
        blur_score=200.0,
        face_size_px=200.0,
        source="upload",
        now=now,
    )


class _RecordingDatabase:
    """包装真实 :class:`Database`，记录 ``dispose`` 调用并透传全部属性。"""

    def __init__(self, inner: Database) -> None:
        self._inner = inner
        self.disposed = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def dispose(self) -> None:
        self.disposed += 1
        self._inner.dispose()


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


def _make_test_logger() -> tuple[logging.Logger, _LogCapture]:
    _LOGGER_COUNTER["n"] += 1
    logger = logging.getLogger(f"face_access.test.integration.inference.{_LOGGER_COUNTER['n']}")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    capture = _LogCapture()
    logger.handlers = [capture]
    return logger, capture


def _wait_until(
    predicate: Any,
    *,
    timeout: float,
    what: str,
    thread: threading.Thread | None = None,
) -> Any:
    deadline = time.monotonic() + timeout
    last_error: BaseException | None = None
    while time.monotonic() < deadline:
        if thread is not None and not thread.is_alive():
            raise AssertionError(f"推理服务线程已提前退出（等待 {what}）")
        try:
            result = predicate()
        except Exception as exc:  # noqa: BLE001 - 轮询期间服务尚未就绪
            last_error = exc
        else:
            if result:
                return result
        time.sleep(0.05)
    raise AssertionError(f"等待 {what} 超时（最后一次异常：{last_error!r}）")


def _wait_ready(
    client: HttpInferenceClient,
    thread: threading.Thread,
) -> dict[str, Any]:
    def _ready() -> dict[str, Any] | None:
        payload = client.health()
        camera = payload.get("camera") or {}
        stats = payload.get("pipeline") or {}
        if (
            payload.get("status") == "ok"
            and camera.get("state") == "streaming"
            and int(stats.get("frames_processed", 0)) >= 3
            and int(stats.get("events_emitted_total", 0)) >= 1
        ):
            return payload
        return None

    return _wait_until(_ready, timeout=20.0, thread=thread, what="推理服务就绪")


def _fetch_events(db_path: Path) -> list[dict[str, Any]]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT * FROM access_event ORDER BY occurred_at, id").fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


async def _read_mjpeg_head(base_url: str, *, timeout: float = 5.0) -> bytes:
    client = HttpInferenceClient(base_url, timeout_seconds=2.0)
    stream = client.open_preview_stream(annotated=True)
    collected = bytearray()
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            remaining = max(0.1, deadline - time.monotonic())
            chunk = await asyncio.wait_for(stream.__anext__(), timeout=remaining)
            collected.extend(chunk)
            if b"\r\n\r\n" in collected and b"\xff\xd8" in collected:
                return bytes(collected)
        raise AssertionError("MJPEG 预览流在超时内未返回 JPEG 帧")
    finally:
        await stream.aclose()
        client.close()


def _assert_extraction(extraction: FaceExtraction) -> None:
    assert extraction.face_count == 1
    assert extraction.reason is None
    assert extraction.det_score == pytest.approx(0.9)
    assert extraction.blur_score is not None and extraction.blur_score > 60.0
    assert extraction.face_size_px == 200
    assert extraction.face_ratio == pytest.approx(200 / FRAME_HEIGHT, rel=1e-4)
    assert extraction.embedding is not None and len(extraction.embedding) == DIM
    assert np.linalg.norm(extraction.embedding) == pytest.approx(1.0, abs=1e-5)
    assert extraction.embedding[0] > 0.99
    assert extraction.embedding_dim == DIM
    assert extraction.embedder_version == EMBEDDER_VERSION
    assert extraction.aligned_jpeg is not None
    assert extraction.aligned_jpeg.startswith(b"\xff\xd8")
    aligned = _decode_jpeg(extraction.aligned_jpeg)
    assert aligned.shape == (112, 112, 3)


# --------------------------------------------------------------------------- 主流程集成


def test_service_end_to_end_internal_api_and_m5_client(
    write_config: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Windows 系统代理（注册表 Internet Settings）会被 httpx 默认 trust_env 读取；
    # 若本机开着系统代理，发往 127.0.0.1 的请求会被转发到代理而得到 502。
    # 测试通过 NO_PROXY 显式声明回环地址直连，不改动被测客户端实现。
    for key in ("NO_PROXY", "no_proxy"):
        existing = os.environ.get(key, "")
        value = f"{existing},127.0.0.1,localhost" if existing else "127.0.0.1,localhost"
        monkeypatch.setenv(key, value)
    _write_frames_dir(tmp_path / "frames")
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    config_path = write_config(_base_config(tmp_path, port))
    _upgrade_db(config_path, monkeypatch)
    settings = load_config(config_path)
    db_path = settings.app.db_path
    media_dir = settings.app.media_dir

    db = Database.from_config(settings)
    try:
        repos = create_repositories(db)
        version_before = repos.gallery_state.get_version()
        _seed_person(
            repos,
            person_id="p1",
            person_no="E001",
            name="张三",
            template_id="t1",
            vector=_VEC_A,
        )
        seed_version = repos.gallery_state.get_version()
    finally:
        db.dispose()
    assert seed_version == version_before + 2

    logger, capture = _make_test_logger()
    stop_event = threading.Event()
    created_databases: list[_RecordingDatabase] = []

    def _create_database(config: Settings) -> _RecordingDatabase:
        wrapped = _RecordingDatabase(Database.from_config(config))
        created_databases.append(wrapped)
        return wrapped

    dependencies = ServiceDependencies(
        logger=logger,
        stop_event=stop_event,
        configure_logging=False,
        install_signal_handlers=False,
        load_models=_make_models,
        create_database=_create_database,
        disk_free_fn=lambda _path: 8 * 1024**3,
        gallery_init_max_attempts=2,
        gallery_init_retry_delay_s=0.0,
        capture_error_retry_delay_s=0.02,
        stats_log_interval_seconds=0.05,
        join_timeout_seconds=5.0,
        shutdown_budget_seconds=20.0,
        uvicorn_graceful_shutdown_seconds=2.0,
    )
    outcome: dict[str, int] = {}

    def _run_service() -> None:
        outcome["code"] = run_inference_service(settings, dependencies=dependencies)

    service_thread = threading.Thread(
        target=_run_service,
        name="test-inference-service",
        daemon=True,
    )
    service_thread.start()
    client = HttpInferenceClient(base_url, timeout_seconds=2.0)
    http_client = httpx.Client(base_url=base_url, timeout=3.0)
    try:
        health = _wait_ready(client, service_thread)

        # ---- /internal/health 全字段契约
        assert health["status"] == "ok"
        assert health["version"] == __version__
        assert isinstance(health["uptime_s"], (int, float)) and health["uptime_s"] >= 0
        camera = health["camera"]
        assert set(camera) == {
            "state",
            "source_type",
            "last_frame_at",
            "fps_est",
            "reconnects_total",
            "stall_seconds",
        }
        assert camera["state"] == "streaming"
        assert camera["source_type"] == "file"
        assert camera["reconnects_total"] == 0
        assert camera["stall_seconds"] <= 3.0
        assert isinstance(camera["last_frame_at"], str)
        assert datetime.fromisoformat(camera["last_frame_at"]).tzinfo is not None

        pipeline_stats = health["pipeline"]
        assert set(pipeline_stats) == {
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
        assert pipeline_stats["detect_fps_target"] == pytest.approx(20.0)
        assert pipeline_stats["degraded"] is False
        assert pipeline_stats["consecutive_errors"] == 0
        assert pipeline_stats["frames_processed"] >= 3
        assert pipeline_stats["events_emitted_total"] >= 1
        assert pipeline_stats["dropped_frames"] >= 0
        for key in ("avg_detect_ms", "avg_embed_ms", "avg_frame_ms"):
            assert isinstance(pipeline_stats[key], (int, float)) and pipeline_stats[key] >= 0
        assert pipeline_stats["last_frame_ms"] is not None
        assert pipeline_stats["last_frame_ms"] >= 0

        gallery = health["gallery"]
        assert set(gallery) == {
            "version",
            "persons",
            "templates",
            "usable_templates",
            "skipped_model_mismatch",
            "loaded_at",
            "stale",
        }
        assert gallery["version"] == seed_version
        assert gallery["persons"] == 1
        assert gallery["templates"] == 1
        assert gallery["usable_templates"] == 1
        assert gallery["skipped_model_mismatch"] == 0
        assert gallery["stale"] is False
        assert datetime.fromisoformat(gallery["loaded_at"]).tzinfo is not None

        assert health["models"] == {
            "detector": {
                "id": "fake-detector",
                "sha256_prefix": DETECTOR_SHA[:12],
                "input_size": 640,
                "providers": [],
            },
            "embedder": {
                "id": "fake-embedder",
                "sha256_prefix": EMBEDDER_SHA[:12],
                "version": EMBEDDER_VERSION,
                "input_size": 112,
                "dim": DIM,
                "providers": [],
            },
        }
        assert health["liveness"] == {"enabled": False, "provider": "noop"}
        assert health["actuator"] == {"type": "noop"}
        assert health["warnings"] == []

        # ---- 流水线真实写入 SQLite 与媒体目录（允许判定 + 存储快照）
        events = _fetch_events(db_path)
        assert events, "流水线未写入任何通行事件"
        event = events[0]
        assert event["decision"] == "allowed"
        assert event["decision_reason"] == "allowed"
        assert event["person_id"] == "p1"
        assert event["person_no_snapshot"] == "E001"
        assert event["person_name_snapshot"] == "张三"
        assert event["similarity"] == pytest.approx(1.0, abs=1e-3)
        assert event["threshold_snapshot"] == pytest.approx(0.45)
        assert event["face_count"] == 1
        assert event["snapshot_status"] == "stored"
        snapshot_rel = event["snapshot_path"]
        assert isinstance(snapshot_rel, str)
        assert snapshot_rel.startswith("snapshots/")
        assert snapshot_rel.endswith(f"/{event['id']}.jpg")
        snapshot_file = media_dir / snapshot_rel
        assert snapshot_file.is_file()
        snapshot_bytes = snapshot_file.read_bytes()
        assert snapshot_bytes.startswith(b"\xff\xd8")
        assert _decode_jpeg(snapshot_bytes).shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)

        # ---- 预览帧与 MJPEG 流（含响应头与错误信封的原始 HTTP 检查）
        annotated_jpeg = client.get_preview_frame(annotated=True)
        raw_jpeg = client.get_preview_frame(annotated=False)
        for jpeg in (annotated_jpeg, raw_jpeg):
            assert jpeg.startswith(b"\xff\xd8")
            assert _decode_jpeg(jpeg).shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)

        response = http_client.get("/internal/preview/frame", params={"annotated": "0"})
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"
        assert response.headers["cache-control"] == "no-store"
        assert response.content.startswith(b"\xff\xd8")

        with http_client.stream(
            "GET", "/internal/preview.mjpg", params={"annotated": "1", "fps": "5"}
        ) as stream_response:
            assert stream_response.status_code == 200
            assert stream_response.headers["content-type"] == (
                "multipart/x-mixed-replace; boundary=frame"
            )
            head = bytearray()
            for chunk in stream_response.iter_bytes():
                head.extend(chunk)
                if b"\r\n\r\n" in head and b"\xff\xd8" in head:
                    break
        assert bytes(head).startswith(b"--frame\r\n")
        assert b"Content-Type: image/jpeg" in bytes(head)
        assert b"\xff\xd8" in bytes(head)

        stream_head = asyncio.run(_read_mjpeg_head(base_url))
        assert stream_head.startswith(b"--frame\r\n")
        assert b"Content-Length:" in stream_head
        assert b"\xff\xd8" in stream_head

        # ---- M5 客户端：提取 / 抓拍 / 错误映射
        extraction = client.extract_face(
            _noise_frame_bytes(),
            filename="face.jpg",
            content_type="image/jpeg",
        )
        _assert_extraction(extraction)
        _assert_extraction(client.capture_face())

        invalid_response = http_client.post(
            "/internal/faces/extract",
            files={"file": ("bad.txt", b"not an image", "text/plain")},
        )
        assert invalid_response.status_code == 400
        error_payload = invalid_response.json()
        assert error_payload["error"]["code"] == "invalid_image"
        assert error_payload["error"]["message"] == (
            "图片无法解码，请上传合法的 JPEG/PNG/WebP 图片"
        )
        with pytest.raises(InvalidImageError):
            client.extract_face(b"not an image", filename="bad.txt", content_type="text/plain")

        # ---- 底库增量重载：新增第二人后 POST reload，再核对 status/health 一致
        db2 = Database.from_config(settings)
        try:
            repos2 = create_repositories(db2)
            _seed_person(
                repos2,
                person_id="p2",
                person_no="E002",
                name="李四",
                template_id="t2",
                vector=_VEC_B,
            )
            expected_version = repos2.gallery_state.get_version()
        finally:
            db2.dispose()
        assert expected_version == seed_version + 2

        reload_payload = client.reload_gallery()
        assert set(reload_payload) == {
            "version",
            "persons",
            "templates",
            "usable_templates",
            "skipped_model_mismatch",
            "loaded_at",
        }
        assert reload_payload["version"] == expected_version
        assert reload_payload["persons"] == 2
        assert reload_payload["templates"] == 2
        assert reload_payload["usable_templates"] == 2
        assert reload_payload["skipped_model_mismatch"] == 0
        assert datetime.fromisoformat(reload_payload["loaded_at"]).tzinfo is not None

        status_payload = http_client.get("/internal/gallery/status").json()
        assert set(status_payload) == {
            "version",
            "persons",
            "templates",
            "usable_templates",
            "skipped_model_mismatch",
            "loaded_at",
            "stale",
        }
        assert status_payload["version"] == expected_version
        assert status_payload["persons"] == 2
        assert status_payload["stale"] is False
        assert client.health()["gallery"]["version"] == expected_version
    finally:
        http_client.close()
        client.close()
        stop_event.set()
        service_thread.join(timeout=20.0)

    assert not service_thread.is_alive(), "推理服务线程未在超时内退出"
    assert outcome.get("code") == 0, f"推理服务退出码异常：{outcome!r}"
    assert len(created_databases) == 1
    assert created_databases[0].disposed == 1
    assert not any(thread.name.startswith("inference-") for thread in threading.enumerate())

    starting = capture.events("inference_service_starting")
    assert len(starting) == 1
    assert getattr(starting[0], "host", None) == "127.0.0.1"
    assert getattr(starting[0], "port", None) == port
    assert getattr(starting[0], "camera_source_type", None) == "file"

    recorded = capture.events("event_recorded")
    assert recorded
    assert getattr(recorded[0], "person_id", None) == "p1"
    assert getattr(recorded[0], "decision", None) == "allowed"

    stats_records = [
        record
        for record in capture.records
        if getattr(record, "event", None) == "pipeline_stats"
        and hasattr(record, "camera_state")
    ]
    assert any(getattr(r, "camera_state", None) == "streaming" for r in stats_records)

    stopped = capture.events("inference_service_stopped")
    assert len(stopped) == 1
    assert getattr(stopped[0], "duration_ms", None) >= 0
    assert capture.events("gallery_reloaded")
    assert capture.events("actuator_invoked")
    assert not [record for record in capture.records if record.levelno >= logging.ERROR]


# --------------------------------------------------------------------------- 子进程失败路径


def _run_module(
    module: str,
    *args: str,
    cwd: Path,
) -> subprocess.CompletedProcess[str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key != "FACE_ACCESS_CONFIG" and not key.startswith("FACE_ACCESS__")
    }
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{SRC_DIR}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(SRC_DIR)
    )
    env["PYTHONIOENCODING"] = "utf-8"
    command_line = [sys.executable, "-m", module, *args]
    # Windows 安全软件偶发短暂锁定刚创建的临时目录，导致以其为 cwd 的 CreateProcess
    # 返回 WinError 5；短暂重试即可稳定通过（与项目代码无关的测试环境抖动）。
    last_error: PermissionError | None = None
    for _ in range(10):
        try:
            return subprocess.run(
                command_line,
                cwd=str(cwd),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=60,
                check=False,
            )
        except PermissionError as exc:  # pragma: no cover - 仅 Windows 环境抖动时触发
            last_error = exc
            time.sleep(0.2)
    raise AssertionError(f"无法启动子进程: {last_error}")


def test_module_fails_fast_when_database_not_initialized(
    write_config: Any,
    tmp_path: Path,
) -> None:
    config_path = write_config(_base_config(tmp_path, _free_port()))
    result = _run_module("face_access.inference", "--config", str(config_path), cwd=tmp_path)
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    assert "Traceback" not in result.stdout
    assert "推理服务启动失败：数据库结构版本不匹配：当前 未初始化，期望 0002_core_schema" in (
        result.stderr
    )
    assert "请先启动 Web 管理服务完成数据库迁移，再启动推理服务。" in result.stderr


def test_module_refuses_non_loopback_bind_host(
    write_config: Any,
    tmp_path: Path,
) -> None:
    config = _base_config(tmp_path, _free_port())
    config["inference"]["host"] = "0.0.0.0"
    config_path = write_config(config)
    result = _run_module("face_access.inference", "--config", str(config_path), cwd=tmp_path)
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    assert "Traceback" not in result.stdout
    assert "推理服务内部 HTTP 无鉴权，只允许绑定 127.0.0.1" in result.stderr
    assert "inference.host='0.0.0.0'" in result.stderr
    assert "拒绝启动" in result.stderr


def test_module_reports_missing_model_manifest(
    write_config: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = write_config(_base_config(tmp_path, _free_port()))
    _upgrade_db(config_path, monkeypatch)
    result = _run_module("face_access.inference", "--config", str(config_path), cwd=tmp_path)
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    assert "Traceback" not in result.stdout
    assert "推理服务启动失败：模型加载失败：未找到模型清单：" in result.stderr
    assert str(tmp_path / "models" / "manifest.json") in result.stderr
