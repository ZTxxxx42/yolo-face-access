"""Web 集成测试辅助（非 fixture）：假推理客户端、可控时钟、配置构造与常用请求封装。

所有集成测试不依赖真实摄像头、模型或推理进程：
- :class:`FakeInferenceClient` 实现应用层 ``InferenceClient`` 端口，可编程返回/抛错并记录调用；
- :class:`FakeClock` 提供可推进的 UTC 时钟，避免真实 ``sleep``；
- :func:`create_web_client` 写出临时配置、执行真实 Alembic 迁移、
  构造 FastAPI 应用与 ``TestClient``。
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi.testclient import TestClient

from face_access.application.services.protocols import FaceExtraction
from face_access.infrastructure.config import Settings, load_config
from face_access.web.app import create_app
from face_access.web.components import AppComponents, build_components

#: 测试配置里的初始管理员口令
DEFAULT_ADMIN_PASSWORD = "InitialPass123"
#: 首次登录后改成的口令（满足 >= 10 字符策略）
NEW_ADMIN_PASSWORD = "UpdatedPass456"
#: TestClient 默认 Host 为 testserver；变更请求需携带同源 Origin
ORIGIN = "http://testserver"
ORIGIN_HEADERS: dict[str, str] = {"Origin": ORIGIN}
#: 默认嵌入模型版本（与 FakeInferenceClient 默认 health 一致）
DEFAULT_EMBEDDER_VERSION = "1.0"


def make_jpeg(width: int = 160, height: int = 120) -> bytes:
    """用 OpenCV 生成一张合法 JPEG 字节串。"""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def make_png(width: int = 64, height: int = 64) -> bytes:
    """用 OpenCV 生成一张合法 PNG 字节串。"""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def default_health() -> dict[str, Any]:
    """FakeInferenceClient.health 的默认返回值（含嵌入模型版本）。"""
    return {
        "status": "ok",
        "camera": {"available": True},
        "models": {
            "detector": {"loaded": True, "version": "det-1.0"},
            "embedder": {
                "loaded": True,
                "id": "arcface",
                "sha256": "0123456789abcdef",
                "version": DEFAULT_EMBEDDER_VERSION,
            },
        },
    }


def face_extraction(**overrides: Any) -> FaceExtraction:
    """构造通过质量校验的默认 ``FaceExtraction``。"""
    payload: dict[str, Any] = {
        "face_count": 1,
        "reason": None,
        "det_score": 0.95,
        "blur_score": 200.0,
        "face_size_px": 112.0,
        "face_ratio": 0.25,
        "aligned_jpeg": make_jpeg(112, 112),
        "embedding": (0.1, 0.2, 0.3, 0.4),
        "embedding_dim": 4,
        "embedder_version": DEFAULT_EMBEDDER_VERSION,
    }
    payload.update(overrides)
    return FaceExtraction(**payload)


class FakeClock:
    """可推进的 UTC 时钟（实现 ``Clock`` 端口）。"""

    def __init__(self, start: datetime | None = None) -> None:
        self._now = start or datetime(2026, 3, 1, 4, 0, 0, tzinfo=UTC)

    def now(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> datetime:
        self._now = self._now + timedelta(seconds=seconds)
        return self._now

    def set(self, value: datetime) -> None:
        self._now = value


class FakeInferenceClient:
    """可编程的推理客户端假实现（实现 ``InferenceClient`` 端口）。"""

    def __init__(self) -> None:
        self.health_result: dict[str, Any] | Exception = default_health()
        self.extract_result: FaceExtraction | Exception = face_extraction()
        # 抓拍来源标记由 FaceService 写入，Fake 只需返回同样的提取结果
        self.capture_result: FaceExtraction | Exception = face_extraction()
        self.reload_result: dict[str, Any] | Exception = {"status": "reloaded"}
        self.preview_frame_result: bytes | Exception = make_jpeg(320, 240)
        self.preview_stream_chunks: list[bytes] = [b"frame-1", b"frame-2"]
        self.preview_stream_error: Exception | None = None

        self.calls: list[str] = []
        self.extract_calls: list[dict[str, Any]] = []
        self.capture_calls = 0
        self.reload_calls = 0
        self.preview_frame_calls: list[bool] = []
        self.preview_stream_calls: list[bool] = []
        self.health_calls = 0
        self.closed = False

    # -- InferenceClient 端口 -------------------------------------------------
    def health(self) -> dict[str, Any]:
        self.health_calls += 1
        self.calls.append("health")
        if isinstance(self.health_result, Exception):
            raise self.health_result
        return self.health_result

    def extract_face(
        self,
        image_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> FaceExtraction:
        self.calls.append("extract_face")
        self.extract_calls.append(
            {
                "size": len(image_bytes),
                "data": image_bytes,
                "filename": filename,
                "content_type": content_type,
            }
        )
        if isinstance(self.extract_result, Exception):
            raise self.extract_result
        return self.extract_result

    def capture_face(self) -> FaceExtraction:
        self.calls.append("capture_face")
        self.capture_calls += 1
        if isinstance(self.capture_result, Exception):
            raise self.capture_result
        return self.capture_result

    def reload_gallery(self) -> dict[str, Any]:
        self.calls.append("reload_gallery")
        self.reload_calls += 1
        if isinstance(self.reload_result, Exception):
            raise self.reload_result
        return self.reload_result

    def get_preview_frame(self, *, annotated: bool = True) -> bytes:
        self.calls.append("get_preview_frame")
        self.preview_frame_calls.append(annotated)
        if isinstance(self.preview_frame_result, Exception):
            raise self.preview_frame_result
        return self.preview_frame_result

    def open_preview_stream(self, *, annotated: bool = True) -> AsyncIterator[bytes]:
        self.calls.append("open_preview_stream")
        self.preview_stream_calls.append(annotated)
        return self._stream()

    async def _stream(self) -> AsyncIterator[bytes]:
        if self.preview_stream_error is not None:
            raise self.preview_stream_error
        for chunk in self.preview_stream_chunks:
            yield chunk

    # -- 额外辅助 -------------------------------------------------------------
    def close(self) -> None:
        self.closed = True


class FastPasswordHasher:
    """快速口令哈希（仅集成测试用，避免大量 Argon2 计算拖慢测试）。"""

    def hash(self, password: str) -> str:
        digest = hashlib.sha256(password.encode("utf-8")).hexdigest()
        return f"fast${digest}"

    def verify(self, password_hash: str, password: str) -> bool:
        return hmac.compare_digest(password_hash, self.hash(password))


@dataclass
class WebTestApp:
    """一套构建好的 Web 测试环境。"""

    settings: Settings
    config_path: Path
    tmp_path: Path
    inference: FakeInferenceClient
    clock: FakeClock
    components: AppComponents
    app: Any
    client: TestClient
    _closed: bool = field(default=False, init=False, repr=False)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.client.close()
        finally:
            with contextlib.suppress(Exception):
                self.components.database.dispose()


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def base_web_config(
    tmp_path: Path,
    *,
    admin_password: str | None = DEFAULT_ADMIN_PASSWORD,
    static_dir: Path | None = None,
) -> dict[str, Any]:
    """返回 Web 集成测试的基础配置字典（绝对路径均位于 ``tmp_path`` 下）。"""
    data: dict[str, Any] = {
        "app": {
            "data_dir": str(tmp_path / "data"),
            "timezone": "Asia/Shanghai",
        },
        "web": {
            "static_dir": str(static_dir or (tmp_path / "frontend_dist")),
        },
        "admin": {"username": "admin"},
        "inference": {"internal_base_url": "http://127.0.0.1:8100"},
        "logging": {"level": "WARNING"},
    }
    if admin_password is not None:
        data["admin"]["initial_password"] = admin_password
    return data


def create_web_client(
    tmp_path: Path,
    write_config: Callable[..., Path],
    *,
    overrides: dict[str, Any] | None = None,
    admin_password: str | None = DEFAULT_ADMIN_PASSWORD,
    static_dir: Path | None = None,
    inference: FakeInferenceClient | None = None,
    clock: FakeClock | None = None,
    password_hasher: Any | None = None,
    initialize_admin: bool = True,
    max_templates_per_person: int | None = None,
    use_real_hasher: bool = False,
    enter_lifespan: bool = False,
    start_lifespan_scheduler: bool = False,
    scheduler_initial_delay_seconds: float = 60.0,
    scheduler_sleep: Callable[[float], Any] | None = None,
    retention_sleep: Callable[[float], Any] | None = None,
    retention_batch_delay_seconds: float = 0.0,
    config_name: str = "config.yaml",
    prepare: Callable[[Path], None] | None = None,
) -> WebTestApp:
    """写出临时配置、执行迁移并构造 ``create_app`` 与 ``TestClient``。

    ``enter_lifespan=True`` 时通过 ``with TestClient(app)`` 方式启动（返回前已进入 lifespan，
    调用方需负责 ``close()``；``close`` 不会退出上下文，故 lifespan 测试建议直接使用
    ``with create_app(...) as client``）。
    """
    data = base_web_config(tmp_path, admin_password=admin_password, static_dir=static_dir)
    if overrides:
        data = _deep_merge(data, overrides)
    config_path = write_config(data, name=config_name)
    settings = load_config(config_path)
    if prepare is not None:
        prepare(tmp_path)

    fake_inference = inference or FakeInferenceClient()
    fake_clock = clock or FakeClock()
    hasher = password_hasher or (None if use_real_hasher else FastPasswordHasher())
    components = build_components(
        settings,
        config_path=config_path,
        inference=fake_inference,
        clock=fake_clock,
        password_hasher=hasher,
        initialize_admin=initialize_admin,
        max_templates_per_person=max_templates_per_person,
        run_migrations=True,
        retention_batch_delay_seconds=retention_batch_delay_seconds,
        retention_sleep=retention_sleep,
    )
    app = create_app(
        settings,
        config_path=config_path,
        components=components,
        start_scheduler=start_lifespan_scheduler,
        scheduler_initial_delay_seconds=scheduler_initial_delay_seconds,
        scheduler_sleep=scheduler_sleep,
    )
    client = TestClient(app)
    if enter_lifespan:
        client.__enter__()
    return WebTestApp(
        settings=settings,
        config_path=config_path,
        tmp_path=tmp_path,
        inference=fake_inference,
        clock=fake_clock,
        components=components,
        app=app,
        client=client,
    )


# ---------------------------------------------------------------------------
# 请求封装
# ---------------------------------------------------------------------------
def login(
    client: TestClient,
    password: str = DEFAULT_ADMIN_PASSWORD,
    *,
    username: str = "admin",
    headers: dict[str, str] | None = None,
) -> Any:
    return client.post(
        "/api/auth/login",
        json={"username": username, "password": password},
        headers=ORIGIN_HEADERS if headers is None else headers,
    )


def change_password(
    client: TestClient,
    old_password: str = DEFAULT_ADMIN_PASSWORD,
    new_password: str = NEW_ADMIN_PASSWORD,
    *,
    headers: dict[str, str] | None = None,
) -> Any:
    return client.post(
        "/api/auth/password",
        json={"old_password": old_password, "new_password": new_password},
        headers=ORIGIN_HEADERS if headers is None else headers,
    )


def authenticate(client: TestClient, *, new_password: str = NEW_ADMIN_PASSWORD) -> None:
    """登录并把初始口令改为新口令（此后会话不再受强制改密限制）。"""
    login_resp = login(client)
    assert login_resp.status_code == 200, login_resp.text
    if login_resp.json()["must_change_password"]:
        pwd_resp = change_password(client, DEFAULT_ADMIN_PASSWORD, new_password)
        assert pwd_resp.status_code == 204, pwd_resp.text


def login_headers_for(client: TestClient) -> dict[str, str]:
    """登录并完成改密，返回带 Cookie 与 Origin 的请求头（供独立 client 复用会话）。"""
    authenticate(client)
    cookie = client.cookies.get("fa_session")
    assert cookie is not None
    return {"Origin": ORIGIN, "Cookie": f"fa_session={cookie}"}


def create_person(
    client: TestClient,
    *,
    person_no: str = "P001",
    name: str = "张三",
    headers: dict[str, str] | None = None,
    **extra: Any,
) -> Any:
    payload: dict[str, Any] = {"person_no": person_no, "name": name, **extra}
    return client.post(
        "/api/persons",
        json=payload,
        headers=ORIGIN_HEADERS if headers is None else headers,
    )


def upload_face(
    client: TestClient,
    person_id: str,
    data: bytes | None = None,
    *,
    filename: str = "face.jpg",
    content_type: str = "image/jpeg",
    field: str = "file",
    headers: dict[str, str] | None = None,
) -> Any:
    body = make_jpeg() if data is None else data
    return client.post(
        f"/api/persons/{person_id}/faces",
        files={field: (filename, body, content_type)},
        headers=ORIGIN_HEADERS if headers is None else headers,
    )


class EventCaptureHandler(logging.Handler):
    """收集日志记录（用于断言审计/安全事件日志）。"""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def events(self, event: str) -> list[logging.LogRecord]:
        return [record for record in self.records if getattr(record, "event", None) == event]

    def messages(self) -> str:
        return "\n".join(self.format(record) for record in self.records)


def capture_logs(*logger_names: str) -> EventCaptureHandler:
    """给指定 logger 挂上收集 handler（调用方负责 ``removeHandler``；pytest caplog 亦可）。"""
    handler = EventCaptureHandler()
    for name in logger_names or ("face_access",):
        logging.getLogger(name).addHandler(handler)
    return handler


__all__ = [
    "DEFAULT_ADMIN_PASSWORD",
    "DEFAULT_EMBEDDER_VERSION",
    "NEW_ADMIN_PASSWORD",
    "ORIGIN",
    "ORIGIN_HEADERS",
    "EventCaptureHandler",
    "FakeClock",
    "FakeInferenceClient",
    "FastPasswordHasher",
    "WebTestApp",
    "authenticate",
    "base_web_config",
    "capture_logs",
    "change_password",
    "create_person",
    "create_web_client",
    "default_health",
    "face_extraction",
    "login",
    "login_headers_for",
    "make_jpeg",
    "make_png",
    "upload_face",
]
