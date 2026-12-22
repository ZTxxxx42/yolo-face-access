"""实时预览、系统状态、静态托管、启动迁移与保留期清理集成测试。"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from web_helpers import (
    DEFAULT_ADMIN_PASSWORD,
    ORIGIN,
    FakeClock,
    FakeInferenceClient,
    FastPasswordHasher,
    WebTestApp,
    authenticate,
    base_web_config,
    create_web_client,
)

from face_access import __version__
from face_access.application.ports import AccessEventCreate, MediaStore
from face_access.application.services.errors import (
    CameraUnavailableError,
    InferenceUnavailableError,
    StartupError,
)
from face_access.infrastructure.config import load_config
from face_access.infrastructure.db.schema_version import (
    EXPECTED_SCHEMA_VERSION,
    SchemaVersionError,
    read_schema_version,
    verify_schema_version,
)
from face_access.infrastructure.migrations import MigrationError, ensure_database_ready
from face_access.web import __main__ as web_main
from face_access.web.components import AppComponents, build_components

BASE_UTC = datetime(2026, 3, 1, 4, 0, tzinfo=UTC)  # 本地（Asia/Shanghai）12:00:00
LOCAL_NOON_ISO = "2026-03-01T12:00:00+08:00"

SECURITY_HEADERS = {
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'"
    ),
}


@pytest.fixture
def web(tmp_path: Path, write_config) -> WebTestApp:
    app = create_web_client(tmp_path, write_config)
    authenticate(app.client)
    try:
        yield app
    finally:
        app.close()


def _assert_error(resp, *, status: int, code: str) -> dict:
    assert resp.status_code == status, resp.text
    error = resp.json()["error"]
    assert error["code"] == code
    assert error["request_id"] == resp.headers["X-Request-Id"]
    return error


def _assert_security_headers(resp) -> None:
    for name, value in SECURITY_HEADERS.items():
        assert resp.headers[name] == value, name
    assert resp.headers["X-Request-Id"]


def _insert_event(
    web: WebTestApp,
    event_id: str,
    occurred_at: datetime,
    *,
    snapshot_path: str | None = None,
    snapshot_status: str = "stored",
) -> None:
    web.components.repos.event.insert(
        AccessEventCreate(
            id=event_id,
            occurred_at=occurred_at,
            person_id=None,
            person_no_snapshot=None,
            person_name_snapshot=None,
            decision="denied",
            decision_reason="stranger",
            similarity=None,
            threshold_snapshot=0.45,
            face_count=1,
            track_id=None,
            snapshot_path=snapshot_path,
            snapshot_status=snapshot_status,
            created_at=occurred_at,
        )
    )


def _make_dist(tmp_path: Path, *, include_index: bool = True) -> Path:
    dist = tmp_path / ("dist" if include_index else "dist-no-index")
    (dist / "assets").mkdir(parents=True)
    if include_index:
        (dist / "index.html").write_text(
            "<!doctype html><html><body>spa-index</body></html>", encoding="utf-8"
        )
    (dist / "assets" / "app.js").write_text("console.log('app');", encoding="utf-8")
    (dist / "assets" / ".hidden.js").write_text("hidden-secret", encoding="utf-8")
    (dist / ".env").write_text("SECRET=1", encoding="utf-8")
    (dist / "secret.txt").write_text("top-secret", encoding="utf-8")
    return dist


# ---------------------------------------------------------------------------
# 实时预览
# ---------------------------------------------------------------------------
def test_preview_and_system_status_require_auth(tmp_path: Path, write_config) -> None:
    app = create_web_client(tmp_path, write_config)
    try:
        for path in ("/api/preview/frame", "/api/system/status"):
            _assert_error(app.client.get(path), status=401, code="unauthenticated")
        with app.client.stream("GET", "/api/preview/stream") as resp:
            assert resp.status_code == 401
            payload = json.loads(b"".join(resp.iter_bytes()))
            error = payload["error"]
            assert error["code"] == "unauthenticated"
            assert error["request_id"] == resp.headers["X-Request-Id"]
        assert app.inference.preview_frame_calls == []
        assert app.inference.preview_stream_calls == []
        assert app.inference.health_calls == 0
    finally:
        app.close()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, True),
        ("1", True),
        ("true", True),
        ("TRUE", True),
        ("0", False),
        ("false", False),
    ],
)
def test_preview_frame_annotated_parsing(
    web: WebTestApp, raw: str | None, expected: bool
) -> None:
    params = {} if raw is None else {"annotated": raw}
    resp = web.client.get("/api/preview/frame", params=params)
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"] == "image/jpeg"
    assert resp.headers["cache-control"] == "no-store"
    assert resp.content == web.inference.preview_frame_result
    assert web.inference.preview_frame_calls == [expected]
    assert resp.headers["X-Request-Id"]


def test_preview_frame_invalid_annotated_rejected(web: WebTestApp) -> None:
    resp = web.client.get("/api/preview/frame", params={"annotated": "maybe"})
    error = _assert_error(resp, status=422, code="validation_error")
    assert error["details"]["fields"] == {"annotated": "annotated 只能是 1 或 0"}
    assert web.inference.preview_frame_calls == []


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (CameraUnavailableError("当前没有可用的摄像头画面，请稍后重试"), "camera_unavailable"),
        (InferenceUnavailableError("推理服务暂不可用"), "inference_unavailable"),
    ],
)
def test_preview_frame_inference_errors_map_to_503(
    web: WebTestApp, error: Exception, code: str
) -> None:
    web.inference.preview_frame_result = error
    resp = web.client.get("/api/preview/frame")
    body = _assert_error(resp, status=503, code=code)
    assert body["message"] == str(error)


@pytest.mark.parametrize(("raw", "expected"), [(None, True), ("0", False), ("false", False)])
def test_preview_stream_returns_mjpeg(web: WebTestApp, raw: str | None, expected: bool) -> None:
    params = {} if raw is None else {"annotated": raw}
    health_before = web.inference.health_calls
    with web.client.stream("GET", "/api/preview/stream", params=params) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "multipart/x-mixed-replace; boundary=frame"
        assert resp.headers["cache-control"] == "no-cache, no-store"
        assert resp.headers["x-accel-buffering"] == "no"
        assert resp.headers["X-Request-Id"]
        body = b"".join(resp.iter_bytes())
    assert body == b"frame-1frame-2"
    assert web.inference.preview_stream_calls == [expected]
    assert web.inference.health_calls == health_before + 1


def test_preview_stream_invalid_annotated_rejected(web: WebTestApp) -> None:
    resp = web.client.get("/api/preview/stream", params={"annotated": "2"})
    error = _assert_error(resp, status=422, code="validation_error")
    assert "annotated" in error["details"]["fields"]
    assert web.inference.preview_stream_calls == []
    assert web.inference.health_calls == 0


def test_preview_stream_checks_inference_health_first(web: WebTestApp) -> None:
    web.inference.health_result = InferenceUnavailableError("推理服务暂不可用")
    resp = web.client.get("/api/preview/stream")
    body = _assert_error(resp, status=503, code="inference_unavailable")
    assert body["message"] == "推理服务暂不可用"
    assert web.inference.health_calls == 1
    assert web.inference.preview_stream_calls == []


# ---------------------------------------------------------------------------
# 系统状态
# ---------------------------------------------------------------------------
def test_system_status_reports_web_and_inference(web: WebTestApp) -> None:
    resp = web.client.get("/api/system/status")
    assert resp.status_code == 200, resp.text
    assert resp.headers["X-Request-Id"]
    body = resp.json()
    assert set(body) == {"web", "inference"}
    assert body["web"] == {
        "version": __version__,
        "time": LOCAL_NOON_ISO,
        "retention": {"last_run_at": None, "last_summary": None},
    }
    inference = body["inference"]
    assert inference["reachable"] is True
    assert inference["status"] == "ok"
    assert inference["camera"] == {"available": True}
    assert inference["models"]["embedder"]["version"] == "1.0"
    assert "127.0.0.1:8100" not in resp.text
    assert "rtsp" not in resp.text.lower()


@pytest.mark.parametrize(
    "health_error",
    [InferenceUnavailableError("推理服务暂不可用"), RuntimeError("connection refused")],
)
def test_system_status_degrades_when_inference_unreachable(
    web: WebTestApp, health_error: Exception
) -> None:
    web.inference.health_result = health_error
    resp = web.client.get("/api/system/status")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["web"]["version"] == __version__
    assert body["inference"] == {"reachable": False, "error": "推理服务暂不可用"}
    assert "connection refused" not in resp.text


def test_system_status_reports_retention_summary_after_manual_run(web: WebTestApp) -> None:
    asyncio.run(web.components.retention_service.run_once())
    resp = web.client.get("/api/system/status")
    assert resp.status_code == 200
    retention = resp.json()["web"]["retention"]
    assert retention["last_run_at"] == LOCAL_NOON_ISO
    assert retention["last_summary"] == {
        "started_at": LOCAL_NOON_ISO,
        "finished_at": LOCAL_NOON_ISO,
        "duration_ms": 0,
        "snapshots_expired": 0,
        "orphan_files_deleted": 0,
        "events_deleted": 0,
        "sessions_deleted": 0,
        "errors": 0,
    }


def test_manual_retention_endpoint_cleans_and_returns_summary(web: WebTestApp) -> None:
    components = web.components
    media = components.media
    media_root = media.root  # type: ignore[attr-defined]
    old_mtime = BASE_UTC - timedelta(hours=48)

    media.write_bytes("snapshots/2026/01/s1.jpg", b"jpeg-old")
    _insert_event(
        web,
        "e-snap",
        datetime(2026, 1, 10, 4, tzinfo=UTC),
        snapshot_path="snapshots/2026/01/s1.jpg",
    )
    _insert_event(web, "e-old", datetime(2025, 11, 1, 4, tzinfo=UTC))
    media.write_bytes("snapshots/orphan-old.jpg", b"orphan-old")
    _set_mtime(media_root / "snapshots/orphan-old.jpg", old_mtime)
    admin = components.repos.admin_user.get()
    assert admin is not None
    sessions = components.repos.admin_session
    sessions.create(
        session_id="sess-expired",
        admin_id=admin.id,
        created_at=BASE_UTC - timedelta(hours=40),
        expires_at=BASE_UTC - timedelta(hours=28),
    )

    resp = web.client.post("/api/system/retention/run", headers={"Origin": ORIGIN})

    assert resp.status_code == 200, resp.text
    expected = {
        "started_at": LOCAL_NOON_ISO,
        "finished_at": LOCAL_NOON_ISO,
        "duration_ms": 0,
        "snapshots_expired": 1,
        "orphan_files_deleted": 1,
        "events_deleted": 1,
        "sessions_deleted": 1,
        "errors": 0,
    }
    assert resp.json() == expected
    _assert_security_headers(resp)
    assert not media.exists("snapshots/2026/01/s1.jpg")
    assert not media.exists("snapshots/orphan-old.jpg")
    assert components.repos.event.get("e-old") is None
    record = components.repos.event.get("e-snap")
    assert record is not None
    assert record.snapshot_status == "expired"
    assert record.snapshot_path is None
    assert sessions.get("sess-expired") is None
    assert components.retention_service.last_run_at == BASE_UTC
    status = web.client.get("/api/system/status").json()
    assert status["web"]["retention"]["last_summary"] == expected


def test_manual_retention_endpoint_conflict_returns_409(web: WebTestApp) -> None:
    lock = web.components.retention_service._run_lock
    assert lock.acquire(blocking=False)
    try:
        resp = web.client.post("/api/system/retention/run", headers={"Origin": ORIGIN})
    finally:
        lock.release()
    error = _assert_error(resp, status=409, code="retention_already_running")
    assert "正在执行" in error["message"]
    assert "details" not in error
    assert web.components.retention_service.last_run_at is None


def test_manual_retention_endpoint_requires_auth_and_same_origin(
    tmp_path: Path, write_config
) -> None:
    web = create_web_client(tmp_path, write_config)
    try:
        resp = web.client.post("/api/system/retention/run", headers={"Origin": ORIGIN})
        _assert_error(resp, status=401, code="unauthenticated")
        assert web.components.retention_service.last_run_at is None

        authenticate(web.client)
        resp = web.client.post("/api/system/retention/run")
        _assert_error(resp, status=403, code="origin_check_failed")

        resp = web.client.post(
            "/api/system/retention/run", headers={"Origin": "http://evil.example"}
        )
        _assert_error(resp, status=403, code="origin_check_failed")

        resp = web.client.post(
            "/api/system/retention/run",
            content="{}",
            headers={"Origin": ORIGIN, "Content-Type": "text/plain"},
        )
        _assert_error(resp, status=403, code="unsupported_content_type")
        assert web.components.retention_service.last_run_at is None
    finally:
        web.close()


# ---------------------------------------------------------------------------
# 静态资源托管
# ---------------------------------------------------------------------------
def test_static_fallback_when_dist_missing(tmp_path: Path, write_config) -> None:
    app = create_web_client(tmp_path, write_config)
    try:
        root = app.client.get("/")
        assert root.status_code == 200
        assert root.headers["content-type"].startswith("application/json")
        assert root.json() == {
            "service": "face_access",
            "status": "ok",
            "message": "Web 管理服务运行中，前端静态资源尚未构建（frontend/dist 不存在）",
            "health": "/api/healthz",
        }
        _assert_security_headers(root)

        for path in ("/persons", "/assets/app.js", "/dashboard/persons/1"):
            resp = app.client.get(path)
            error = _assert_error(resp, status=503, code="static_unavailable")
            assert "frontend/dist" in error["message"]
            _assert_security_headers(resp)

        health = app.client.get("/api/healthz")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}
    finally:
        app.close()


def test_static_dist_without_index_reports_unavailable(tmp_path: Path, write_config) -> None:
    dist = _make_dist(tmp_path, include_index=False)
    app = create_web_client(tmp_path, write_config, static_dir=dist)
    try:
        root = app.client.get("/")
        assert root.status_code == 200
        assert root.json()["service"] == "face_access"
        assert root.json()["status"] == "ok"
        _assert_error(
            app.client.get("/assets/app.js"), status=503, code="static_unavailable"
        )
    finally:
        app.close()


def test_static_serves_dist_files_and_spa_fallback(tmp_path: Path, write_config) -> None:
    dist = _make_dist(tmp_path)
    index_html = (dist / "index.html").read_text(encoding="utf-8")
    app = create_web_client(tmp_path, write_config, static_dir=dist)
    try:
        root = app.client.get("/")
        assert root.status_code == 200
        assert root.text == index_html
        assert root.headers["content-type"].startswith("text/html")
        _assert_security_headers(root)

        asset = app.client.get("/assets/app.js")
        assert asset.status_code == 200
        assert asset.text == "console.log('app');"
        _assert_security_headers(asset)

        spa = app.client.get("/dashboard/persons/42")
        assert spa.status_code == 200
        assert spa.text == index_html
        assert spa.headers["content-type"].startswith("text/html")

        explicit = app.client.get("/index.html")
        assert explicit.status_code == 200
        assert explicit.text == index_html

        missing = app.client.get("/assets/missing.js")
        error = _assert_error(missing, status=404, code="not_found")
        assert error["message"] == "资源不存在"
        _assert_security_headers(missing)

        # 无扩展名的缺失路径回退 index.html
        fallback = app.client.get("/assets/missing")
        assert fallback.status_code == 200
        assert fallback.text == index_html

        # /api 永不回退静态资源
        _assert_error(app.client.get("/api/does-not-exist"), status=404, code="not_found")
        _assert_error(app.client.get("/api"), status=404, code="not_found")

        # 非 GET 请求不进入静态托管
        method_error = app.client.post("/assets/app.js")
        _assert_error(method_error, status=405, code="method_not_allowed")
    finally:
        app.close()


def test_static_rejects_hidden_and_traversal_paths(tmp_path: Path, write_config) -> None:
    dist = _make_dist(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("outside-secret", encoding="utf-8")
    app = create_web_client(tmp_path, write_config, static_dir=dist)
    try:
        for path in (
            "/.env",
            "/assets/.hidden.js",
            "/%2e%2e/outside.txt",
            "/assets/%2e%2e/outside.txt",
            "/assets/%2e%2e/index.html",
            "/assets%5capp.js",
        ):
            resp = app.client.get(path)
            assert resp.status_code == 404, f"{path}: {resp.status_code} {resp.text}"
            error = _assert_error(resp, status=404, code="not_found")
            assert error["message"] == "资源不存在"
            assert "SECRET=1" not in resp.text
            assert "hidden-secret" not in resp.text
            assert "outside-secret" not in resp.text
            assert "spa-index" not in resp.text
    finally:
        app.close()


# ---------------------------------------------------------------------------
# 启动、迁移与管理员初始化
# ---------------------------------------------------------------------------
def test_build_components_migrates_schema_and_initializes_admin(
    tmp_path: Path, write_config
) -> None:
    config_path = write_config(base_web_config(tmp_path))
    settings = load_config(config_path)
    components = build_components(
        settings,
        config_path=config_path,
        inference=FakeInferenceClient(),
        clock=FakeClock(),
        password_hasher=FastPasswordHasher(),
    )
    try:
        assert settings.app.db_path.is_file()
        assert read_schema_version(settings.app.db_path) == EXPECTED_SCHEMA_VERSION
        assert verify_schema_version(settings.app.db_path) == EXPECTED_SCHEMA_VERSION
        admin = components.repos.admin_user.get()
        assert admin is not None
        assert admin.id == 1
        assert admin.username == "admin"
        assert admin.must_change_password is True
        assert components.password_hasher.verify(admin.password_hash, DEFAULT_ADMIN_PASSWORD)
        assert not components.password_hasher.verify(admin.password_hash, "wrong")
    finally:
        components.shutdown()

    # 已存在管理员：再次启动忽略初始口令（即使配置未提供）
    config_path2 = write_config(
        base_web_config(tmp_path, admin_password=None), name="config2.yaml"
    )
    settings2 = load_config(config_path2)
    components2 = build_components(
        settings2,
        config_path=config_path2,
        inference=FakeInferenceClient(),
        clock=FakeClock(),
        password_hasher=FastPasswordHasher(),
    )
    try:
        admin2 = components2.repos.admin_user.get()
        assert admin2 is not None
        assert admin2.id == admin.id
        assert admin2.username == "admin"
        assert admin2.password_hash == admin.password_hash
        assert admin2.must_change_password is True
    finally:
        components2.shutdown()


def test_build_components_requires_initial_admin_password_on_first_start(
    tmp_path: Path, write_config
) -> None:
    config_path = write_config(base_web_config(tmp_path, admin_password=None))
    settings = load_config(config_path)
    with pytest.raises(StartupError) as excinfo:
        build_components(
            settings,
            config_path=config_path,
            inference=FakeInferenceClient(),
            clock=FakeClock(),
            password_hasher=FastPasswordHasher(),
        )
    message = str(excinfo.value)
    assert "admin.initial_password" in message
    assert "FACE_ACCESS__ADMIN__INITIAL_PASSWORD" in message
    # schema 已迁移，但未创建管理员
    assert read_schema_version(settings.app.db_path) == EXPECTED_SCHEMA_VERSION
    conn = sqlite3.connect(settings.app.db_path)
    try:
        count = conn.execute("SELECT COUNT(*) FROM admin_user").fetchone()[0]
    finally:
        conn.close()
    assert count == 0

    # initialize_admin=False 时不要求初始口令
    components = build_components(
        settings,
        config_path=config_path,
        inference=FakeInferenceClient(),
        clock=FakeClock(),
        password_hasher=FastPasswordHasher(),
        initialize_admin=False,
    )
    try:
        assert components.repos.admin_user.get() is None
    finally:
        components.shutdown()


def test_ensure_database_ready_rejects_schema_version_mismatch(
    tmp_path: Path, write_config
) -> None:
    config_path = write_config(base_web_config(tmp_path))
    settings = load_config(config_path)
    ensure_database_ready(settings.app.db_path, config_path=config_path)
    assert read_schema_version(settings.app.db_path) == EXPECTED_SCHEMA_VERSION

    with pytest.raises(MigrationError) as excinfo:
        ensure_database_ready(
            settings.app.db_path, config_path=config_path, expected_version="9999_unexpected"
        )
    assert "数据库 schema 版本校验失败" in str(excinfo.value)
    with pytest.raises(SchemaVersionError):
        verify_schema_version(settings.app.db_path, expected="9999_unexpected")


def test_ensure_database_ready_wraps_migration_failure(tmp_path: Path, write_config) -> None:
    config_path = write_config(base_web_config(tmp_path))
    settings = load_config(config_path)
    db_path = settings.app.db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)")
        conn.execute("INSERT INTO alembic_version (version_num) VALUES ('bogus_rev')")
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(MigrationError) as excinfo:
        ensure_database_ready(db_path, config_path=config_path)
    assert "数据库迁移失败" in str(excinfo.value)

    with pytest.raises(MigrationError):
        build_components(
            settings,
            config_path=config_path,
            inference=FakeInferenceClient(),
            clock=FakeClock(),
            password_hasher=FastPasswordHasher(),
        )


def test_web_main_startup_migrates_initializes_admin_and_runs_uvicorn(
    tmp_path: Path, write_config, monkeypatch
) -> None:
    config_path = write_config(base_web_config(tmp_path))
    captured: dict[str, Any] = {}

    def fake_uvicorn_run(app, **kwargs):
        captured["app"] = app
        captured["kwargs"] = kwargs
        with TestClient(app) as client:
            resp = client.get("/api/healthz")
            assert resp.status_code == 200
            assert resp.json() == {"status": "ok"}

    monkeypatch.setattr(web_main, "setup_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr("uvicorn.run", fake_uvicorn_run)

    assert web_main.main(["--config", str(config_path)]) == 0
    assert captured["kwargs"]["host"] == "0.0.0.0"
    assert captured["kwargs"]["port"] == 8000
    assert captured["kwargs"]["log_config"] is None
    assert captured["kwargs"]["access_log"] is False

    settings = load_config(config_path)
    assert read_schema_version(settings.app.db_path) == EXPECTED_SCHEMA_VERSION
    conn = sqlite3.connect(settings.app.db_path)
    try:
        row = conn.execute(
            "SELECT username, password_hash, must_change_password FROM admin_user"
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    assert row[0] == "admin"
    assert row[1].startswith("$argon2")
    assert row[2] == 1


def test_web_main_reports_startup_failures_without_traceback(
    tmp_path: Path, write_config, monkeypatch, capsys
) -> None:
    called = {"uvicorn": False}

    def fake_uvicorn_run(*args, **kwargs):
        called["uvicorn"] = True

    monkeypatch.setattr(web_main, "setup_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr("uvicorn.run", fake_uvicorn_run)

    # 缺少初始管理员密码
    missing_pw_path = write_config(
        base_web_config(tmp_path, admin_password=None), name="missing-password.yaml"
    )
    assert web_main.main(["--config", str(missing_pw_path)]) == 1
    stderr = capsys.readouterr().err
    assert "Web 服务启动失败" in stderr
    assert "admin.initial_password" in stderr
    assert "Traceback" not in stderr
    assert called["uvicorn"] is False

    # 配置非法
    invalid_path = write_config({"retention": {"events_days": 0}}, name="invalid.yaml")
    assert web_main.main(["--config", str(invalid_path)]) == 1
    stderr = capsys.readouterr().err
    assert "配置校验失败" in stderr
    assert "Traceback" not in stderr
    assert called["uvicorn"] is False

    # 配置文件不存在
    assert web_main.main(["--config", str(tmp_path / "nope.yaml")]) == 1
    stderr = capsys.readouterr().err
    assert "配置文件不存在" in stderr
    assert called["uvicorn"] is False


# ---------------------------------------------------------------------------
# 保留期调度器（lifespan）
# ---------------------------------------------------------------------------
def _events(records: list[logging.LogRecord], event: str) -> list[logging.LogRecord]:
    return [record for record in records if getattr(record, "event", None) == event]


def test_app_lifespan_starts_retention_scheduler_and_stops_cleanly(
    tmp_path: Path, write_config, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    delays: list[float] = []

    async def fake_scheduler_sleep(delay: float) -> None:
        delays.append(delay)
        raise asyncio.CancelledError

    web = create_web_client(
        tmp_path,
        write_config,
        start_lifespan_scheduler=True,
        scheduler_initial_delay_seconds=0.0,
        scheduler_sleep=fake_scheduler_sleep,
    )
    try:
        with TestClient(web.app) as client:
            assert client.get("/api/healthz").status_code == 200
            # 清理在线程池执行，不阻塞事件循环；轮询等待启动补偿任务完成
            deadline = time.monotonic() + 5
            while (
                web.components.retention_service.last_run_at is None
                and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            assert web.components.retention_service.last_run_at == BASE_UTC
        assert web.components.retention_service.last_summary is not None
        assert delays == [15 * 3600.0]  # 本地 12:00 → 次日 03:00
        assert web.components.scheduler.running is False

        started = _events(caplog.records, "web_started")
        assert len(started) == 1
        scheduled = _events(caplog.records, "retention_scheduled")
        assert len(scheduled) == 1
        record = scheduled[0]
        assert record.next_run == "2026-03-02T03:00:00+08:00"
        assert record.delay_seconds == 15 * 3600
    finally:
        web.close()


def test_app_lifespan_without_scheduler_does_not_run_retention(
    tmp_path: Path, write_config
) -> None:
    web = create_web_client(tmp_path, write_config)
    try:
        with TestClient(web.app):
            pass
        assert web.components.retention_service.last_run_at is None
        assert web.components.scheduler.running is False
    finally:
        web.close()


# ---------------------------------------------------------------------------
# 保留期清理端到端
# ---------------------------------------------------------------------------
def _set_mtime(path: Path, when: datetime) -> None:
    timestamp = when.timestamp()
    os.utime(path, (timestamp, timestamp))


def test_retention_end_to_end_cleans_snapshots_orphans_events_and_sessions(
    tmp_path: Path, write_config, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="face_access.retention")
    web = create_web_client(
        tmp_path,
        write_config,
        overrides={"retention": {"batch_size": 2}},
    )
    try:
        components = web.components
        media = components.media
        media_root = media.root  # type: ignore[attr-defined]
        old_mtime = BASE_UTC - timedelta(hours=48)
        now_mtime = BASE_UTC

        # 过期快照：3 个有文件 + 1 个文件缺失
        for index in range(1, 4):
            rel = f"snapshots/2026/01/s{index}.jpg"
            media.write_bytes(rel, b"jpeg-old")
            _insert_event(
                web, f"e-s{index}", datetime(2026, 1, 10, 4, tzinfo=UTC), snapshot_path=rel
            )
        _insert_event(
            web,
            "e-s-missing",
            datetime(2026, 1, 11, 4, tzinfo=UTC),
            snapshot_path="snapshots/missing.jpg",
        )
        # 超过事件保留期的旧事件（同样带过期快照文件）
        for index in range(1, 5):
            rel = f"snapshots/2025/11/old{index}.jpg"
            media.write_bytes(rel, b"jpeg-ancient")
            _insert_event(
                web, f"e-old{index}", datetime(2025, 11, 1, 4, tzinfo=UTC), snapshot_path=rel
            )
        # 近期事件：快照保留（e-new1 的文件 mtime 很旧，但被引用不得当孤儿删除）
        media.write_bytes("snapshots/2026/02/new1.jpg", b"jpeg-new1")
        _set_mtime(media_root / "snapshots/2026/02/new1.jpg", old_mtime)
        _insert_event(
            web,
            "e-new1",
            datetime(2026, 2, 15, 4, tzinfo=UTC),
            snapshot_path="snapshots/2026/02/new1.jpg",
        )
        media.write_bytes("snapshots/2026/02/new2.jpg", b"jpeg-new2")
        _set_mtime(media_root / "snapshots/2026/02/new2.jpg", now_mtime)
        _insert_event(
            web,
            "e-new2",
            datetime(2026, 2, 15, 4, tzinfo=UTC),
            snapshot_path="snapshots/2026/02/new2.jpg",
        )

        # 孤儿文件：旧的删除，新的保留；snapshots/ 之外的文件不归孤儿清理管
        media.write_bytes("snapshots/orphan-old.jpg", b"orphan-old")
        _set_mtime(media_root / "snapshots/orphan-old.jpg", old_mtime)
        media.write_bytes("snapshots/orphan-new.jpg", b"orphan-new")
        _set_mtime(media_root / "snapshots/orphan-new.jpg", now_mtime)
        media.write_bytes("faces/p1/t1.jpg", b"aligned-face")
        _set_mtime(media_root / "faces/p1/t1.jpg", old_mtime)

        # 会话：5 个已过期 + 1 个已撤销 + 1 个仍有效（批量大小 2 跨多批）
        admin = components.repos.admin_user.get()
        assert admin is not None
        sessions = components.repos.admin_session
        for index in range(5):
            sessions.create(
                session_id=f"sess-expired-{index}",
                admin_id=admin.id,
                created_at=BASE_UTC - timedelta(hours=40),
                expires_at=BASE_UTC - timedelta(hours=28),
            )
        sessions.create(
            session_id="sess-revoked",
            admin_id=admin.id,
            created_at=BASE_UTC - timedelta(hours=2),
            expires_at=BASE_UTC + timedelta(hours=10),
        )
        sessions.revoke("sess-revoked", BASE_UTC - timedelta(hours=1))
        sessions.create(
            session_id="sess-active",
            admin_id=admin.id,
            created_at=BASE_UTC - timedelta(hours=1),
            expires_at=BASE_UTC + timedelta(hours=11),
        )

        summary = asyncio.run(components.retention_service.run_once())

        assert summary.started_at == BASE_UTC
        assert summary.finished_at == BASE_UTC
        assert summary.duration_ms == 0
        assert summary.snapshots_expired == 8
        assert summary.orphan_files_deleted == 1
        assert summary.events_deleted == 4
        assert summary.sessions_deleted == 6
        assert summary.errors == 0

        events = components.repos.event
        for event_id in ("e-s1", "e-s2", "e-s3", "e-s-missing"):
            record = events.get(event_id)
            assert record is not None, event_id
            assert record.snapshot_status == "expired"
            assert record.snapshot_path is None
        for index in range(1, 5):
            assert events.get(f"e-old{index}") is None
            assert not media.exists(f"snapshots/2025/11/old{index}.jpg")
        for index in range(1, 4):
            assert not media.exists(f"snapshots/2026/01/s{index}.jpg")
        for event_id, rel in (
            ("e-new1", "snapshots/2026/02/new1.jpg"),
            ("e-new2", "snapshots/2026/02/new2.jpg"),
        ):
            record = events.get(event_id)
            assert record is not None
            assert record.snapshot_status == "stored"
            assert record.snapshot_path == rel
            assert media.exists(rel)
        assert not media.exists("snapshots/orphan-old.jpg")
        assert media.exists("snapshots/orphan-new.jpg")
        assert media.exists("faces/p1/t1.jpg")

        for index in range(5):
            assert sessions.get(f"sess-expired-{index}") is None
        assert sessions.get("sess-revoked") is None
        assert sessions.get("sess-active") is not None

        assert components.retention_service.last_run_at == BASE_UTC
        assert components.retention_service.last_summary == {
            "started_at": "2026-03-01T04:00:00+00:00",
            "finished_at": "2026-03-01T04:00:00+00:00",
            "duration_ms": 0,
            "snapshots_expired": 8,
            "orphan_files_deleted": 1,
            "events_deleted": 4,
            "sessions_deleted": 6,
            "errors": 0,
        }

        assert len(_events(caplog.records, "retention_started")) == 1
        finished = _events(caplog.records, "retention_run_finished")
        assert len(finished) == 1
        record = finished[0]
        assert record.snapshots_expired == 8
        assert record.orphan_files_deleted == 1
        assert record.events_deleted == 4
        assert record.sessions_deleted == 6
        assert record.errors == 0
        assert record.duration_ms == 0
        rendered = "\n".join(str(rec.__dict__) for rec in caplog.records)
        assert "password" not in rendered.lower()
        assert "token" not in rendered.lower()
    finally:
        web.close()


def test_retention_stage_failure_is_isolated_and_retried_next_run(
    tmp_path: Path, write_config, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="face_access.retention")
    web = create_web_client(
        tmp_path,
        write_config,
        overrides={"retention": {"batch_size": 2}},
    )
    try:
        components = web.components
        media = components.media
        media_root = media.root  # type: ignore[attr-defined]
        old_mtime = BASE_UTC - timedelta(hours=48)

        media.write_bytes("snapshots/2026/01/s1.jpg", b"jpeg-old")
        media.write_bytes("snapshots/orphan-old.jpg", b"orphan-old")
        _set_mtime(media_root / "snapshots/orphan-old.jpg", old_mtime)
        _insert_event(
            web,
            "e-s1",
            datetime(2026, 1, 10, 4, tzinfo=UTC),
            snapshot_path="snapshots/2026/01/s1.jpg",
        )
        # 旧事件（快照文件本就缺失）→ 阶段 1 仍标记 expired，阶段 3 因故障暂未删除
        _insert_event(
            web,
            "e-old",
            datetime(2025, 11, 1, 4, tzinfo=UTC),
            snapshot_path="snapshots/2025/11/old.jpg",
        )
        admin = components.repos.admin_user.get()
        assert admin is not None
        sessions = components.repos.admin_session
        sessions.create(
            session_id="sess-expired",
            admin_id=admin.id,
            created_at=BASE_UTC - timedelta(hours=40),
            expires_at=BASE_UTC - timedelta(hours=28),
        )

        event_repo = components.repos.event
        original_delete_before = event_repo.delete_before

        def broken_delete_before(*args: Any, **kwargs: Any) -> int:
            raise RuntimeError("event delete failure")

        event_repo.delete_before = broken_delete_before  # type: ignore[method-assign]
        try:
            first = asyncio.run(components.retention_service.run_once())
        finally:
            event_repo.delete_before = original_delete_before  # type: ignore[method-assign]

        assert first.errors == 1
        assert first.snapshots_expired == 2
        assert first.orphan_files_deleted == 1
        assert first.events_deleted == 0
        assert first.sessions_deleted == 1
        assert event_repo.get("e-old") is not None  # 留待下次运行
        assert event_repo.get("e-s1") is not None
        record = event_repo.get("e-s1")
        assert record is not None and record.snapshot_status == "expired"
        assert not media.exists("snapshots/orphan-old.jpg")
        assert sessions.get("sess-expired") is None

        failed = _events(caplog.records, "retention_stage_failed")
        assert len(failed) == 1
        assert failed[0].stage == "expired_events"
        assert failed[0].error_type == "RuntimeError"

        second = asyncio.run(components.retention_service.run_once())
        assert second.errors == 0
        assert second.snapshots_expired == 0
        assert second.events_deleted == 1
        assert event_repo.get("e-old") is None
        assert event_repo.get("e-s1") is not None
        assert len(_events(caplog.records, "retention_stage_failed")) == 1
    finally:
        web.close()


def test_retention_policy_cutoffs_are_respected(
    tmp_path: Path, write_config, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="face_access.retention")
    web = create_web_client(
        tmp_path,
        write_config,
        overrides={
            "retention": {
                "events_days": 10,
                "snapshots_days": 2,
                "orphan_grace_hours": 1,
                "batch_size": 500,
            }
        },
    )
    try:
        components: AppComponents = web.components
        media: MediaStore = components.media
        # 时间边界（now = 2026-03-01T04:00Z）：
        # 快照截止 2026-02-27T04:00Z；事件截止 2026-02-19T04:00Z；孤儿截止 2026-03-01T03:00Z
        media.write_bytes("snapshots/before.jpg", b"a")
        media.write_bytes("snapshots/at-cutoff.jpg", b"b")
        media.write_bytes("snapshots/orphan-old.jpg", b"c")
        media.write_bytes("snapshots/orphan-new.jpg", b"d")
        root = media.root  # type: ignore[attr-defined]
        _set_mtime(root / "snapshots/before.jpg", BASE_UTC - timedelta(hours=2))
        _set_mtime(root / "snapshots/at-cutoff.jpg", BASE_UTC - timedelta(minutes=30))
        _set_mtime(root / "snapshots/orphan-old.jpg", BASE_UTC - timedelta(hours=1, seconds=1))
        _set_mtime(root / "snapshots/orphan-new.jpg", BASE_UTC - timedelta(minutes=30))
        _insert_event(
            web,
            "e-before-snapshot-cutoff",
            datetime(2026, 2, 27, 3, 59, 59, tzinfo=UTC),
            snapshot_path="snapshots/before.jpg",
        )
        _insert_event(
            web,
            "e-at-snapshot-cutoff",
            datetime(2026, 2, 27, 4, 0, 0, tzinfo=UTC),
            snapshot_path="snapshots/at-cutoff.jpg",
        )
        _insert_event(
            web,
            "e-expired-at-events-cutoff",
            datetime(2026, 2, 19, 3, 59, 59, tzinfo=UTC),
        )
        _insert_event(
            web,
            "e-keep-at-events-cutoff",
            datetime(2026, 2, 19, 4, 0, 0, tzinfo=UTC),
        )

        summary = asyncio.run(components.retention_service.run_once())
        assert summary.snapshots_expired == 1
        assert summary.orphan_files_deleted == 1
        assert summary.events_deleted == 1
        assert summary.errors == 0

        events = components.repos.event
        expired = events.get("e-before-snapshot-cutoff")
        assert expired is not None
        assert expired.snapshot_status == "expired"
        assert expired.snapshot_path is None
        assert not media.exists("snapshots/before.jpg")
        kept = events.get("e-at-snapshot-cutoff")
        assert kept is not None
        assert kept.snapshot_status == "stored"
        assert kept.snapshot_path == "snapshots/at-cutoff.jpg"
        assert media.exists("snapshots/at-cutoff.jpg")
        assert events.get("e-expired-at-events-cutoff") is None
        assert events.get("e-keep-at-events-cutoff") is not None
        assert not media.exists("snapshots/orphan-old.jpg")
        assert media.exists("snapshots/orphan-new.jpg")
    finally:
        web.close()
