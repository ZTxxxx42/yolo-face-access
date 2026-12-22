"""Web 认证集成测试：登录、Cookie 会话、强制改密、登录限流、登出、同源与格式校验。"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from web_helpers import (
    DEFAULT_ADMIN_PASSWORD,
    NEW_ADMIN_PASSWORD,
    ORIGIN,
    ORIGIN_HEADERS,
    WebTestApp,
    change_password,
    create_web_client,
    login,
)

from face_access.application.services.auth_service import hash_session_token


@pytest.fixture
def web(tmp_path: Path, write_config) -> WebTestApp:
    app = create_web_client(tmp_path, write_config)
    try:
        yield app
    finally:
        app.close()


def _assert_error_envelope(resp, *, status: int, code: str) -> dict:
    assert resp.status_code == status, resp.text
    payload = resp.json()
    assert set(payload) == {"error"}
    error = payload["error"]
    assert error["code"] == code
    assert isinstance(error["message"], str) and error["message"]
    assert error["request_id"]
    assert resp.headers["X-Request-Id"] == error["request_id"]
    return error


def test_healthz_no_auth_and_security_headers(web: WebTestApp) -> None:
    resp = web.client.get("/api/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
    assert resp.headers["X-Request-Id"]
    assert resp.headers["X-Frame-Options"] == "DENY"
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["Referrer-Policy"] == "same-origin"
    csp = resp.headers["Content-Security-Policy"]
    assert "default-src 'self'" in csp
    assert "img-src 'self' data: blob:" in csp
    assert "style-src 'self' 'unsafe-inline'" in csp


def test_protected_endpoint_requires_auth(web: WebTestApp) -> None:
    resp = web.client.get("/api/auth/me")
    error = _assert_error_envelope(resp, status=401, code="unauthenticated")
    assert error["message"] == "未登录或会话已失效"

    web.client.cookies.set("fa_session", "not-a-real-token")
    resp = web.client.get("/api/persons")
    _assert_error_envelope(resp, status=401, code="unauthenticated")


def test_login_wrong_credentials_uniform_error(web: WebTestApp) -> None:
    wrong_password = login(web.client, "definitely-wrong")
    wrong_user = login(web.client, DEFAULT_ADMIN_PASSWORD, username="nobody")
    e1 = _assert_error_envelope(wrong_password, status=401, code="invalid_credentials")
    e2 = _assert_error_envelope(wrong_user, status=401, code="invalid_credentials")
    assert e1["message"] == e2["message"] == "用户名或口令错误"
    assert "fa_session" not in wrong_password.cookies


def test_login_success_sets_cookie_and_stores_only_token_hash(web: WebTestApp) -> None:
    resp = login(web.client)
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"username": "admin", "must_change_password": True}

    set_cookie = resp.headers["set-cookie"]
    lowered = set_cookie.lower()
    assert "fa_session=" in set_cookie
    assert "httponly" in lowered
    assert "samesite=lax" in lowered
    assert "path=/" in lowered
    assert "secure" not in lowered  # 默认 secure=false（本地 HTTP）

    token = resp.cookies.get("fa_session") or web.client.cookies.get("fa_session")
    assert token
    assert len(token) >= 32
    session_id = hash_session_token(token)
    stored = web.components.repos.admin_session.get(session_id)
    assert stored is not None
    assert stored.id == session_id
    assert stored.id != token
    assert web.components.repos.admin_session.get(token) is None

    # 会话记录 TTL 与 last_seen 初始化（数据库存储 naive UTC，见 repository.py:82）
    assert stored.last_seen_at == web.clock.now().replace(tzinfo=None)
    assert stored.expires_at > stored.created_at


def test_secure_cookie_flag_follows_config(tmp_path: Path, write_config) -> None:
    web = create_web_client(
        tmp_path, write_config, overrides={"web": {"session": {"secure": True}}}
    )
    try:
        resp = login(web.client)
        assert resp.status_code == 200
        assert "secure" in resp.headers["set-cookie"].lower()
    finally:
        web.close()


def test_must_change_password_blocks_api_until_password_changed(web: WebTestApp) -> None:
    assert login(web.client).status_code == 200

    me = web.client.get("/api/auth/me")
    assert me.status_code == 200
    assert me.json()["username"] == "admin"
    assert me.json()["must_change_password"] is True
    assert me.json()["last_login_at"]

    blocked = web.client.get("/api/persons")
    _assert_error_envelope(blocked, status=403, code="password_change_required")

    # 旧口令错误
    resp = change_password(web.client, "wrong-old", NEW_ADMIN_PASSWORD)
    _assert_error_envelope(resp, status=422, code="invalid_old_password")

    # 新口令太短
    resp = change_password(web.client, DEFAULT_ADMIN_PASSWORD, "short")
    error = _assert_error_envelope(resp, status=422, code="password_too_short")
    assert "new_password" in error["details"]["fields"]
    assert error["details"]["min_length"] == 10

    # 新旧相同
    resp = change_password(web.client, DEFAULT_ADMIN_PASSWORD, DEFAULT_ADMIN_PASSWORD)
    _assert_error_envelope(resp, status=422, code="password_unchanged")

    # 成功改密
    resp = change_password(web.client, DEFAULT_ADMIN_PASSWORD, NEW_ADMIN_PASSWORD)
    assert resp.status_code == 204
    assert resp.content == b""

    me = web.client.get("/api/auth/me")
    assert me.status_code == 200
    assert me.json()["must_change_password"] is False

    persons = web.client.get("/api/persons")
    assert persons.status_code == 200
    assert persons.json()["total"] == 0

    # 旧口令不再可登录，新口令可登录
    _assert_error_envelope(
        login(web.client, DEFAULT_ADMIN_PASSWORD), status=401, code="invalid_credentials"
    )
    assert login(web.client, NEW_ADMIN_PASSWORD).status_code == 200


def test_change_password_revokes_other_sessions_and_keeps_current(web: WebTestApp) -> None:
    other = TestClient(web.app)
    try:
        assert login(web.client).status_code == 200
        assert login(other).status_code == 200
        assert other.get("/api/auth/me").status_code == 200

        resp = change_password(web.client, DEFAULT_ADMIN_PASSWORD, NEW_ADMIN_PASSWORD)
        assert resp.status_code == 204

        # 当前会话保留
        assert web.client.get("/api/auth/me").status_code == 200
        # 其他会话被撤销
        _assert_error_envelope(
            other.get("/api/auth/me"), status=401, code="unauthenticated"
        )
    finally:
        other.close()


def test_login_lockout_after_repeated_failures(web: WebTestApp) -> None:
    for _ in range(4):
        resp = login(web.client, "wrong-password")
        _assert_error_envelope(resp, status=401, code="invalid_credentials")

    # 第 5 次失败当次即触发锁定
    resp = login(web.client, "wrong-password")
    error = _assert_error_envelope(resp, status=429, code="too_many_login_attempts")
    assert resp.headers["Retry-After"] == "60"
    assert error["details"]["retry_after_seconds"] == 60

    # 锁定期内即使口令正确也拒绝
    resp = login(web.client, DEFAULT_ADMIN_PASSWORD)
    _assert_error_envelope(resp, status=429, code="too_many_login_attempts")

    # 不同用户名（同 IP）独立计数，不受 admin 锁定影响
    resp = login(web.client, "anything", username="someone-else")
    _assert_error_envelope(resp, status=401, code="invalid_credentials")

    # 剩余 10.2 秒 → Retry-After 向上取整为 11
    web.clock.advance(49.8)
    resp = login(web.client, DEFAULT_ADMIN_PASSWORD)
    error = _assert_error_envelope(resp, status=429, code="too_many_login_attempts")
    assert resp.headers["Retry-After"] == "11"
    assert error["details"]["retry_after_seconds"] == 11

    # 锁定期结束后可正常登录，失败计数重置
    web.clock.advance(10.2)
    resp = login(web.client, DEFAULT_ADMIN_PASSWORD)
    assert resp.status_code == 200
    assert login(web.client, "wrong-password").status_code == 401


def test_login_audit_logs_do_not_contain_password_or_token(
    web: WebTestApp, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    resp = login(web.client, "wrong-password-xyz")
    assert resp.status_code == 401
    assert any(
        getattr(record, "event", None) == "login_failed" for record in caplog.records
    )

    caplog.clear()
    resp = login(web.client)
    assert resp.status_code == 200
    token = resp.cookies.get("fa_session")
    assert token
    events = [getattr(record, "event", None) for record in caplog.records]
    assert "login_succeeded" in events
    rendered = "\n".join(str(record.__dict__) for record in caplog.records)
    assert DEFAULT_ADMIN_PASSWORD not in rendered
    assert "wrong-password-xyz" not in rendered
    assert token not in rendered


def test_session_ttl_idle_timeout_and_sliding_last_seen(web: WebTestApp) -> None:
    assert login(web.client).status_code == 200

    # 空闲 100 分钟：仍在 120 分钟空闲超时内，访问后刷新 last_seen
    web.clock.advance(100 * 60)
    assert web.client.get("/api/auth/me").status_code == 200
    last_seen = web.components.repos.admin_session.get(
        hash_session_token(web.client.cookies.get("fa_session"))
    ).last_seen_at
    assert last_seen == web.clock.now().replace(tzinfo=None)

    # 再空闲 100 分钟：滑动续期仍有效
    web.clock.advance(100 * 60)
    assert web.client.get("/api/auth/me").status_code == 200

    # 空闲超过 120 分钟：会话失效
    web.clock.advance(121 * 60)
    _assert_error_envelope(web.client.get("/api/auth/me"), status=401, code="unauthenticated")


def test_session_absolute_ttl_expires(web: WebTestApp) -> None:
    assert login(web.client).status_code == 200
    # 每隔 1 小时访问一次保持活跃，但超过 12 小时绝对 TTL 后失效
    for _ in range(12):
        web.clock.advance(60 * 60)
        resp = web.client.get("/api/auth/me")
        if resp.status_code == 401:
            break
    else:
        resp = None
    if resp is None or resp.status_code == 200:
        web.clock.advance(60 * 60 + 1)
        resp = web.client.get("/api/auth/me")
    _assert_error_envelope(resp, status=401, code="unauthenticated")


def test_logout_revokes_session_and_clears_cookie(web: WebTestApp) -> None:
    resp = login(web.client)
    token = resp.cookies.get("fa_session") or web.client.cookies.get("fa_session")
    assert token

    logout = web.client.post("/api/auth/logout", headers=ORIGIN_HEADERS)
    assert logout.status_code == 204
    set_cookie = logout.headers.get("set-cookie", "")
    assert "fa_session=" in set_cookie
    assert "Max-Age=0" in set_cookie or "max-age=0" in set_cookie.lower()

    stored = web.components.repos.admin_session.get(hash_session_token(token))
    assert stored is not None and stored.revoked_at is not None

    # 已撤销的令牌即使重新携带也不可用
    fresh = TestClient(web.app)
    try:
        fresh.cookies.set("fa_session", token)
        resp = fresh.get("/api/auth/me")
        _assert_error_envelope(resp, status=401, code="unauthenticated")
    finally:
        fresh.close()


def test_login_request_format_and_validation_errors(web: WebTestApp) -> None:
    # 字段缺失
    resp = web.client.post("/api/auth/login", json={"username": "admin"}, headers=ORIGIN_HEADERS)
    error = _assert_error_envelope(resp, status=422, code="validation_error")
    assert "password" in error["details"]["fields"]

    # 非法 JSON
    resp = web.client.post(
        "/api/auth/login",
        content=b"{not-json",
        headers={"Origin": ORIGIN, "Content-Type": "application/json"},
    )
    _assert_error_envelope(resp, status=400, code="invalid_json")

    # 变更请求缺少同源头
    resp = web.client.post("/api/auth/login", json={"username": "admin", "password": "x"})
    _assert_error_envelope(resp, status=403, code="origin_check_failed")

    # 跨源 Origin
    resp = web.client.post(
        "/api/auth/login",
        json={"username": "admin", "password": "x"},
        headers={"Origin": "http://evil.example"},
    )
    _assert_error_envelope(resp, status=403, code="origin_check_failed")

    # Content-Type 非 JSON / multipart
    resp = web.client.post(
        "/api/auth/login",
        content=b"username=admin&password=x",
        headers={"Origin": ORIGIN, "Content-Type": "application/x-www-form-urlencoded"},
    )
    _assert_error_envelope(resp, status=403, code="unsupported_content_type")

    # Referer 同源可通过（无 Origin）
    resp = web.client.post(
        "/api/auth/login",
        json={"username": "admin", "password": DEFAULT_ADMIN_PASSWORD},
        headers={"Referer": f"{ORIGIN}/login"},
    )
    assert resp.status_code == 200
