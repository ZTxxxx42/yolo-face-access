"""安全中间件、同源与 Content-Type 校验单元测试。"""

from __future__ import annotations

import asyncio
import json
import logging

import pytest
from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse

from face_access.web.middleware import (
    CSP_POLICY,
    WebSecurityMiddleware,
    check_content_type,
    check_same_origin,
)


def _headers(**values: str) -> Headers:
    return Headers({key.replace("_", "-"): value for key, value in values.items()})


# -- check_same_origin ---------------------------------------------------


def test_same_origin_accepts_matching_origin() -> None:
    assert (
        check_same_origin(_headers(host="example.com:8000", origin="http://example.com:8000"))
        is None
    )
    assert (
        check_same_origin(
            _headers(host="EXAMPLE.com:8000", origin="https://example.com:8000")
        )
        is None
    )
    assert check_same_origin(_headers(host="example.com:80", origin="http://example.com")) is None
    assert (
        check_same_origin(_headers(host="example.com:443", origin="https://example.com")) is None
    )


def test_same_origin_rejects_missing_host_or_cross_origin() -> None:
    assert "缺少 Host" in (check_same_origin(_headers(origin="http://a")) or "")
    assert "不同源" in (
        check_same_origin(_headers(host="a.com", origin="http://b.com")) or ""
    )
    assert "不同源" in (
        check_same_origin(_headers(host="a.com:8000", origin="http://a.com:9000")) or ""
    )


@pytest.mark.parametrize(
    ("origin", "expected"),
    [
        ("null", "不允许的来源（Origin: null）"),
        ("NULL", "不允许的来源（Origin: null）"),
        ("ftp://a.com", "Origin 请求头格式非法"),
        ("not a url", "Origin 请求头格式非法"),
        ("/relative", "Origin 请求头格式非法"),
    ],
)
def test_same_origin_rejects_bad_origin_values(origin: str, expected: str) -> None:
    assert check_same_origin(_headers(host="a.com", origin=origin)) == expected


def test_same_origin_falls_back_to_referer() -> None:
    assert (
        check_same_origin(
            _headers(host="a.com", referer="http://a.com/persons/1?x=1")
        )
        is None
    )
    assert "不同源" in (
        check_same_origin(_headers(host="a.com", referer="http://b.com/x")) or ""
    )
    assert check_same_origin(
        _headers(host="a.com", referer="javascript:alert(1)")
    ) == "Referer 请求头格式非法"


def test_same_origin_requires_origin_or_referer() -> None:
    assert (
        check_same_origin(_headers(host="a.com"))
        == "缺少 Origin 或 Referer 请求头，无法校验同源"
    )


def test_same_origin_prefers_origin_over_referer() -> None:
    result = check_same_origin(
        _headers(host="a.com", origin="http://b.com", referer="http://a.com/x")
    )
    assert result == "请求来源与站点不同源"


# -- check_content_type --------------------------------------------------


def test_content_type_allows_json_and_multipart() -> None:
    assert check_content_type(_headers()) is None
    assert check_content_type(_headers(content_type="application/json")) is None
    assert check_content_type(_headers(content_type="Application/JSON; charset=utf-8")) is None
    assert (
        check_content_type(_headers(content_type="multipart/form-data; boundary=abc")) is None
    )


def test_content_type_rejects_other_types() -> None:
    assert "必须为 application/json 或 multipart/form-data" in (
        check_content_type(_headers(content_type="text/plain")) or ""
    )
    assert (
        check_content_type(_headers(content_type="application/x-www-form-urlencoded"))
        is not None
    )


def test_content_type_missing_header_depends_on_body_presence() -> None:
    assert check_content_type(_headers(content_length="0")) is None
    assert check_content_type(_headers(content_length="not-a-number")) is None
    assert check_content_type(_headers(content_type="   ")) is None
    assert "带请求体" in (
        check_content_type(_headers(content_length="10")) or ""
    )
    assert "带请求体" in (
        check_content_type(_headers(transfer_encoding="chunked")) or ""
    )
    assert "带请求体" in (
        check_content_type(_headers(content_type="", content_length="5")) or ""
    )


# -- WebSecurityMiddleware -----------------------------------------------


def _run_asgi(
    app: object,
    *,
    method: str = "GET",
    path: str = "/api/healthz",
    headers: list[tuple[bytes, bytes]] | None = None,
    client: tuple[str, int] = ("127.0.0.1", 12345),
) -> list[dict]:
    messages: list[dict] = []
    sent_headers = list(headers or [])

    async def receive() -> dict:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict) -> None:
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": sent_headers,
        "client": client,
        "server": ("testserver", 80),
    }
    asyncio.run(app(scope, receive, send))  # type: ignore[operator]
    return messages


def _ok_app() -> object:
    async def inner(scope: dict, receive: object, send: object) -> None:
        response = PlainTextResponse("ok")
        await response(scope, receive, send)  # type: ignore[arg-type]

    return WebSecurityMiddleware(inner)


def _response_headers(messages: list[dict]) -> dict[str, str]:
    start = next(m for m in messages if m["type"] == "http.response.start")
    return {k.decode().lower(): v.decode() for k, v in start["headers"]}


def _response_body(messages: list[dict]) -> bytes:
    return b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")


def test_middleware_adds_request_id_and_security_headers() -> None:
    messages = _run_asgi(_ok_app())
    headers = _response_headers(messages)
    assert len(headers["x-request-id"]) == 32
    assert headers["x-frame-options"] == "DENY"
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["referrer-policy"] == "same-origin"
    assert headers["content-security-policy"] == CSP_POLICY
    assert "default-src 'self'" in CSP_POLICY
    assert _response_body(messages) == b"ok"


def test_middleware_blocks_cross_origin_mutation_with_error_envelope() -> None:
    messages = _run_asgi(
        _ok_app(),
        method="POST",
        path="/api/persons",
        headers=[(b"host", b"testserver"), (b"content-type", b"application/json")],
    )
    start = next(m for m in messages if m["type"] == "http.response.start")
    assert start["status"] == 403
    headers = _response_headers(messages)
    body = json.loads(_response_body(messages))
    assert body["error"]["code"] == "origin_check_failed"
    assert body["error"]["request_id"] == headers["x-request-id"]
    assert "缺少 Origin 或 Referer" in body["error"]["message"]


def test_middleware_blocks_unsupported_content_type() -> None:
    messages = _run_asgi(
        _ok_app(),
        method="PATCH",
        path="/api/persons/p1",
        headers=[
            (b"host", b"testserver"),
            (b"origin", b"http://testserver"),
            (b"content-type", b"text/plain"),
            (b"content-length", b"2"),
        ],
    )
    start = next(m for m in messages if m["type"] == "http.response.start")
    assert start["status"] == 403
    body = json.loads(_response_body(messages))
    assert body["error"]["code"] == "unsupported_content_type"
    assert "application/json" in body["error"]["message"]


def test_middleware_allows_same_origin_json_mutation_and_list_bodyless_delete() -> None:
    for method, body_headers in [
        ("POST", [(b"content-type", b"application/json"), (b"content-length", b"2")]),
        ("DELETE", []),
    ]:
        messages = _run_asgi(
            _ok_app(),
            method=method,
            path="/api/persons/p1",
            headers=[(b"host", b"testserver"), (b"origin", b"http://testserver"), *body_headers],
        )
        assert _response_headers(messages)["x-frame-options"] == "DENY"
        assert _response_body(messages) == b"ok"


def test_middleware_does_not_precheck_get_or_non_api_paths() -> None:
    get_messages = _run_asgi(_ok_app(), method="GET", path="/api/persons")
    assert _response_body(get_messages) == b"ok"
    # 非 /api 变更请求不触发同源/Content-Type 校验（静态路由只允许 GET，另由路由处理）
    other = _run_asgi(
        _ok_app(),
        method="POST",
        path="/not-api",
        headers=[(b"host", b"testserver")],
    )
    assert _response_body(other) == b"ok"
    api_root = _run_asgi(
        _ok_app(),
        method="POST",
        path="/api",
        headers=[(b"host", b"testserver")],
    )
    assert json.loads(_response_body(api_root))["error"]["code"] == "origin_check_failed"


def test_middleware_logs_http_request_without_sensitive_headers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="face_access.web")
    _run_asgi(
        _ok_app(),
        method="POST",
        path="/api/auth/login",
        headers=[
            (b"host", b"testserver"),
            (b"origin", b"http://testserver"),
            (b"content-type", b"application/json"),
            (b"cookie", b"fa_session=secret-token"),
        ],
    )
    records = [
        r for r in caplog.records
        if r.name == "face_access.web" and getattr(r, "event", None) == "http_request"
    ]
    assert len(records) == 1
    record = records[0]
    assert record.method == "POST"
    assert record.path == "/api/auth/login"
    assert record.status == 200
    assert record.client_ip == "127.0.0.1"
    assert len(record.request_id) == 32
    assert "secret-token" not in caplog.text
    assert "fa_session" not in caplog.text


def test_middleware_passes_through_non_http_scope() -> None:
    seen: list[str] = []

    async def inner(scope: dict, receive: object, send: object) -> None:
        seen.append(scope["type"])

    middleware = WebSecurityMiddleware(inner)  # type: ignore[arg-type]
    asyncio.run(middleware({"type": "lifespan"}, None, None))  # type: ignore[arg-type]
    assert seen == ["lifespan"]
