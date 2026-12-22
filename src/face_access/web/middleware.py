"""原生 ASGI 安全中间件。

- 为每个请求生成 ``request_id``，所有响应附加 ``X-Request-Id`` 与安全响应头；
- 对 ``/api`` 下的变更请求（POST/PATCH/PUT/DELETE）做同源校验（Origin/Referer vs Host）
  与 Content-Type 校验（仅 JSON 或 multipart/form-data），不通过返回 403 错误信封；
- 记录访问日志（method、path、status、duration_ms、request_id、client_ip），
  不记录查询串、请求体、Cookie、密码或 token；
- 使用原生 ASGI 中间件，不缓冲响应体，兼容 MJPEG 流式预览。
"""

from __future__ import annotations

import logging
import time
import uuid
from urllib.parse import urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from face_access.infrastructure.logging_setup import log_event
from face_access.web.errors import error_json_response
from face_access.web.multipart import parse_content_type

_logger = logging.getLogger("face_access.web")

CSP_POLICY = "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'"
_MUTATING_METHODS = frozenset({"POST", "PATCH", "PUT", "DELETE"})
_ALLOWED_CONTENT_TYPES = frozenset({"application/json", "multipart/form-data"})


def _normalize_host(value: str) -> str:
    host = value.strip().lower()
    if host.endswith(":80"):
        host = host[:-3]
    elif host.endswith(":443"):
        host = host[:-4]
    return host


def _hosts_match(origin_netloc: str, host_header: str) -> bool:
    return _normalize_host(origin_netloc) == _normalize_host(host_header)


def check_same_origin(headers: Headers) -> str | None:
    """校验变更请求同源；通过返回 ``None``，否则返回中文错误说明。"""
    host = headers.get("host")
    if not host:
        return "缺少 Host 请求头，无法校验同源"
    origin = headers.get("origin")
    if origin is not None:
        text = origin.strip()
        if text.lower() == "null":
            return "不允许的来源（Origin: null）"
        parsed = urlsplit(text)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return "Origin 请求头格式非法"
        if not _hosts_match(parsed.netloc, host):
            return "请求来源与站点不同源"
        return None
    referer = headers.get("referer")
    if referer is not None:
        parsed = urlsplit(referer.strip())
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return "Referer 请求头格式非法"
        if not _hosts_match(parsed.netloc, host):
            return "请求来源与站点不同源"
        return None
    return "缺少 Origin 或 Referer 请求头，无法校验同源"


def check_content_type(headers: Headers) -> str | None:
    """校验变更请求的 Content-Type；通过返回 ``None``，否则返回中文错误说明。"""
    content_type = headers.get("content-type")
    declared_length = headers.get("content-length")
    has_body = False
    if declared_length is not None:
        try:
            has_body = int(declared_length.strip()) > 0
        except ValueError:
            has_body = False
    if headers.get("transfer-encoding"):
        has_body = True
    if content_type is None or content_type.strip() == "":
        if has_body:
            return "带请求体的变更请求必须使用 application/json 或 multipart/form-data"
        return None
    media_type, _ = parse_content_type(content_type)
    if media_type not in _ALLOWED_CONTENT_TYPES:
        return "变更请求的 Content-Type 必须为 application/json 或 multipart/form-data"
    return None


class WebSecurityMiddleware:
    """请求 ID、安全响应头、访问日志与同源/Content-Type 校验。"""

    def __init__(self, app: ASGIApp, *, logger: logging.Logger | None = None) -> None:
        self.app = app
        self._logger = logger or _logger

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        started = time.perf_counter()
        method = str(scope.get("method", "GET"))
        path = str(scope.get("path", "/"))
        status_holder = {"status": 0}

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                status_holder["status"] = int(message["status"])
                response_headers = MutableHeaders(scope=message)
                response_headers["X-Request-Id"] = request_id
                response_headers["X-Frame-Options"] = "DENY"
                response_headers["X-Content-Type-Options"] = "nosniff"
                response_headers["Referrer-Policy"] = "same-origin"
                response_headers["Content-Security-Policy"] = CSP_POLICY
            await send(message)

        try:
            early = self._precheck(scope, method, path, request_id)
            if early is not None:
                await early(scope, receive, send_with_headers)
            else:
                await self.app(scope, receive, send_with_headers)
        finally:
            duration_ms = int((time.perf_counter() - started) * 1000)
            client = scope.get("client")
            client_ip = str(client[0]) if client else "unknown"
            log_event(
                self._logger,
                logging.INFO,
                "http_request",
                "HTTP 请求完成",
                method=method,
                path=path,
                status=status_holder["status"] or 500,
                duration_ms=duration_ms,
                request_id=request_id,
                client_ip=client_ip,
            )

    def _precheck(
        self,
        scope: Scope,
        method: str,
        path: str,
        request_id: str,
    ) -> Response | None:
        if method not in _MUTATING_METHODS:
            return None
        if not (path == "/api" or path.startswith("/api/")):
            return None
        request = Request(scope)
        origin_error = check_same_origin(request.headers)
        if origin_error is not None:
            return error_json_response(
                code="origin_check_failed",
                message=origin_error,
                request_id=request_id,
                status_code=403,
            )
        content_type_error = check_content_type(request.headers)
        if content_type_error is not None:
            return error_json_response(
                code="unsupported_content_type",
                message=content_type_error,
                request_id=request_id,
                status_code=403,
            )
        return None


__all__ = [
    "CSP_POLICY",
    "WebSecurityMiddleware",
    "check_content_type",
    "check_same_origin",
]
