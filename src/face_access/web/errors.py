"""Web 层错误映射：应用异常 → HTTP 状态码 + 统一错误信封（DESIGN 6.1）。

错误信封：``{"error": {"code", "message", "details"?, "request_id"}}``。
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response

from face_access.application.services.errors import (
    AppError,
    MethodNotAllowedAppError,
    RateLimitedError,
)

_logger = logging.getLogger("face_access.web")

#: 应用层错误码 → HTTP 状态码（未登记的错误码默认 500）
ERROR_STATUS_CODES: dict[str, int] = {
    # 400
    "bad_request": 400,
    "invalid_json": 400,
    "invalid_multipart": 400,
    # 401
    "unauthenticated": 401,
    "invalid_credentials": 401,
    # 403
    "password_change_required": 403,
    "origin_check_failed": 403,
    "unsupported_content_type": 403,
    # 404
    "not_found": 404,
    "snapshot_unavailable": 404,
    # 405
    "method_not_allowed": 405,
    # 409
    "person_no_conflict": 409,
    "template_limit_reached": 409,
    "retention_already_running": 409,
    # 413
    "payload_too_large": 413,
    "request_body_too_large": 413,
    "image_too_large": 413,
    # 415
    "unsupported_media_type": 415,
    # 422
    "validation_error": 422,
    "invalid_old_password": 422,
    "password_too_short": 422,
    "password_unchanged": 422,
    "invalid_image": 422,
    "no_face": 422,
    "multiple_faces": 422,
    "face_too_small": 422,
    "face_ratio_too_small": 422,
    "blurry": 422,
    "low_detection_score": 422,
    # 429
    "too_many_login_attempts": 429,
    # 503
    "inference_unavailable": 503,
    "camera_unavailable": 503,
    "static_unavailable": 503,
}

_HTTP_STATUS_CODES: dict[int, tuple[str, str]] = {
    400: ("bad_request", "请求格式错误"),
    401: ("unauthenticated", "未登录或会话已失效"),
    403: ("forbidden", "没有权限执行该操作"),
    404: ("not_found", "接口不存在"),
    405: ("method_not_allowed", "请求方法不被允许"),
    409: ("conflict", "资源冲突"),
    413: ("payload_too_large", "请求体超过大小上限"),
    415: ("unsupported_media_type", "不支持的媒体类型"),
    422: ("validation_error", "请求参数校验失败"),
    429: ("too_many_login_attempts", "请求过于频繁，请稍后再试"),
    503: ("service_unavailable", "服务暂不可用"),
}


#: Starlette/FastAPI 内置的英文默认 detail（统一替换为中文默认消息）
_STARLETTE_DEFAULT_DETAILS = frozenset(
    {
        "Not Found",
        "Method Not Allowed",
        "Bad Request",
        "Unauthorized",
        "Forbidden",
        "Conflict",
        "Unprocessable Entity",
        "Payload Too Large",
        "Unsupported Media Type",
        "Service Unavailable",
        "Internal Server Error",
    }
)


class RequestFormatError(AppError):
    """请求体/Content-Type 格式错误（400：``invalid_json`` / ``invalid_multipart``）。"""

    def __init__(self, message: str, *, code: str = "bad_request") -> None:
        super().__init__(message, code=code)


def status_for_code(code: str) -> int:
    """返回错误码对应的 HTTP 状态码（未知错误码按 500 处理）。"""
    return ERROR_STATUS_CODES.get(code, 500)


def get_request_id(request: Request) -> str:
    """读取中间件写入的请求 ID；缺失时生成临时值。"""
    state = request.scope.get("state")
    raw = state.get("request_id") if isinstance(state, dict) else None
    if isinstance(raw, str) and raw:
        return raw
    return uuid.uuid4().hex


def build_error_payload(
    code: str,
    message: str,
    *,
    request_id: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if details is not None:
        error["details"] = details
    error["request_id"] = request_id
    return {"error": error}


def error_json_response(
    *,
    code: str,
    message: str,
    request_id: str,
    details: dict[str, Any] | None = None,
    status_code: int | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """构造统一错误信封响应（始终携带 ``X-Request-Id``，含绕过中间件的 500）。"""
    final_headers = dict(headers) if headers else {}
    final_headers.setdefault("X-Request-Id", request_id)
    return JSONResponse(
        status_code=status_code if status_code is not None else status_for_code(code),
        content=build_error_payload(code, message, request_id=request_id, details=details),
        headers=final_headers,
    )


def register_exception_handlers(app: FastAPI) -> None:
    """注册统一异常处理器（AppError / HTTPException / 校验错误 / 未知异常）。"""

    @app.exception_handler(AppError)
    async def _handle_app_error(request: Request, exc: AppError) -> Response:
        headers: dict[str, str] | None = None
        if isinstance(exc, RateLimitedError):
            headers = {"Retry-After": str(exc.retry_after_seconds)}
        elif isinstance(exc, MethodNotAllowedAppError) and exc.allowed_methods:
            headers = {"Allow": ", ".join(exc.allowed_methods)}
        if status_for_code(exc.code) >= 500:
            _logger.error(
                "请求处理发生服务端错误",
                extra={
                    "event": "web_app_error",
                    "code": exc.code,
                    "request_id": get_request_id(request),
                    "path": request.url.path,
                },
            )
        return error_json_response(
            code=exc.code,
            message=exc.message,
            request_id=get_request_id(request),
            details=exc.details,
            headers=headers,
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(request: Request, exc: StarletteHTTPException) -> Response:
        status = int(exc.status_code)
        code, default_message = _HTTP_STATUS_CODES.get(
            status, ("http_error", f"HTTP 错误（{status}）")
        )
        detail = exc.detail
        if isinstance(detail, str) and detail and detail not in _STARLETTE_DEFAULT_DETAILS:
            message = detail
        else:
            message = default_message
        headers = dict(exc.headers) if exc.headers else None
        return error_json_response(
            code=code,
            message=message,
            request_id=get_request_id(request),
            status_code=status,
            headers=headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> Response:
        fields: dict[str, str] = {}
        for item in exc.errors():
            location = [
                str(part)
                for part in item.get("loc", ())
                if part not in ("body", "query", "path")
            ]
            key = ".".join(location) or "request"
            fields[key] = str(item.get("msg", "参数不合法"))
        return error_json_response(
            code="validation_error",
            message="请求参数校验失败",
            request_id=get_request_id(request),
            details={"fields": fields},
            status_code=422,
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception) -> Response:
        _logger.error(
            "未捕获的服务端异常",
            extra={
                "event": "web_unhandled_exception",
                "request_id": get_request_id(request),
                "path": request.url.path,
                "error_type": type(exc).__name__,
            },
        )
        return error_json_response(
            code="internal_error",
            message="服务器内部错误",
            request_id=get_request_id(request),
            status_code=500,
        )


__all__ = [
    "ERROR_STATUS_CODES",
    "RequestFormatError",
    "build_error_payload",
    "error_json_response",
    "get_request_id",
    "register_exception_handlers",
    "status_for_code",
]
