"""Web 错误映射与统一错误信封单元测试。"""

from __future__ import annotations

import json
from typing import Any

import pytest
from starlette.requests import Request

from face_access.application.services.errors import (
    AppError,
    MethodNotAllowedAppError,
    NotFoundAppError,
    ValidationAppError,
)
from face_access.web.errors import (
    ERROR_STATUS_CODES,
    RequestFormatError,
    build_error_payload,
    error_json_response,
    get_request_id,
    status_for_code,
)


def _request(state: dict[str, Any] | None = None) -> Request:
    scope: dict[str, Any] = {"type": "http", "method": "GET", "path": "/api/x", "headers": []}
    if state is not None:
        scope["state"] = state
    return Request(scope)


def test_status_for_code_known_and_unknown() -> None:
    assert status_for_code("not_found") == 404
    assert status_for_code("invalid_credentials") == 401
    assert status_for_code("low_detection_score") == 422
    assert status_for_code("camera_unavailable") == 503
    assert status_for_code("no_such_code") == 500


def test_error_status_codes_are_consistent_ranges() -> None:
    allowed = {400, 401, 403, 404, 405, 409, 413, 415, 422, 429, 503}
    assert set(ERROR_STATUS_CODES.values()) <= allowed
    assert ERROR_STATUS_CODES["too_many_login_attempts"] == 429
    assert ERROR_STATUS_CODES["snapshot_unavailable"] == 404
    assert ERROR_STATUS_CODES["password_change_required"] == 403
    assert ERROR_STATUS_CODES["origin_check_failed"] == 403
    assert ERROR_STATUS_CODES["unsupported_content_type"] == 403
    assert ERROR_STATUS_CODES["invalid_multipart"] == 400


def test_build_error_payload_with_and_without_details() -> None:
    payload = build_error_payload("not_found", "资源不存在", request_id="rid-1")
    assert payload == {
        "error": {"code": "not_found", "message": "资源不存在", "request_id": "rid-1"}
    }
    assert list(payload["error"].keys()) == ["code", "message", "request_id"]

    with_details = build_error_payload(
        "validation_error", "请求参数校验失败", request_id="rid-2", details={"fields": {"a": "x"}}
    )
    assert with_details == {
        "error": {
            "code": "validation_error",
            "message": "请求参数校验失败",
            "details": {"fields": {"a": "x"}},
            "request_id": "rid-2",
        }
    }
    assert list(with_details["error"].keys()) == ["code", "message", "details", "request_id"]


def test_error_json_response_infers_status_and_sets_request_id_header() -> None:
    response = error_json_response(code="not_found", message="资源不存在", request_id="rid-9")
    assert response.status_code == 404
    assert response.headers["x-request-id"] == "rid-9"
    assert json.loads(response.body) == {
        "error": {"code": "not_found", "message": "资源不存在", "request_id": "rid-9"}
    }


def test_error_json_response_explicit_status_and_headers() -> None:
    response = error_json_response(
        code="bad_request",
        message="x",
        request_id="rid-10",
        details={"k": "v"},
        status_code=418,
        headers={"Allow": "GET"},
    )
    assert response.status_code == 418
    assert response.headers["allow"] == "GET"
    assert response.headers["x-request-id"] == "rid-10"
    assert json.loads(response.body)["error"]["details"] == {"k": "v"}

    # 调用方自行提供 X-Request-Id 时不覆盖
    custom = error_json_response(
        code="not_found",
        message="x",
        request_id="rid-11",
        headers={"X-Request-Id": "custom-id"},
    )
    assert custom.headers["x-request-id"] == "custom-id"


def test_get_request_id_reads_state_or_generates() -> None:
    assert get_request_id(_request({"request_id": "fixed"})) == "fixed"
    generated = get_request_id(_request())
    assert len(generated) == 32
    assert get_request_id(_request({"request_id": ""})) != ""
    assert get_request_id(_request({"request_id": 123})) != "123"  # type: ignore[arg-type]


def test_request_format_error_defaults_and_custom_code() -> None:
    default = RequestFormatError("坏请求")
    assert default.code == "bad_request"
    assert default.message == "坏请求"
    assert default.details is None
    custom = RequestFormatError("坏 JSON", code="invalid_json")
    assert custom.code == "invalid_json"


def test_app_error_subclasses_keep_code_message_details() -> None:
    assert NotFoundAppError("资源不存在").code == "not_found"
    validation = ValidationAppError({"name": "name 不能为空"})
    assert validation.code == "validation_error"
    assert validation.details == {"fields": {"name": "name 不能为空"}}
    method = MethodNotAllowedAppError("请求方法不被允许", allowed_methods=["GET", "HEAD"])
    assert method.code == "method_not_allowed"
    assert method.allowed_methods == ("GET", "HEAD")
    assert AppError("x", code="custom").code == "custom"


@pytest.mark.parametrize("code", list(ERROR_STATUS_CODES))
def test_every_registered_code_maps_to_valid_status(code: str) -> None:
    assert 400 <= status_for_code(code) < 600
