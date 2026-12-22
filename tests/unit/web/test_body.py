"""带大小上限的请求体读取单元测试。"""

from __future__ import annotations

import asyncio

import pytest
from starlette.requests import Request

from face_access.application.services.errors import PayloadTooLargeError
from face_access.web.body import read_body_limited


def _request(chunks: list[bytes], headers: list[tuple[bytes, bytes]] | None = None) -> Request:
    pending = list(chunks)

    async def receive() -> dict:
        if pending:
            chunk = pending.pop(0)
            return {"type": "http.request", "body": chunk, "more_body": bool(pending)}
        return {"type": "http.request", "body": b"", "more_body": False}

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/x",
            "headers": headers or [],
            "query_string": b"",
        },
        receive,
    )


def test_reads_full_body_when_within_limit() -> None:
    request = _request([b"hello ", b"", b"world"])
    assert asyncio.run(read_body_limited(request, 100)) == b"hello world"


def test_declared_content_length_over_limit_raises_immediately() -> None:
    request = _request(
        [b"small"],
        headers=[(b"content-length", b"9999")],
    )
    with pytest.raises(PayloadTooLargeError) as exc_info:
        asyncio.run(read_body_limited(request, 100))
    assert exc_info.value.code == "request_body_too_large"
    assert exc_info.value.message == "请求体超过大小上限（100 字节）"
    assert exc_info.value.details == {"max_bytes": 100}


def test_declared_content_length_exactly_limit_allowed() -> None:
    request = _request([b"a" * 10], headers=[(b"content-length", b"10")])
    assert asyncio.run(read_body_limited(request, 10)) == b"a" * 10


def test_streaming_over_limit_raises_with_custom_code() -> None:
    request = _request([b"a" * 60, b"b" * 60])
    with pytest.raises(PayloadTooLargeError) as exc_info:
        asyncio.run(read_body_limited(request, 100, code="payload_too_large"))
    assert exc_info.value.code == "payload_too_large"
    assert exc_info.value.message == "上传内容超过大小上限（100 字节）"
    assert exc_info.value.details == {"max_bytes": 100}


def test_invalid_declared_content_length_is_ignored() -> None:
    request = _request([b"abc"], headers=[(b"content-length", b"not-int")])
    assert asyncio.run(read_body_limited(request, 3)) == b"abc"


def test_empty_body_returns_empty_bytes() -> None:
    request = _request([])
    assert asyncio.run(read_body_limited(request, 10)) == b""
