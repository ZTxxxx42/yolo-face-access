"""请求体读取辅助：带大小上限的流式读取（防超大请求体占用内存）。"""

from __future__ import annotations

from starlette.requests import Request

from face_access.application.services.errors import PayloadTooLargeError


def _too_large_message(code: str, limit: int) -> str:
    if code == "payload_too_large":
        return f"上传内容超过大小上限（{limit} 字节）"
    return f"请求体超过大小上限（{limit} 字节）"


async def read_body_limited(
    request: Request,
    limit: int,
    *,
    code: str = "request_body_too_large",
) -> bytes:
    """读取完整请求体；声明或实际长度超过 ``limit`` 抛 ``PayloadTooLargeError``（413）。"""
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            declared_length = int(declared.strip())
        except ValueError:
            declared_length = 0
        if declared_length > limit:
            raise PayloadTooLargeError(
                _too_large_message(code, limit),
                code=code,
                details={"max_bytes": limit},
            )
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > limit:
            raise PayloadTooLargeError(
                _too_large_message(code, limit),
                code=code,
                details={"max_bytes": limit},
            )
        chunks.append(chunk)
    return b"".join(chunks)


__all__ = ["read_body_limited"]
