"""前端静态资源托管（M6 产物 ``frontend/dist``）。

规则（DESIGN 6.2 静态资源与前端）：
- 非 ``/api`` 的 GET 请求优先匹配 dist 下真实文件；
- 未命中文件且路径不带扩展名时回退 ``index.html``（SPA history 路由）；
- 路径含 ``..``、反斜杠、盘符、NUL 或隐藏段时视为非法并返回 404；
- ``frontend/dist`` 尚未构建时：根路径返回服务说明 JSON，其余路径返回 503；
- ``/api/*`` 未匹配的请求返回 404 JSON（由调用方处理）。
"""

from __future__ import annotations

from pathlib import Path

from fastapi import Request
from fastapi.responses import FileResponse, JSONResponse, Response

from face_access.application.services.errors import NotFoundAppError
from face_access.web.errors import error_json_response, get_request_id

STATIC_UNAVAILABLE_MESSAGE = (
    "前端静态资源尚未构建（frontend/dist 不存在或缺少 index.html）；"
    "请先构建前端 SPA，或访问 /api/healthz 检查服务状态"
)


def is_api_path(full_path: str) -> bool:
    return full_path == "api" or full_path.startswith("api/")


def _has_extension(name: str) -> bool:
    return "." in name[1:] if name.startswith(".") else "." in name


def _reject(reason: str = "资源不存在") -> NotFoundAppError:
    return NotFoundAppError(reason)


async def serve_static(request: Request, full_path: str, *, static_dir: Path) -> Response:
    """处理非 ``/api`` 的 GET/HEAD 静态资源请求。"""
    if is_api_path(full_path):
        raise NotFoundAppError("接口不存在")

    root = static_dir.resolve()
    index_file = root / "index.html"
    dist_ready = root.is_dir() and index_file.is_file()

    if not dist_ready:
        if full_path.strip("/") == "":
            return JSONResponse(
                status_code=200,
                content={
                    "service": "face_access",
                    "status": "ok",
                    "message": "Web 管理服务运行中，前端静态资源尚未构建（frontend/dist 不存在）",
                    "health": "/api/healthz",
                },
            )
        return error_json_response(
            code="static_unavailable",
            message=STATIC_UNAVAILABLE_MESSAGE,
            request_id=get_request_id(request),
            status_code=503,
        )

    raw = full_path or ""
    if (
        "\x00" in raw
        or "\\" in raw
        or ":" in raw
        or raw.startswith("/")
        or any(part in (".", "..") or part.startswith(".") for part in raw.split("/") if part)
    ):
        raise _reject()

    parts = [part for part in raw.split("/") if part]
    if any(part in (".", "..") or part.startswith(".") for part in parts):
        raise _reject()
    try:
        candidate = root.joinpath(*parts).resolve() if parts else root
    except (OSError, ValueError) as exc:
        raise _reject() from exc
    if candidate != root and not candidate.is_relative_to(root):
        raise _reject()

    if candidate.is_file():
        return FileResponse(candidate)

    last = parts[-1] if parts else ""
    if last and _has_extension(last):
        # 带扩展名的资源文件不存在：返回 404，而不是回退 index.html
        raise _reject()
    return FileResponse(index_file, media_type="text/html; charset=utf-8")


__all__ = ["STATIC_UNAVAILABLE_MESSAGE", "is_api_path", "serve_static"]
