"""实时预览路由（DESIGN 6.2 实时预览）。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from functools import partial

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from face_access.web.deps import ComponentsDep, require_auth
from face_access.web.schemas import parse_preview_annotated

_MJPEG_CONTENT_TYPE = "multipart/x-mixed-replace; boundary=frame"

router = APIRouter(prefix="/api", tags=["preview"], dependencies=[Depends(require_auth)])


@router.get("/preview/frame")
def preview_frame(
    request: Request,
    components: ComponentsDep,
) -> Response:
    """获取当前最新帧（JPEG）；无可用帧返回 503 ``camera_unavailable``。"""
    annotated = parse_preview_annotated(request.query_params)
    data = components.inference.get_preview_frame(annotated=annotated)
    return Response(
        status_code=200,
        content=data,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@router.get("/preview/stream")
async def preview_stream(
    request: Request,
    components: ComponentsDep,
) -> Response:
    """MJPEG 实时流；建立流之前先探测推理服务可达性（不可用返回 503 错误信封）。"""
    annotated = parse_preview_annotated(request.query_params)
    await run_in_threadpool(partial(components.inference.health))
    upstream = components.inference.open_preview_stream(annotated=annotated)

    async def _body() -> AsyncIterator[bytes]:
        aclose = getattr(upstream, "aclose", None)
        try:
            async for chunk in upstream:
                yield chunk
        finally:
            if callable(aclose):
                await aclose()

    return StreamingResponse(
        _body(),
        media_type=_MJPEG_CONTENT_TYPE,
        headers={"Cache-Control": "no-cache, no-store", "X-Accel-Buffering": "no"},
    )


__all__ = ["router"]
