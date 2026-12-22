"""通行事件路由（DESIGN 6.2 通行事件与抓拍图）。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from face_access.application.ports import MediaStoreError
from face_access.application.services.errors import AppError
from face_access.application.services.time_utils import to_local
from face_access.web.deps import ComponentsDep, require_auth
from face_access.web.schemas import parse_event_query
from face_access.web.serializers import (
    serialize_event_detail,
    serialize_event_page,
)

router = APIRouter(prefix="/api", tags=["events"], dependencies=[Depends(require_auth)])


@router.get("/events")
def list_events(
    request: Request,
    components: ComponentsDep,
) -> JSONResponse:
    """事件分页列表（不 JOIN person，使用冗余快照字段）。"""
    query = parse_event_query(request.query_params, components.tz)
    page = components.event_service.list_events(query)
    return JSONResponse(status_code=200, content=serialize_event_page(page, tz=components.tz))


@router.get("/events/export.csv")
def export_events(
    request: Request,
    components: ComponentsDep,
) -> StreamingResponse:
    """按当前筛选条件导出 CSV（UTF-8 BOM、流式分批、忽略分页、按发生时间升序）。"""
    query = parse_event_query(request.query_params, components.tz, for_export=True)
    chunks = components.event_service.export_csv(query)
    stamp = to_local(components.clock.now(), components.tz).strftime("%Y%m%d_%H%M%S")
    filename = f"events_{stamp}.csv"
    return StreamingResponse(
        chunks,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


@router.get("/events/{event_id}")
def get_event(
    event_id: str,
    components: ComponentsDep,
) -> JSONResponse:
    """事件详情（含阈值快照、跟踪 ID、创建时间等）。"""
    record = components.event_service.get_event(event_id)
    return JSONResponse(status_code=200, content=serialize_event_detail(record, tz=components.tz))


@router.get("/events/{event_id}/snapshot")
def get_snapshot(
    event_id: str,
    components: ComponentsDep,
) -> Response:
    """读取事件抓拍图 JPEG；无图/已清理/文件缺失返回 404 ``snapshot_unavailable``。"""
    try:
        data = components.event_service.read_snapshot(event_id)
    except MediaStoreError as exc:
        raise AppError("读取抓拍图失败", code="internal_error") from exc
    return Response(
        status_code=200,
        content=data,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )


__all__ = ["router"]
