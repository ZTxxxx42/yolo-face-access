"""人员与通行时段路由（DESIGN 6.2 人员与通行权限）。"""

from __future__ import annotations

from functools import partial

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from face_access.application.services.errors import MethodNotAllowedAppError
from face_access.web.deps import ComponentsDep, require_auth
from face_access.web.schemas import (
    parse_person_create_request,
    parse_person_list_query,
    parse_person_update_request,
    read_json_object,
)
from face_access.web.serializers import (
    serialize_person_detail,
    serialize_person_list,
)

router = APIRouter(prefix="/api", tags=["persons"], dependencies=[Depends(require_auth)])


@router.get("/persons")
def list_persons(
    request: Request,
    components: ComponentsDep,
) -> JSONResponse:
    """人员分页列表（支持 query 关键字与 status 筛选）。"""
    params = parse_person_list_query(request.query_params)
    result = components.person_service.list_persons(**params)
    return JSONResponse(status_code=200, content=serialize_person_list(result, tz=components.tz))


@router.post("/persons", status_code=201)
async def create_person(
    request: Request,
    components: ComponentsDep,
) -> JSONResponse:
    """创建人员（schedules 省略或为空表示全天可通行）。"""
    data = await read_json_object(request)
    payload = parse_person_create_request(data)
    result = await run_in_threadpool(
        partial(components.person_service.create, **payload)
    )
    return JSONResponse(
        status_code=201,
        content=serialize_person_detail(
            result.detail, tz=components.tz, gallery_reloaded=result.gallery_reloaded
        ),
    )


@router.get("/persons/{person_id}")
def get_person(
    person_id: str,
    components: ComponentsDep,
) -> JSONResponse:
    """人员详情（含展开后的时段规则与人脸模板概要）。"""
    detail = components.person_service.get_detail(person_id)
    return JSONResponse(status_code=200, content=serialize_person_detail(detail, tz=components.tz))


@router.patch("/persons/{person_id}")
async def update_person(
    person_id: str,
    request: Request,
    components: ComponentsDep,
) -> JSONResponse:
    """编辑人员（任意字段子集；schedules 出现即整体替换）。"""
    data = await read_json_object(request)
    updates = parse_person_update_request(data)
    result = await run_in_threadpool(
        partial(components.person_service.update, person_id, **updates)
    )
    return JSONResponse(
        status_code=200,
        content=serialize_person_detail(
            result.detail, tz=components.tz, gallery_reloaded=result.gallery_reloaded
        ),
    )


@router.post("/persons/{person_id}/disable")
def disable_person(
    person_id: str,
    components: ComponentsDep,
) -> JSONResponse:
    """停用人员（幂等）；递增底库版本并通知推理服务重载。"""
    result = components.person_service.set_enabled(person_id, enabled=False)
    return JSONResponse(
        status_code=200,
        content=serialize_person_detail(
            result.detail, tz=components.tz, gallery_reloaded=result.gallery_reloaded
        ),
    )


@router.post("/persons/{person_id}/enable")
def enable_person(
    person_id: str,
    components: ComponentsDep,
) -> JSONResponse:
    """启用人员（幂等）；递增底库版本并通知推理服务重载。"""
    result = components.person_service.set_enabled(person_id, enabled=True)
    return JSONResponse(
        status_code=200,
        content=serialize_person_detail(
            result.detail, tz=components.tz, gallery_reloaded=result.gallery_reloaded
        ),
    )


@router.delete("/persons/{person_id}", status_code=405)
def delete_person(person_id: str) -> Response:
    """人员禁止删除，请停用（``POST /api/persons/{person_id}/disable``）。"""
    raise MethodNotAllowedAppError(
        "人员禁止删除，请使用停用接口（POST /api/persons/{id}/disable）",
        allowed_methods=("GET", "PATCH"),
    )


__all__ = ["router"]
