"""人脸模板路由（DESIGN 6.2 人脸注册）。"""

from __future__ import annotations

from functools import partial

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from face_access.application.ports import MediaStoreError
from face_access.application.services.errors import AppError, ValidationAppError
from face_access.web.body import read_body_limited
from face_access.web.deps import ComponentsDep, require_auth
from face_access.web.errors import RequestFormatError
from face_access.web.multipart import MultipartParseError, parse_multipart
from face_access.web.schemas import MULTIPART_OVERHEAD_BYTES
from face_access.web.serializers import (
    serialize_face_list,
    serialize_face_registration,
)

router = APIRouter(prefix="/api", tags=["faces"], dependencies=[Depends(require_auth)])


@router.get("/persons/{person_id}/faces")
def list_faces(
    person_id: str,
    components: ComponentsDep,
) -> JSONResponse:
    """人员的人脸模板列表。"""
    result = components.face_service.list_faces(person_id)
    return JSONResponse(status_code=200, content=serialize_face_list(result, tz=components.tz))


@router.post("/persons/{person_id}/faces", status_code=201)
async def upload_face(
    person_id: str,
    request: Request,
    components: ComponentsDep,
) -> JSONResponse:
    """上传图片注册人脸模板（multipart/form-data，字段名 ``file``，JPEG/PNG/WebP）。"""
    max_upload = components.settings.web.max_upload_bytes
    body = await read_body_limited(
        request,
        max_upload + MULTIPART_OVERHEAD_BYTES,
        code="payload_too_large",
    )
    content_type = request.headers.get("content-type")
    try:
        form = parse_multipart(content_type, body)
    except MultipartParseError as exc:
        raise RequestFormatError(
            "无法解析 multipart/form-data 请求体", code="invalid_multipart"
        ) from exc
    part = form.get("file")
    if part is None:
        raise ValidationAppError({"file": "缺少上传文件字段 file"})
    if len(part.data) > max_upload:
        raise ValidationAppError({"file": f"上传图片大小超过上限（{max_upload} 字节）"})
    result = await run_in_threadpool(
        partial(
            components.face_service.register_from_upload,
            person_id,
            part.data,
            filename=part.filename,
            content_type=part.content_type,
        )
    )
    return JSONResponse(
        status_code=201,
        content=serialize_face_registration(result, tz=components.tz),
    )


@router.post("/persons/{person_id}/faces/capture", status_code=201)
def capture_face(
    person_id: str,
    components: ComponentsDep,
) -> JSONResponse:
    """从摄像头当前画面抓拍注册人脸模板。"""
    result = components.face_service.register_from_capture(person_id)
    return JSONResponse(
        status_code=201,
        content=serialize_face_registration(result, tz=components.tz),
    )


@router.get("/persons/{person_id}/faces/{face_id}/image")
def get_face_image(
    person_id: str,
    face_id: str,
    components: ComponentsDep,
) -> Response:
    """读取对齐后的人脸缩略图（JPEG）。"""
    try:
        data = components.face_service.read_face_image(person_id, face_id)
    except MediaStoreError as exc:
        raise AppError("读取人脸图片失败", code="internal_error") from exc
    return Response(
        status_code=200,
        content=data,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.delete("/persons/{person_id}/faces/{face_id}", status_code=204)
def delete_face(
    person_id: str,
    face_id: str,
    components: ComponentsDep,
) -> Response:
    """删除人脸模板（先删数据库行再删图片文件）；重载结果见 ``X-Gallery-Reloaded`` 响应头。"""
    reloaded = components.face_service.delete_face(person_id, face_id)
    response = Response(status_code=204)
    response.headers["X-Gallery-Reloaded"] = "true" if reloaded else "false"
    return response


__all__ = ["router"]
