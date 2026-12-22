"""认证路由（DESIGN 6.2 认证）。"""

from __future__ import annotations

from functools import partial

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from face_access.application.services.time_utils import format_local_iso
from face_access.web.deps import AuthDep, ComponentsDep, require_auth
from face_access.web.schemas import (
    parse_login_request,
    parse_password_request,
    read_json_object,
)

#: 无需登录即可访问的路由（登录、健康检查）
public_router = APIRouter(prefix="/api", tags=["auth"])
#: 需要有效会话的路由
router = APIRouter(prefix="/api", tags=["auth"], dependencies=[Depends(require_auth)])


@public_router.post("/auth/login")
async def login(
    request: Request,
    components: ComponentsDep,
) -> Response:
    """管理员登录：成功后写入 HttpOnly 会话 Cookie。"""
    data = await read_json_object(request)
    parsed = parse_login_request(data)
    client_ip = request.client.host if request.client else "unknown"
    result = await run_in_threadpool(
        partial(
            components.auth_service.login,
            parsed.username,
            parsed.password,
            client_ip=client_ip,
        )
    )
    response = JSONResponse(
        status_code=200,
        content={
            "username": result.user.username,
            "must_change_password": result.user.must_change_password,
        },
    )
    response.set_cookie(
        key=components.cookie_name,
        value=result.token,
        max_age=result.max_age_seconds,
        path="/",
        httponly=True,
        samesite="lax",
        secure=components.settings.web.session.secure,
    )
    return response


@router.post("/auth/logout", status_code=204)
def logout(
    auth: AuthDep,
    components: ComponentsDep,
) -> Response:
    """登出：撤销当前会话并清除 Cookie。"""
    components.auth_service.logout(auth)
    response = Response(status_code=204)
    response.delete_cookie(
        key=components.cookie_name,
        path="/",
        httponly=True,
        samesite="lax",
        secure=components.settings.web.session.secure,
    )
    return response


@router.get("/auth/me")
def me(
    auth: AuthDep,
    components: ComponentsDep,
) -> JSONResponse:
    """当前登录管理员信息。"""
    return JSONResponse(
        status_code=200,
        content={
            "username": auth.user.username,
            "must_change_password": auth.user.must_change_password,
            "last_login_at": format_local_iso(auth.user.last_login_at, components.tz),
        },
    )


@router.post("/auth/password", status_code=204)
async def change_password(
    request: Request,
    auth: AuthDep,
    components: ComponentsDep,
) -> Response:
    """修改口令：校验旧口令、长度与新旧不同，撤销其他会话并保留当前会话。"""
    data = await read_json_object(request)
    parsed = parse_password_request(data)
    await run_in_threadpool(
        partial(
            components.auth_service.change_password,
            auth,
            old_password=parsed.old_password,
            new_password=parsed.new_password,
        )
    )
    return Response(status_code=204)


__all__ = ["public_router", "router"]
