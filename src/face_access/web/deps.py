"""FastAPI 依赖：获取应用组件与当前登录上下文。

认证流程：
1. ``get_auth`` 从 Cookie 读取会话 token，调用 ``AuthService.authenticate``；
2. ``require_auth`` 作为受保护路由的依赖，额外校验强制改密（仅放行
   ``/api/auth/me``、``/api/auth/logout``、``/api/auth/password``、``/api/healthz``）。
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from face_access.application.services.auth_service import AuthContext
from face_access.application.services.errors import PasswordChangeRequiredError
from face_access.web.components import AppComponents

PASSWORD_CHANGE_ALLOWED_PATHS: frozenset[str] = frozenset(
    {
        "/api/auth/me",
        "/api/auth/logout",
        "/api/auth/password",
        "/api/healthz",
    }
)


def get_components(request: Request) -> AppComponents:
    components = getattr(request.app.state, "components", None)
    if not isinstance(components, AppComponents):
        raise RuntimeError("应用组件尚未初始化")
    return components


#: 路由注入用类型别名（满足 ruff B008：不在参数默认值里调用 Depends）
ComponentsDep = Annotated[AppComponents, Depends(get_components)]


def get_auth(
    request: Request,
    components: ComponentsDep,
) -> AuthContext:
    cached = getattr(request.state, "auth", None)
    if isinstance(cached, AuthContext):
        return cached
    token = request.cookies.get(components.cookie_name)
    context = components.auth_service.authenticate(token)
    request.state.auth = context
    return context


#: 已认证上下文注入别名
AuthDep = Annotated[AuthContext, Depends(get_auth)]


def require_auth(
    request: Request,
    auth: AuthDep,
) -> AuthContext:
    if auth.user.must_change_password:
        path = request.url.path.rstrip("/") or "/"
        if path not in PASSWORD_CHANGE_ALLOWED_PATHS:
            raise PasswordChangeRequiredError()
    return auth


__all__ = [
    "PASSWORD_CHANGE_ALLOWED_PATHS",
    "AuthDep",
    "ComponentsDep",
    "get_auth",
    "get_components",
    "require_auth",
]
