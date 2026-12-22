"""FastAPI 应用工厂：组装路由、中间件、异常处理、静态托管与后台调度器。"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse, Response

from face_access import __version__
from face_access.application.ports import Clock, MediaStore
from face_access.application.services.errors import (
    MethodNotAllowedAppError,
    NotFoundAppError,
)
from face_access.application.services.face_service import DEFAULT_MAX_TEMPLATES_PER_PERSON
from face_access.application.services.protocols import (
    EmbeddingEncoder,
    ImageValidator,
    InferenceClient,
    PasswordHasher,
    SnapshotMaintenance,
)
from face_access.infrastructure.config import Settings
from face_access.infrastructure.db.engine import Database
from face_access.infrastructure.db.repository import Repositories
from face_access.infrastructure.logging_setup import log_event
from face_access.web.components import AppComponents, build_components
from face_access.web.errors import register_exception_handlers
from face_access.web.middleware import WebSecurityMiddleware
from face_access.web.routes import auth, events, faces, persons, preview, system
from face_access.web.scheduler import RetentionScheduler
from face_access.web.static import serve_static

_logger = logging.getLogger("face_access.web")

_API_FALLBACK_PATH = "/api/{rest:path}"
_API_FALLBACK_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]


def _iter_leaf_routes(routes: Iterable[Any]) -> Iterator[Any]:
    """展开 FastAPI 0.168+ 的 ``_IncludedRouter`` 包装，产出实际路由对象。"""
    for route in routes:
        sub_router = getattr(route, "original_router", None)
        if sub_router is not None:
            yield from _iter_leaf_routes(getattr(sub_router, "routes", ()))
            continue
        yield route


def _matches_registered_api_path(routes: Iterable[Any], path: str) -> bool:
    for route in _iter_leaf_routes(routes):
        route_path = getattr(route, "path", None)
        if (
            not isinstance(route_path, str)
            or route_path == _API_FALLBACK_PATH
            or not route_path.startswith("/api")
        ):
            continue
        regex = getattr(route, "path_regex", None)
        if regex is not None and regex.match(path) is not None:
            return True
    return False


_METHOD_ORDER = ("GET", "POST", "PUT", "PATCH", "DELETE")


def _allowed_methods_for_path(
    routes: Iterable[Any], path: str, *, exclude: Iterable[str] = ()
) -> tuple[str, ...]:
    methods: set[str] = set()
    for route in _iter_leaf_routes(routes):
        route_path = getattr(route, "path", None)
        if (
            not isinstance(route_path, str)
            or route_path == _API_FALLBACK_PATH
            or not route_path.startswith("/api")
        ):
            continue
        regex = getattr(route, "path_regex", None)
        if regex is not None and regex.match(path) is not None:
            methods.update(getattr(route, "methods", None) or ())
    methods.difference_update(exclude)
    ordered = [method for method in _METHOD_ORDER if method in methods]
    ordered.extend(sorted(method for method in methods if method not in _METHOD_ORDER))
    return tuple(ordered)


def create_app(
    settings: Settings,
    *,
    config_path: Path | str | None = None,
    components: AppComponents | None = None,
    database: Database | None = None,
    repos: Repositories | None = None,
    media: MediaStore | None = None,
    inference: InferenceClient | None = None,
    clock: Clock | None = None,
    password_hasher: PasswordHasher | None = None,
    image_validator: ImageValidator | None = None,
    embedding_encoder: EmbeddingEncoder | None = None,
    snapshot_maintenance: SnapshotMaintenance | None = None,
    static_dir: Path | str | None = None,
    run_migrations: bool = True,
    initialize_admin: bool = True,
    start_scheduler: bool = True,
    scheduler_initial_delay_seconds: float = 60.0,
    scheduler_sleep: Callable[[float], Awaitable[None]] | None = None,
    retention_sleep: Callable[[float], Awaitable[None]] | None = None,
    retention_batch_delay_seconds: float = 0.05,
    max_templates_per_person: int = DEFAULT_MAX_TEMPLATES_PER_PERSON,
) -> FastAPI:
    """构造 Web 应用。

    测试可通过 ``components`` 整体注入，或通过 ``database``/``inference`` 等参数替换
    单个依赖；未提供 ``components`` 时在应用 lifespan 内按配置构造（执行迁移与管理员初始化）。
    """
    if static_dir is not None:
        static_root = Path(static_dir).expanduser()
    elif components is not None:
        static_root = components.static_dir
    else:
        static_root = Path(settings.web.static_dir)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if components is not None:
            resolved = components
        else:
            resolved = build_components(
                settings,
                config_path=config_path,
                database=database,
                repos=repos,
                media=media,
                inference=inference,
                clock=clock,
                password_hasher=password_hasher,
                image_validator=image_validator,
                embedding_encoder=embedding_encoder,
                snapshot_maintenance=snapshot_maintenance,
                static_dir=static_root,
                run_migrations=run_migrations,
                initialize_admin=initialize_admin,
                max_templates_per_person=max_templates_per_person,
                retention_batch_delay_seconds=retention_batch_delay_seconds,
                retention_sleep=retention_sleep,
            )
        app.state.components = resolved
        scheduler = RetentionScheduler(
            resolved.retention_service,
            clock=resolved.clock,
            tz=resolved.tz,
            cleanup_time=resolved.settings.retention.cleanup_time,
            initial_delay_seconds=scheduler_initial_delay_seconds,
            sleep=scheduler_sleep,
        )
        resolved.scheduler = scheduler
        try:
            if start_scheduler:
                scheduler.start()
                log_event(
                    _logger,
                    logging.INFO,
                    "web_started",
                    "Web 管理服务已启动",
                    version=__version__,
                    retention_scheduler=start_scheduler,
                )
            yield
        finally:
            try:
                if start_scheduler:
                    await scheduler.stop()
            finally:
                resolved.shutdown()

    app = FastAPI(
        title="Face Access Web",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    if components is not None:
        app.state.components = components

    app.add_middleware(WebSecurityMiddleware)
    register_exception_handlers(app)

    # 公开路由（无鉴权）
    app.include_router(auth.public_router)
    app.include_router(system.public_router)
    # 受保护路由（会话 + 强制改密检查）
    app.include_router(auth.router)
    app.include_router(persons.router)
    app.include_router(faces.router)
    app.include_router(events.router)
    app.include_router(preview.router)
    app.include_router(system.router)

    @app.api_route(_API_FALLBACK_PATH, methods=_API_FALLBACK_METHODS, include_in_schema=False)
    async def api_fallback(request: Request, rest: str) -> Response:
        """未匹配的 ``/api`` 路径：路径命中已注册路由但方法不符 → 405，否则 404。"""
        path = request.url.path
        matched = _matches_registered_api_path(request.app.router.routes, path)
        if not matched and path.endswith("/") and path != "/":
            stripped = path.rstrip("/")
            if _matches_registered_api_path(request.app.router.routes, stripped):
                query = request.url.query
                target = f"{stripped}?{query}" if query else stripped
                return RedirectResponse(url=target, status_code=307)
        if matched:
            allowed = _allowed_methods_for_path(
                request.app.router.routes, path, exclude={request.method}
            )
            raise MethodNotAllowedAppError("请求方法不被允许", allowed_methods=allowed)
        raise NotFoundAppError("接口不存在")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def static_fallback(request: Request, full_path: str) -> Response:
        """非 ``/api`` 的 GET：托管 ``frontend/dist``（支持 SPA fallback 与缺失兜底）。"""
        return await serve_static(request, full_path, static_dir=static_root)

    return app


__all__ = ["create_app"]
