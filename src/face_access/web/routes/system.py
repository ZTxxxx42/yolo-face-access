"""健康检查与系统状态路由（DESIGN 6.2 系统）。"""

from __future__ import annotations

from datetime import tzinfo

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from face_access.application.services.retention_service import RetentionSummary
from face_access.application.services.time_utils import format_local_iso
from face_access.web.deps import ComponentsDep, require_auth

#: 健康检查无需鉴权
public_router = APIRouter(prefix="/api", tags=["system"])
#: 系统状态需要登录
router = APIRouter(prefix="/api", tags=["system"], dependencies=[Depends(require_auth)])


@public_router.get("/healthz")
async def healthz() -> JSONResponse:
    """存活探针（无需登录）。"""
    return JSONResponse(status_code=200, content={"status": "ok"})


@router.get("/system/status")
def system_status(
    components: ComponentsDep,
) -> JSONResponse:
    """Web 与推理服务状态（含最近一次保留期清理摘要）；推理不可用时降级返回。"""
    return JSONResponse(status_code=200, content=components.system_service.status())


@router.post("/system/retention/run")
async def run_retention(
    components: ComponentsDep,
) -> JSONResponse:
    """手动触发一次保留期清理（需登录）；与每日调度互斥，运行中返回 409。"""
    summary = await components.retention_service.run_once_or_conflict()
    return JSONResponse(status_code=200, content=_localized_summary(summary, components.tz))


def _localized_summary(summary: RetentionSummary, tz: tzinfo) -> dict[str, object]:
    data = summary.to_dict()
    data["started_at"] = format_local_iso(summary.started_at, tz)
    data["finished_at"] = format_local_iso(summary.finished_at, tz)
    return data


__all__ = ["public_router", "router"]
