"""系统路由单元测试：手动触发保留期清理端点。"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from face_access.application.services.errors import RetentionAlreadyRunningError
from face_access.application.services.retention_service import RetentionSummary
from face_access.web.routes.system import router, run_retention

SUMMARY = RetentionSummary(
    started_at=datetime(2026, 3, 1, 4, 0, tzinfo=UTC),
    finished_at=datetime(2026, 3, 1, 4, 0, tzinfo=UTC),
    duration_ms=12,
    snapshots_expired=1,
    orphan_files_deleted=2,
    events_deleted=3,
    sessions_deleted=4,
    errors=0,
)


class _FakeRetentionService:
    def __init__(self, *, summary: RetentionSummary | None = None) -> None:
        self.summary = summary or SUMMARY
        self.calls = 0

    async def run_once_or_conflict(self) -> RetentionSummary:
        self.calls += 1
        return self.summary


class _FailingRetentionService:
    async def run_once_or_conflict(self) -> RetentionSummary:
        raise RetentionAlreadyRunningError()


def _components(service: object) -> SimpleNamespace:
    return SimpleNamespace(retention_service=service, tz=ZoneInfo("Asia/Shanghai"))


def test_router_registers_retention_run_endpoint() -> None:
    matches = [
        route
        for route in router.routes
        if getattr(route, "path", None) == "/api/system/retention/run"
    ]
    assert len(matches) == 1
    assert "POST" in matches[0].methods


def test_run_retention_returns_localized_summary() -> None:
    service = _FakeRetentionService()

    response = asyncio.run(run_retention(_components(service)))

    assert response.status_code == 200
    assert json.loads(response.body) == {
        "started_at": "2026-03-01T12:00:00+08:00",
        "finished_at": "2026-03-01T12:00:00+08:00",
        "duration_ms": 12,
        "snapshots_expired": 1,
        "orphan_files_deleted": 2,
        "events_deleted": 3,
        "sessions_deleted": 4,
        "errors": 0,
    }
    assert service.calls == 1


def test_run_retention_propagates_conflict_error() -> None:
    with pytest.raises(RetentionAlreadyRunningError) as excinfo:
        asyncio.run(run_retention(_components(_FailingRetentionService())))

    assert excinfo.value.code == "retention_already_running"
