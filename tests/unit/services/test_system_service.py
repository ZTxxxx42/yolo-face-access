"""系统状态用例单元测试。"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from face_access.application.services.errors import InferenceUnavailableError
from face_access.application.services.system_service import SystemService

TZ = datetime(2026, 3, 1).astimezone().tzinfo  # 占位，下面显式使用 zoneinfo
from zoneinfo import ZoneInfo  # noqa: E402

SHANGHAI = ZoneInfo("Asia/Shanghai")
NOW = datetime(2026, 3, 1, 4, 0, tzinfo=UTC)


class _Clock:
    def now(self) -> datetime:
        return NOW


class _Retention:
    def __init__(self) -> None:
        self.last_run_at: datetime | None = None
        self.last_summary: dict[str, object] | None = None


class _Inference:
    def __init__(self, health: Any) -> None:
        self._health = health

    def health(self) -> dict:
        if isinstance(self._health, Exception):
            raise self._health
        return self._health


def _service(inference: Any, retention: _Retention) -> SystemService:
    return SystemService(
        inference=inference,
        retention=retention,  # type: ignore[arg-type]
        clock=_Clock(),
        tz=SHANGHAI,
        version="1.2.3",
    )


def test_status_without_retention_run_and_healthy_inference() -> None:
    retention = _Retention()
    service = _service(_Inference({"status": "ok", "camera": {"available": True}}), retention)
    status = service.status()
    assert status == {
        "web": {
            "version": "1.2.3",
            "time": "2026-03-01T12:00:00+08:00",
            "retention": {"last_run_at": None, "last_summary": None},
        },
        "inference": {"reachable": True, "status": "ok", "camera": {"available": True}},
    }


def test_status_strips_reachable_key_from_health_payload() -> None:
    retention = _Retention()
    service = _service(_Inference({"reachable": True, "status": "ok"}), retention)
    assert service.status()["inference"] == {"reachable": True, "status": "ok"}


@pytest.mark.parametrize(
    "error", [InferenceUnavailableError("down"), RuntimeError("boom")]
)
def test_status_degrades_when_inference_unreachable(error: Exception) -> None:
    retention = _Retention()
    service = _service(_Inference(error), retention)
    status = service.status()
    assert status["inference"] == {"reachable": False, "error": "推理服务暂不可用"}
    assert status["web"]["version"] == "1.2.3"


def test_status_localizes_retention_summary_timestamps() -> None:
    retention = _Retention()
    retention.last_run_at = datetime(2026, 3, 1, 4, 0)
    retention.last_summary = {
        "started_at": "2026-03-01T04:00:00+00:00",
        "finished_at": "2026-03-01T04:00:05+00:00",
        "duration_ms": 5000,
        "snapshots_expired": 2,
        "orphan_files_deleted": 1,
        "events_deleted": 3,
        "sessions_deleted": 4,
        "errors": 0,
    }
    service = _service(_Inference({"status": "ok"}), retention)
    retention_info = service.status()["web"]["retention"]
    assert retention_info["last_run_at"] == "2026-03-01T12:00:00+08:00"
    assert retention_info["last_summary"] == {
        "started_at": "2026-03-01T12:00:00+08:00",
        "finished_at": "2026-03-01T12:00:05+08:00",
        "duration_ms": 5000,
        "snapshots_expired": 2,
        "orphan_files_deleted": 1,
        "events_deleted": 3,
        "sessions_deleted": 4,
        "errors": 0,
    }
