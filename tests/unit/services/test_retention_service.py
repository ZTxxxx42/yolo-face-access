"""保留期清理服务的并发互斥与事件循环响应性单元测试。"""

from __future__ import annotations

import asyncio
import threading
from datetime import UTC, datetime

import pytest

from face_access.application.services.errors import RetentionAlreadyRunningError
from face_access.application.services.retention_service import RetentionService
from face_access.domain.retention import RetentionPolicy


class _Clock:
    def now(self) -> datetime:
        return datetime(2026, 3, 1, 4, 0, tzinfo=UTC)


class _BlockingEventRepo:
    """delete_before 首次调用阻塞，直到测试释放事件。"""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.delete_calls = 0

    def list_snapshot_cleanup_candidates(self, cutoff, *, limit):
        return []

    def mark_snapshots_expired(self, event_ids) -> None:
        raise AssertionError("不应触发快照过期标记")

    def delete_before(self, cutoff, *, batch_size) -> int:
        self.delete_calls += 1
        entered = self.entered
        if not self.release.is_set():
            entered.set()
            assert self.release.wait(timeout=5)
        return 0


class _AdminSessionRepo:
    def delete_expired(self, now, *, batch_size) -> int:
        return 0


class _Media:
    def delete(self, rel_path) -> bool:
        return False

    def list_files(self, prefix):
        return []


class _Maintenance:
    def referenced_snapshot_paths(self) -> set[str]:
        return set()

    def clear_snapshot_paths(self, event_ids) -> None:
        pass


class _CountingEventRepo:
    """delete_before 首次返回整批（触发 yield），之后无数据。"""

    def __init__(self) -> None:
        self.delete_calls = 0

    def list_snapshot_cleanup_candidates(self, cutoff, *, limit):
        return []

    def mark_snapshots_expired(self, event_ids) -> None:
        pass

    def delete_before(self, cutoff, *, batch_size) -> int:
        self.delete_calls += 1
        return 1 if self.delete_calls == 1 else 0


def _make_service(event_repo, **kwargs) -> RetentionService:
    kwargs.setdefault("batch_delay_seconds", 0.0)
    return RetentionService(
        event=event_repo,
        admin_session=_AdminSessionRepo(),
        media=_Media(),
        snapshot_maintenance=_Maintenance(),
        clock=_Clock(),
        policy=RetentionPolicy(),
        **kwargs,
    )


async def _wait_until(event: threading.Event) -> None:
    for _ in range(500):
        if event.is_set():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("等待后台清理进入阻塞点超时")


def test_manual_run_conflicts_while_running_and_does_not_block_event_loop() -> None:
    repo = _BlockingEventRepo()
    service = _make_service(repo)

    async def scenario() -> None:
        first = asyncio.create_task(service.run_once_or_conflict())
        await _wait_until(repo.entered)

        # 清理在阻塞调用期间，事件循环仍可调度其他协程
        ticks = 0

        async def ticker() -> None:
            nonlocal ticks
            await asyncio.sleep(0.01)
            ticks += 1

        await ticker()
        assert ticks == 1

        with pytest.raises(RetentionAlreadyRunningError) as excinfo:
            await service.run_once_or_conflict()
        assert excinfo.value.code == "retention_already_running"

        repo.release.set()
        summary = await asyncio.wait_for(first, timeout=5)
        assert summary.errors == 0
        assert summary.events_deleted == 0

        # 释放后可再次手动触发
        second = await asyncio.wait_for(service.run_once_or_conflict(), timeout=5)
        assert second.errors == 0
        assert repo.delete_calls == 2

    asyncio.run(scenario())


def test_scheduled_run_waits_for_running_cleanup() -> None:
    repo = _BlockingEventRepo()
    service = _make_service(repo)

    async def scenario() -> None:
        first = asyncio.create_task(service.run_once())
        await _wait_until(repo.entered)

        second = asyncio.create_task(service.run_once())
        await asyncio.sleep(0.05)
        assert not second.done()
        assert repo.delete_calls == 1

        repo.release.set()
        summary1, summary2 = await asyncio.wait_for(
            asyncio.gather(first, second), timeout=5
        )
        assert summary1.errors == 0
        assert summary2.errors == 0
        assert repo.delete_calls == 2

    asyncio.run(scenario())


def test_async_sleep_injection_still_supported() -> None:
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)
        await asyncio.sleep(0)

    repo = _CountingEventRepo()
    service = _make_service(
        repo,
        batch_size=1,
        batch_delay_seconds=0.01,
        sleep=fake_sleep,
    )

    summary = asyncio.run(service.run_once())

    assert summary.events_deleted == 1
    assert repo.delete_calls == 2
    assert delays == [0.01]
