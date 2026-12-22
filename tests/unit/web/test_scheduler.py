"""保留期调度器单元测试（注入 sleep，不真实等待）。"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest

from face_access.web.scheduler import RetentionScheduler, compute_next_run

SHANGHAI = ZoneInfo("Asia/Shanghai")


class _Clock:
    def __init__(self, now: datetime) -> None:
        self._now = now

    def now(self) -> datetime:
        return self._now


class _Service:
    def __init__(self, *, fail_times: int = 0) -> None:
        self.calls = 0
        self.fail_times = fail_times

    async def run_once(self) -> None:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("boom")


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        # 上海本地 2026-03-01 12:00 → 次日 03:00（= 2026-03-01T19:00Z）
        (datetime(2026, 3, 1, 4, 0, tzinfo=UTC), datetime(2026, 3, 1, 19, 0, tzinfo=UTC)),
        # 上海本地 02:59 → 当日 03:00（= 前一日 19:00Z）
        (datetime(2026, 2, 28, 18, 59, tzinfo=UTC), datetime(2026, 2, 28, 19, 0, tzinfo=UTC)),
        # 恰好 03:00 → 次日 03:00
        (datetime(2026, 2, 28, 19, 0, tzinfo=UTC), datetime(2026, 3, 1, 19, 0, tzinfo=UTC)),
        # 03:01 → 次日 03:00
        (datetime(2026, 2, 28, 19, 1, tzinfo=UTC), datetime(2026, 3, 1, 19, 0, tzinfo=UTC)),
    ],
)
def test_compute_next_run_default_cleanup_time(now: datetime, expected: datetime) -> None:
    result = compute_next_run(now, SHANGHAI)
    assert result == expected
    assert result.tzinfo is UTC


def test_compute_next_run_naive_now_is_treated_as_utc() -> None:
    result = compute_next_run(datetime(2026, 3, 1, 4, 0), SHANGHAI)
    assert result == datetime(2026, 3, 1, 19, 0, tzinfo=UTC)


def test_compute_next_run_custom_cleanup_time_and_timezone() -> None:
    now = datetime(2026, 3, 1, 4, 0, tzinfo=UTC)
    assert compute_next_run(now, SHANGHAI, "23:30") == datetime(2026, 3, 1, 15, 30, tzinfo=UTC)
    assert compute_next_run(now, UTC, "05:00") == datetime(2026, 3, 1, 5, 0, tzinfo=UTC)
    assert compute_next_run(now, UTC, "04:00") == datetime(2026, 3, 2, 4, 0, tzinfo=UTC)


def test_compute_next_run_rejects_invalid_cleanup_time() -> None:
    with pytest.raises(ValueError):
        compute_next_run(datetime(2026, 3, 1, 4, 0, tzinfo=UTC), SHANGHAI, "25:00")


def test_scheduler_init_validates_cleanup_time() -> None:
    with pytest.raises(ValueError):
        RetentionScheduler(
            _Service(),  # type: ignore[arg-type]
            clock=_Clock(datetime(2026, 3, 1, 4, 0, tzinfo=UTC)),  # type: ignore[arg-type]
            tz=SHANGHAI,
            cleanup_time="bad",
        )


def test_scheduler_runs_once_then_sleeps_until_next_run(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="face_access.retention")
    clock = _Clock(datetime(2026, 3, 1, 4, 0, tzinfo=UTC))
    service = _Service()
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        if len(sleeps) == 1:
            raise asyncio.CancelledError

    scheduler = RetentionScheduler(
        service,  # type: ignore[arg-type]
        clock=clock,  # type: ignore[arg-type]
        tz=SHANGHAI,
        initial_delay_seconds=0,
        sleep=fake_sleep,
    )

    async def scenario() -> None:
        scheduler.start()
        assert scheduler.running is True
        scheduler.start()  # 重复启动应忽略
        with pytest.raises(asyncio.CancelledError):
            await scheduler._task  # type: ignore[union-attr]
        assert scheduler.running is False

    asyncio.run(scenario())
    assert service.calls == 1
    assert sleeps == [15 * 3600.0]
    scheduled = [r for r in caplog.records if getattr(r, "event", None) == "retention_scheduled"]
    assert len(scheduled) == 1
    assert scheduled[0].next_run == "2026-03-02T03:00:00+08:00"
    assert scheduled[0].delay_seconds == 54000


def test_scheduler_applies_initial_delay_before_first_run() -> None:
    clock = _Clock(datetime(2026, 3, 1, 4, 0, tzinfo=UTC))
    service = _Service()
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        if len(sleeps) == 2:
            raise asyncio.CancelledError

    scheduler = RetentionScheduler(
        service,  # type: ignore[arg-type]
        clock=clock,  # type: ignore[arg-type]
        tz=SHANGHAI,
        initial_delay_seconds=30.0,
        sleep=fake_sleep,
    )

    async def scenario() -> None:
        scheduler.start()
        with pytest.raises(asyncio.CancelledError):
            await scheduler._task  # type: ignore[union-attr]

    asyncio.run(scenario())
    assert service.calls == 1
    assert sleeps == [30.0, 15 * 3600.0]


def test_scheduler_keeps_running_after_service_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="face_access.retention")
    clock = _Clock(datetime(2026, 3, 1, 4, 0, tzinfo=UTC))
    service = _Service(fail_times=1)
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        if len(sleeps) == 2:
            raise asyncio.CancelledError

    scheduler = RetentionScheduler(
        service,  # type: ignore[arg-type]
        clock=clock,  # type: ignore[arg-type]
        tz=SHANGHAI,
        initial_delay_seconds=0,
        sleep=fake_sleep,
    )

    async def scenario() -> None:
        scheduler.start()
        with pytest.raises(asyncio.CancelledError):
            await scheduler._task  # type: ignore[union-attr]

    asyncio.run(scenario())
    assert service.calls == 2
    assert sleeps == [15 * 3600.0, 15 * 3600.0]
    failed = [
        r for r in caplog.records if getattr(r, "event", None) == "retention_scheduler_failed"
    ]
    assert len(failed) == 1
    assert failed[0].error_type == "RuntimeError"


def test_scheduler_stop_is_idempotent_and_safe_before_start() -> None:
    scheduler = RetentionScheduler(
        _Service(),  # type: ignore[arg-type]
        clock=_Clock(datetime(2026, 3, 1, 4, 0, tzinfo=UTC)),  # type: ignore[arg-type]
        tz=SHANGHAI,
    )

    async def scenario() -> None:
        await scheduler.stop()  # 未启动也安全
        assert scheduler.running is False
        release = asyncio.Event()

        async def long_sleep(delay: float) -> None:
            await release.wait()

        scheduler._sleep = long_sleep
        scheduler._initial_delay = 0
        scheduler.start()
        assert scheduler.running is True
        await asyncio.sleep(0)
        await scheduler.stop()
        assert scheduler.running is False
        await scheduler.stop()  # 幂等
        release.set()

    asyncio.run(scenario())


def test_scheduler_delay_is_never_negative_with_tz_object() -> None:
    now = datetime(2026, 3, 1, 4, 0, tzinfo=UTC)
    nxt = compute_next_run(now, SHANGHAI)
    assert (nxt - now).total_seconds() > 0
