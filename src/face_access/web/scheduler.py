"""保留期清理后台调度器：每天在配置的本地时间（默认 03:00）执行一次。

- ``compute_next_run`` 纯函数计算下一个本地 ``cleanup_time``（UTC aware），便于单测；
- 后台任务循环：启动后等待 ``initial_delay_seconds`` 做一次启动补偿，再按每日时刻调度；
- 单次执行异常由 ``RetentionService`` 分项隔离，调度器本身再次兜底捕获，不会终止循环；
- 测试可注入 ``sleep``（例如推进假时钟后抛 ``CancelledError`` 结束循环）。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, time, timedelta, tzinfo

from face_access.application.ports import Clock
from face_access.application.services.retention_service import RetentionService
from face_access.application.services.time_utils import ensure_utc, parse_hhmm
from face_access.infrastructure.logging_setup import log_event

_logger = logging.getLogger("face_access.retention")


def compute_next_run(now: datetime, tz: tzinfo, cleanup_time: str = "03:00") -> datetime:
    """返回严格晚于 ``now`` 的下一个本地 ``cleanup_time`` 时刻（UTC aware）。"""
    minute_of_day = parse_hhmm(cleanup_time, field="cleanup_time")
    hour, minute = divmod(minute_of_day, 60)
    local_now = ensure_utc(now).astimezone(tz)
    candidate_date = local_now.date()
    candidate = datetime.combine(candidate_date, time(hour, minute), tzinfo=tz)
    if candidate <= local_now:
        candidate = datetime.combine(
            candidate_date + timedelta(days=1), time(hour, minute), tzinfo=tz
        )
    return candidate.astimezone(UTC)


class RetentionScheduler:
    """asyncio 后台任务：周期性调用 ``RetentionService.run_once()``。"""

    def __init__(
        self,
        service: RetentionService,
        *,
        clock: Clock,
        tz: tzinfo,
        cleanup_time: str = "03:00",
        initial_delay_seconds: float = 60.0,
        sleep: Callable[[float], Awaitable[None]] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        # 启动时先校验 cleanup_time，避免配置错误到第一次调度才暴露
        parse_hhmm(cleanup_time, field="cleanup_time")
        self._service = service
        self._clock = clock
        self._tz = tz
        self._cleanup_time = cleanup_time
        self._initial_delay = max(0.0, float(initial_delay_seconds))
        self._sleep = sleep or asyncio.sleep
        self._logger = logger or _logger
        self._task: asyncio.Task[None] | None = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self) -> None:
        """在当前事件循环中启动后台任务（已启动则忽略）。"""
        if self.running:
            return
        loop = asyncio.get_running_loop()
        self._task = loop.create_task(self._run(), name="face-access-retention")

    async def stop(self) -> None:
        """取消后台任务并等待其退出（幂等）。"""
        task = self._task
        self._task = None
        if task is None:
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            try:
                await task
            except Exception as exc:  # noqa: BLE001 - 停止阶段仅记录，不向调用方抛出
                log_event(
                    self._logger,
                    logging.ERROR,
                    "retention_scheduler_stopped_with_error",
                    "保留期调度任务退出时发生异常",
                    error_type=type(exc).__name__,
                )

    async def _run(self) -> None:
        if self._initial_delay > 0:
            await self._sleep(self._initial_delay)
        while True:
            await self._run_once_safe()
            now = ensure_utc(self._clock.now())
            next_run = compute_next_run(now, self._tz, self._cleanup_time)
            delay = max(0.0, (next_run - now).total_seconds())
            log_event(
                self._logger,
                logging.INFO,
                "retention_scheduled",
                "已安排下一次保留期清理",
                next_run=next_run.astimezone(self._tz).isoformat(timespec="seconds"),
                delay_seconds=int(delay),
            )
            await self._sleep(delay)

    async def _run_once_safe(self) -> None:
        try:
            await self._service.run_once()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - 调度器兜底，异常不得终止循环
            log_event(
                self._logger,
                logging.ERROR,
                "retention_scheduler_failed",
                "保留期清理执行失败，将在下一个调度周期重试",
                error_type=type(exc).__name__,
            )


__all__ = ["RetentionScheduler", "compute_next_run"]
