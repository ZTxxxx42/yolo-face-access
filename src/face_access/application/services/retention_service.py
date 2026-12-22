"""数据保留期清理用例（DESIGN 3.6 / 10.2）。

每次运行按以下顺序分项执行（每项独立捕获异常，失败不阻断其余项）：

1. 过期抓拍图：``occurred_at < snapshots_cutoff`` 且仍为 ``stored`` 的事件，先删除文件
   （文件缺失或路径非法也视为成功），再把事件置为 ``expired`` 并清空 ``snapshot_path``；
2. 孤儿文件：``snapshots/`` 下未被任何事件 ``snapshot_path`` 引用且 ``mtime`` 早于
   ``orphan_cutoff`` 的文件；
3. 过期事件：``occurred_at < events_cutoff`` 分批删除；
4. 过期/已撤销会话：分批删除（截止时间取当前时刻，略积极但无害）。

所有时间由 ``Clock`` 提供并统一换算为 UTC；批间短暂等待当前线程，避免长时间占用
SQLite 写锁。清理核心为同步阻塞实现，``run_once`` / ``run_once_or_conflict`` 通过
``asyncio.to_thread`` 在线程池中执行，不阻塞事件循环。
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime

from face_access.application.ports import (
    AdminSessionRepository,
    Clock,
    EventRepository,
    InvalidPathError,
    MediaStore,
    MediaStoreError,
)
from face_access.application.services.errors import RetentionAlreadyRunningError
from face_access.application.services.protocols import SnapshotMaintenance
from face_access.application.services.time_utils import ensure_utc
from face_access.domain.retention import (
    RetentionCutoffs,
    RetentionPolicy,
    compute_retention_cutoffs,
)

_logger = logging.getLogger("face_access.retention")

#: 仓储单次批处理上限（与仓储 _validate_batch_size 一致）
_REPO_MAX_BATCH = 500


async def _await_any(awaitable: Awaitable[object]) -> object:
    """在独立事件循环中等待注入的异步 sleep（兼容旧的测试注入）。"""
    return await awaitable


@dataclass(frozen=True, slots=True)
class RetentionSummary:
    """单次保留期清理的统计摘要（供 ``/api/system/status`` 展示）。"""

    started_at: datetime
    finished_at: datetime
    duration_ms: int
    snapshots_expired: int = 0
    orphan_files_deleted: int = 0
    events_deleted: int = 0
    sessions_deleted: int = 0
    errors: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "finished_at": self.finished_at.isoformat(timespec="seconds"),
            "duration_ms": self.duration_ms,
            "snapshots_expired": self.snapshots_expired,
            "orphan_files_deleted": self.orphan_files_deleted,
            "events_deleted": self.events_deleted,
            "sessions_deleted": self.sessions_deleted,
            "errors": self.errors,
        }


class RetentionService:
    """保留期清理服务（可被调度器定时调用，也可手动触发）。"""

    def __init__(
        self,
        *,
        event: EventRepository,
        admin_session: AdminSessionRepository,
        media: MediaStore,
        snapshot_maintenance: SnapshotMaintenance,
        clock: Clock,
        policy: RetentionPolicy,
        batch_size: int = 500,
        batch_delay_seconds: float = 0.05,
        sleep: Callable[[float], Awaitable[None] | None] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._event = event
        self._admin_session = admin_session
        self._media = media
        self._maintenance = snapshot_maintenance
        self._clock = clock
        self._policy = policy
        self._batch_size = max(1, min(int(batch_size), _REPO_MAX_BATCH))
        self._batch_delay = max(0.0, float(batch_delay_seconds))
        self._sleep = sleep or time.sleep
        self._logger = logger or _logger
        # 互斥锁跨事件循环/线程有效：定时任务串行等待，手动触发非阻塞获取失败即 409
        self._run_lock = threading.Lock()
        self._last_run_at: datetime | None = None
        self._last_summary: dict[str, object] | None = None

    # ------------------------------------------------------------------
    # 状态
    # ------------------------------------------------------------------
    @property
    def last_run_at(self) -> datetime | None:
        return self._last_run_at

    @property
    def last_summary(self) -> dict[str, object] | None:
        return self._last_summary

    # ------------------------------------------------------------------
    # 执行
    # ------------------------------------------------------------------
    async def run_once(self) -> RetentionSummary:
        """执行一次完整清理并返回摘要（并发调用串行化，等待前一次结束）。"""
        return await asyncio.to_thread(self._execute, wait=True)

    async def run_once_or_conflict(self) -> RetentionSummary:
        """手动触发入口：已有清理正在运行时立即抛 409，不等待。"""
        return await asyncio.to_thread(self._execute, wait=False)

    def _execute(self, *, wait: bool) -> RetentionSummary:
        if wait:
            self._run_lock.acquire()
        elif not self._run_lock.acquire(blocking=False):
            raise RetentionAlreadyRunningError()
        try:
            return self._run_locked()
        finally:
            self._run_lock.release()

    def _run_locked(self) -> RetentionSummary:
        started_at = ensure_utc(self._clock.now())
        cutoffs = compute_retention_cutoffs(
            started_at,
            events_days=self._policy.events_days,
            snapshots_days=self._policy.snapshots_days,
            orphan_grace_hours=self._policy.orphan_grace_hours,
        )
        counters = {
            "snapshots_expired": 0,
            "orphan_files_deleted": 0,
            "events_deleted": 0,
            "sessions_deleted": 0,
            "errors": 0,
        }
        self._logger.info(
            "保留期清理开始",
            extra={
                "event": "retention_started",
                "events_days": self._policy.events_days,
                "snapshots_days": self._policy.snapshots_days,
                "orphan_grace_hours": self._policy.orphan_grace_hours,
            },
        )

        self._run_stage(
            "expired_snapshots", counters, lambda: self._clean_expired_snapshots(cutoffs)
        )
        self._run_stage("orphan_files", counters, lambda: self._clean_orphan_files(cutoffs))
        self._run_stage(
            "expired_events", counters, lambda: self._delete_expired_events(cutoffs)
        )
        self._run_stage(
            "expired_sessions", counters, lambda: self._delete_expired_sessions(started_at)
        )

        finished_at = ensure_utc(self._clock.now())
        duration_ms = max(0, int((finished_at - started_at).total_seconds() * 1000))
        summary = RetentionSummary(
            started_at=started_at,
            finished_at=finished_at,
            duration_ms=duration_ms,
            snapshots_expired=counters["snapshots_expired"],
            orphan_files_deleted=counters["orphan_files_deleted"],
            events_deleted=counters["events_deleted"],
            sessions_deleted=counters["sessions_deleted"],
            errors=counters["errors"],
        )
        self._last_run_at = started_at
        self._last_summary = summary.to_dict()
        self._logger.info(
            "保留期清理完成",
            extra={
                "event": "retention_run_finished",
                "duration_ms": duration_ms,
                "snapshots_expired": summary.snapshots_expired,
                "orphan_files_deleted": summary.orphan_files_deleted,
                "events_deleted": summary.events_deleted,
                "sessions_deleted": summary.sessions_deleted,
                "errors": summary.errors,
            },
        )
        return summary

    def _run_stage(
        self,
        stage: str,
        counters: dict[str, int],
        operation: Callable[[], dict[str, int]],
    ) -> None:
        try:
            result = operation()
        except Exception as exc:  # noqa: BLE001 - 单项失败不得影响其余清理
            counters["errors"] += 1
            self._logger.error(
                "保留期清理阶段失败",
                extra={
                    "event": "retention_stage_failed",
                    "stage": stage,
                    "error_type": type(exc).__name__,
                },
            )
            return
        for key, value in result.items():
            counters[key] += value

    def _yield(self) -> None:
        if self._batch_delay > 0:
            result = self._sleep(self._batch_delay)
            if inspect.isawaitable(result):
                asyncio.run(_await_any(result))

    # ------------------------------------------------------------------
    # 阶段 1：过期抓拍图
    # ------------------------------------------------------------------
    def _clean_expired_snapshots(self, cutoffs: RetentionCutoffs) -> dict[str, int]:
        expired_count = 0
        errors = 0
        limit = self._batch_size
        while True:
            candidates = self._event.list_snapshot_cleanup_candidates(
                cutoffs.snapshots_cutoff, limit=limit
            )
            if not candidates:
                break
            expired_ids: list[str] = []
            for candidate in candidates:
                try:
                    self._media.delete(candidate.snapshot_path)
                except InvalidPathError:
                    # 非法路径不可能存在合法文件，按已清理处理
                    expired_ids.append(candidate.event_id)
                except MediaStoreError as exc:
                    errors += 1
                    self._logger.warning(
                        "删除过期抓拍图失败",
                        extra={
                            "event": "snapshot_delete_failed",
                            "event_id": candidate.event_id,
                            "error_type": type(exc).__name__,
                        },
                    )
                    continue
                else:
                    expired_ids.append(candidate.event_id)

            if not expired_ids:
                # 本批全部失败，避免死循环；留待下次运行重试
                break
            self._event.mark_snapshots_expired(expired_ids)
            self._maintenance.clear_snapshot_paths(expired_ids)
            expired_count += len(expired_ids)
            if len(candidates) < limit:
                break
            self._yield()
        return {"snapshots_expired": expired_count, "errors": errors}

    # ------------------------------------------------------------------
    # 阶段 2：孤儿文件
    # ------------------------------------------------------------------
    def _clean_orphan_files(self, cutoffs: RetentionCutoffs) -> dict[str, int]:
        deleted_count = 0
        errors = 0
        referenced = self._maintenance.referenced_snapshot_paths()
        files = self._media.list_files("snapshots/")
        for index, info in enumerate(files):
            if info.rel_path in referenced:
                continue
            if ensure_utc(info.mtime) >= cutoffs.orphan_cutoff:
                continue
            try:
                deleted = self._media.delete(info.rel_path)
            except MediaStoreError as exc:
                errors += 1
                self._logger.warning(
                    "删除孤儿抓拍图失败",
                    extra={
                        "event": "orphan_file_delete_failed",
                        "error_type": type(exc).__name__,
                    },
                )
                continue
            if deleted:
                deleted_count += 1
            if self._batch_delay > 0 and index and index % self._batch_size == 0:
                self._yield()
        if errors:
            self._logger.warning(
                "孤儿文件清理存在失败项",
                extra={"event": "orphan_cleanup_partial", "errors": errors},
            )
        return {"orphan_files_deleted": deleted_count, "errors": errors}

    # ------------------------------------------------------------------
    # 阶段 3：过期事件
    # ------------------------------------------------------------------
    def _delete_expired_events(self, cutoffs: RetentionCutoffs) -> dict[str, int]:
        deleted = 0
        while True:
            batch_deleted = self._event.delete_before(
                cutoffs.events_cutoff, batch_size=self._batch_size
            )
            if batch_deleted <= 0:
                break
            deleted += batch_deleted
            if batch_deleted < self._batch_size:
                break
            self._yield()
        return {"events_deleted": deleted}

    # ------------------------------------------------------------------
    # 阶段 4：过期/已撤销会话
    # ------------------------------------------------------------------
    def _delete_expired_sessions(self, now: datetime) -> dict[str, int]:
        deleted = 0
        while True:
            batch_deleted = self._admin_session.delete_expired(
                now, batch_size=self._batch_size
            )
            if batch_deleted <= 0:
                break
            deleted += batch_deleted
            if batch_deleted < self._batch_size:
                break
            self._yield()
        return {"sessions_deleted": deleted}


__all__ = ["RetentionService", "RetentionSummary"]
