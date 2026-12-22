"""底库快照与版本化重载（DESIGN 5.1 / 5.4 / 9.3）。

- :class:`GallerySnapshot`：不可变快照，含归一化模板矩阵（float32, N×dim）、
  人员映射（含停用人员，供权限判定返回 ``person_disabled``）与统计字段；
  构建时按当前 ``embedder_version`` 过滤并记录 ``skipped_model_mismatch``；
- :class:`GalleryManager`：启动时 :meth:`initialize` 构建快照；运行期按
  ``gallery_state.version`` 检测变化（轮询兜底或内部 HTTP 触发 :meth:`reload`）；
  只有版本不同或 ``force=True``/处于 stale 才重建；重建失败保留旧快照并标记
  ``stale=True``、记录 ERROR 日志与 ``last_error``，下次轮询继续重试。
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

import numpy as np

from face_access.application.ports import (
    Clock,
    FaceTemplateRepository,
    GalleryStateRepository,
    GalleryTemplateRecord,
)
from face_access.domain.enums import PersonStatus
from face_access.domain.errors import ValidationError
from face_access.domain.permission import AccessSchedule
from face_access.domain.person import PersonSnapshot
from face_access.domain.recognition import RecognitionResult, match_embedding_matrix
from face_access.infrastructure.db.embedding import decode_embedding
from face_access.infrastructure.logging_setup import log_event, redact_text

_LOGGER = logging.getLogger("face_access.inference.gallery")
_MIN_VECTOR_NORM = 1e-12


class GalleryBuildError(Exception):
    """底库快照构建失败（数据解码、人员快照校验或参数非法）。"""


class GalleryReloadError(Exception):
    """底库初始化在重试后仍失败。"""


def _validate_aware(value: datetime, name: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise GalleryBuildError(f"{name} 必须是带时区的 datetime")


def _person_snapshot_from_record(record: GalleryTemplateRecord) -> PersonSnapshot:
    try:
        status = PersonStatus(record.person_status)
    except ValueError as exc:
        raise GalleryBuildError(
            f"人员 {record.person_id!r} 状态非法：{record.person_status!r}"
        ) from exc
    try:
        schedules = tuple(
            AccessSchedule(
                weekdays_mask=item.weekdays_mask,
                start_minute=item.start_minute,
                end_minute=item.end_minute,
            )
            for item in record.schedules
        )
        return PersonSnapshot(
            person_id=record.person_id,
            person_no=record.person_no,
            name=record.person_name,
            status=status,
            valid_from=record.valid_from,
            valid_until=record.valid_until,
            schedules=schedules,
        )
    except (ValidationError, ValueError) as exc:
        raise GalleryBuildError(
            f"人员 {record.person_id!r} 快照数据非法：{exc}"
        ) from exc


@dataclass(frozen=True, eq=False)
class GallerySnapshot:
    """不可变底库快照。矩阵与人员映射均只读。"""

    version: int
    loaded_at: datetime
    embedder_version: str
    embedding_dim: int
    template_matrix: np.ndarray
    template_person_ids: tuple[str, ...]
    persons: Mapping[str, PersonSnapshot]
    template_count: int
    usable_template_count: int
    skipped_model_mismatch: int
    skipped_invalid: int

    @classmethod
    def build(
        cls,
        records: Iterable[GalleryTemplateRecord],
        *,
        version: int,
        embedder_version: str,
        embedding_dim: int,
        now: datetime,
        logger: logging.Logger | None = None,
    ) -> GallerySnapshot:
        """由仓储记录构建快照；人员快照非法等结构性错误抛 :class:`GalleryBuildError`。"""
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise GalleryBuildError(f"底库版本必须是非负整数，收到 {version!r}")
        if not isinstance(embedder_version, str) or not embedder_version.strip():
            raise GalleryBuildError("embedder_version 不能为空")
        if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or (
            embedding_dim <= 0
        ):
            raise GalleryBuildError(f"embedding_dim 必须为正整数，收到 {embedding_dim!r}")
        _validate_aware(now, "now")
        active_logger = logger if logger is not None else _LOGGER

        vectors: list[np.ndarray] = []
        person_ids: list[str] = []
        persons: dict[str, PersonSnapshot] = {}
        skipped_model_mismatch = 0
        skipped_invalid = 0

        for record in records:
            if record.embedder_version != embedder_version:
                skipped_model_mismatch += 1
                log_event(
                    active_logger,
                    logging.WARNING,
                    "gallery_template_skipped",
                    "模板 embedder_version 与当前模型不一致，已跳过",
                    template_id=record.template_id,
                    person_id=record.person_id,
                    reason="embedder_version_mismatch",
                    template_embedder_version=record.embedder_version,
                    current_embedder_version=embedder_version,
                )
                continue
            snapshot_person = _person_snapshot_from_record(record)
            existing = persons.get(record.person_id)
            if existing is not None and existing != snapshot_person:
                raise GalleryBuildError(
                    f"人员 {record.person_id!r} 的多条模板携带不一致的人员信息"
                )
            persons[record.person_id] = snapshot_person

            if record.embedding_dim != embedding_dim:
                skipped_invalid += 1
                log_event(
                    active_logger,
                    logging.WARNING,
                    "gallery_template_skipped",
                    "模板维度与当前模型不一致，已跳过",
                    template_id=record.template_id,
                    person_id=record.person_id,
                    reason="embedding_dim_mismatch",
                    template_embedding_dim=record.embedding_dim,
                    current_embedding_dim=embedding_dim,
                )
                continue
            try:
                raw = decode_embedding(record.embedding, record.embedding_dim)
            except Exception as exc:  # noqa: BLE001 - 单条坏数据跳过并记录
                skipped_invalid += 1
                log_event(
                    active_logger,
                    logging.WARNING,
                    "gallery_template_skipped",
                    "模板特征解码失败，已跳过",
                    template_id=record.template_id,
                    person_id=record.person_id,
                    reason="embedding_decode_failed",
                    error=redact_text(str(exc)),
                )
                continue
            vector = np.asarray(raw, dtype=np.float32).reshape(-1)
            if vector.size != embedding_dim:
                skipped_invalid += 1
                log_event(
                    active_logger,
                    logging.WARNING,
                    "gallery_template_skipped",
                    "模板特征维度不符，已跳过",
                    template_id=record.template_id,
                    person_id=record.person_id,
                    reason="embedding_dim_mismatch",
                )
                continue
            if not np.all(np.isfinite(vector)):
                skipped_invalid += 1
                log_event(
                    active_logger,
                    logging.WARNING,
                    "gallery_template_skipped",
                    "模板特征含 NaN/Inf，已跳过",
                    template_id=record.template_id,
                    person_id=record.person_id,
                    reason="embedding_non_finite",
                )
                continue
            norm = float(np.linalg.norm(vector.astype(np.float64)))
            if not np.isfinite(norm) or norm < _MIN_VECTOR_NORM:
                skipped_invalid += 1
                log_event(
                    active_logger,
                    logging.WARNING,
                    "gallery_template_skipped",
                    "模板特征模长过小，已跳过",
                    template_id=record.template_id,
                    person_id=record.person_id,
                    reason="embedding_zero_norm",
                )
                continue
            vectors.append((vector / norm).astype(np.float32))
            person_ids.append(record.person_id)

        if vectors:
            matrix = np.vstack(vectors).astype(np.float32, copy=False)
        else:
            matrix = np.empty((0, embedding_dim), dtype=np.float32)
        matrix.setflags(write=False)
        usable_count = len(person_ids)
        return cls(
            version=version,
            loaded_at=now,
            embedder_version=embedder_version,
            embedding_dim=embedding_dim,
            template_matrix=matrix,
            template_person_ids=tuple(person_ids),
            persons=MappingProxyType(persons),
            template_count=usable_count + skipped_invalid,
            usable_template_count=usable_count,
            skipped_model_mismatch=skipped_model_mismatch,
            skipped_invalid=skipped_invalid,
        )

    def match_embedding(
        self,
        embedding: Any,
        *,
        threshold: float,
        ambiguity_margin: float = 0.0,
    ) -> RecognitionResult:
        """用当前快照矩阵做开放集匹配（空底库恒为 STRANGER）。"""
        query = np.asarray(embedding, dtype=np.float32)
        if query.ndim != 1 or query.size != self.embedding_dim:
            raise GalleryBuildError(
                f"查询特征维度与底库不一致：期望 {self.embedding_dim}，实际 {query.shape}"
            )
        return match_embedding_matrix(
            query,
            self.template_matrix,
            self.template_person_ids,
            threshold=threshold,
            ambiguity_margin=ambiguity_margin,
        )

    def person(self, person_id: str | None) -> PersonSnapshot | None:
        if person_id is None:
            return None
        return self.persons.get(person_id)

    def summary(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "embedder_version": self.embedder_version,
            "loaded_at": self.loaded_at.isoformat(),
            "persons": len(self.persons),
            "template_count": self.template_count,
            "usable_template_count": self.usable_template_count,
            "skipped_model_mismatch": self.skipped_model_mismatch,
            "skipped_invalid": self.skipped_invalid,
        }


@runtime_checkable
class GalleryProvider(Protocol):
    """流水线依赖的最小底库接口（:class:`GalleryManager` 与测试替身均可实现）。"""

    def current(self) -> GallerySnapshot: ...


@dataclass(frozen=True, slots=True)
class GalleryStatus:
    version: int
    initialized: bool
    stale: bool
    persons: int
    template_count: int
    usable_template_count: int
    skipped_model_mismatch: int
    skipped_invalid: int
    loaded_at: datetime
    embedder_version: str
    embedding_dim: int
    last_error: str | None
    last_reload_duration_ms: float | None
    reload_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "initialized": self.initialized,
            "stale": self.stale,
            "persons": self.persons,
            "template_count": self.template_count,
            "usable_template_count": self.usable_template_count,
            "skipped_model_mismatch": self.skipped_model_mismatch,
            "skipped_invalid": self.skipped_invalid,
            "loaded_at": self.loaded_at.isoformat(),
            "embedder_version": self.embedder_version,
            "embedding_dim": self.embedding_dim,
            "last_error": self.last_error,
            "last_reload_duration_ms": self.last_reload_duration_ms,
            "reload_count": self.reload_count,
        }


@dataclass(frozen=True, slots=True)
class ReloadOutcome:
    snapshot: GallerySnapshot
    reloaded: bool
    duration_ms: float
    error: str | None
    stale: bool


class GalleryManager:
    """持有当前底库快照并按版本号原子重载。"""

    def __init__(
        self,
        templates: FaceTemplateRepository,
        gallery_state: GalleryStateRepository,
        *,
        embedder_version: str,
        embedding_dim: int,
        clock: Clock,
        logger: logging.Logger | None = None,
        poll_interval_seconds: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
        perf_counter: Callable[[], float] = time.perf_counter,
    ) -> None:
        if not isinstance(embedder_version, str) or not embedder_version.strip():
            raise ValueError("embedder_version 不能为空")
        if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or (
            embedding_dim <= 0
        ):
            raise ValueError("embedding_dim 必须为正整数")
        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds 必须大于 0")
        self._templates = templates
        self._gallery_state = gallery_state
        self._embedder_version = embedder_version.strip()
        self._embedding_dim = int(embedding_dim)
        self._clock = clock
        self._logger = logger if logger is not None else _LOGGER
        self._poll_interval_seconds = float(poll_interval_seconds)
        self._sleep = sleep
        self._perf_counter = perf_counter
        self._lock = threading.RLock()
        now = self._clock.now()
        self._snapshot = GallerySnapshot.build(
            (),
            version=0,
            embedder_version=self._embedder_version,
            embedding_dim=self._embedding_dim,
            now=now,
            logger=self._logger,
        )
        self._initialized = False
        self._stale = False
        self._last_error: str | None = None
        self._last_reload_duration_ms: float | None = None
        self._reload_count = 0

    # ------------------------------------------------------------------ 属性
    @property
    def embedder_version(self) -> str:
        return self._embedder_version

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def poll_interval_seconds(self) -> float:
        return self._poll_interval_seconds

    @property
    def initialized(self) -> bool:
        with self._lock:
            return self._initialized

    @property
    def stale(self) -> bool:
        with self._lock:
            return self._stale

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def current(self) -> GallerySnapshot:
        """返回当前快照引用（无锁读取，原子替换保证一致性）。"""
        return self._snapshot

    def status(self) -> GalleryStatus:
        with self._lock:
            snapshot = self._snapshot
            return GalleryStatus(
                version=snapshot.version,
                initialized=self._initialized,
                stale=self._stale,
                persons=len(snapshot.persons),
                template_count=snapshot.template_count,
                usable_template_count=snapshot.usable_template_count,
                skipped_model_mismatch=snapshot.skipped_model_mismatch,
                skipped_invalid=snapshot.skipped_invalid,
                loaded_at=snapshot.loaded_at,
                embedder_version=self._embedder_version,
                embedding_dim=self._embedding_dim,
                last_error=self._last_error,
                last_reload_duration_ms=self._last_reload_duration_ms,
                reload_count=self._reload_count,
            )

    # ------------------------------------------------------------------ 重载
    def reload(self, *, force: bool = False) -> ReloadOutcome:
        """按版本号检查并重载；运行期错误不抛出，保留旧快照并置 stale。"""
        with self._lock:
            start = self._perf_counter()
            db_version: int | None = None
            try:
                db_version = self._gallery_state.get_version()
                if (
                    not force
                    and self._initialized
                    and not self._stale
                    and db_version == self._snapshot.version
                ):
                    return ReloadOutcome(
                        snapshot=self._snapshot,
                        reloaded=False,
                        duration_ms=(self._perf_counter() - start) * 1000.0,
                        error=None,
                        stale=self._stale,
                    )
                records = self._templates.list_all_usable()
                new_snapshot = GallerySnapshot.build(
                    records,
                    version=db_version,
                    embedder_version=self._embedder_version,
                    embedding_dim=self._embedding_dim,
                    now=self._clock.now(),
                    logger=self._logger,
                )
            except Exception as exc:  # noqa: BLE001 - 重载失败保留旧快照
                duration_ms = (self._perf_counter() - start) * 1000.0
                error_text = redact_text(str(exc)) or exc.__class__.__name__
                self._stale = True
                self._last_error = error_text
                self._last_reload_duration_ms = duration_ms
                log_event(
                    self._logger,
                    logging.ERROR,
                    "gallery_reload_failed",
                    "底库重载失败，保留旧快照并标记 stale",
                    error=error_text,
                    error_type=exc.__class__.__name__,
                    previous_version=self._snapshot.version,
                    attempted_version=db_version,
                    stale=True,
                    duration_ms=round(duration_ms, 3),
                    initialized=self._initialized,
                )
                return ReloadOutcome(
                    snapshot=self._snapshot,
                    reloaded=False,
                    duration_ms=duration_ms,
                    error=error_text,
                    stale=True,
                )

            duration_ms = (self._perf_counter() - start) * 1000.0
            self._snapshot = new_snapshot
            self._initialized = True
            self._stale = False
            self._last_error = None
            self._last_reload_duration_ms = duration_ms
            self._reload_count += 1
            log_event(
                self._logger,
                logging.INFO,
                "gallery_reloaded",
                "底库快照已重载",
                version=new_snapshot.version,
                persons=len(new_snapshot.persons),
                templates=new_snapshot.template_count,
                usable_templates=new_snapshot.usable_template_count,
                skipped_model_mismatch=new_snapshot.skipped_model_mismatch,
                skipped_invalid=new_snapshot.skipped_invalid,
                embedder_version=new_snapshot.embedder_version,
                duration_ms=round(duration_ms, 3),
            )
            return ReloadOutcome(
                snapshot=new_snapshot,
                reloaded=True,
                duration_ms=duration_ms,
                error=None,
                stale=False,
            )

    def initialize(self, *, max_attempts: int = 3, retry_delay_s: float = 0.5) -> GallerySnapshot:
        """启动期构建底库快照；失败按 ``retry_delay_s`` 重试，仍失败抛 ``GalleryReloadError``。"""
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
            raise ValueError("max_attempts 必须为正整数")
        if retry_delay_s < 0:
            raise ValueError("retry_delay_s 不能为负数")
        last_error: str | None = None
        for attempt in range(1, max_attempts + 1):
            outcome = self.reload(force=True)
            if not outcome.stale and outcome.error is None:
                return outcome.snapshot
            last_error = outcome.error
            if attempt < max_attempts:
                log_event(
                    self._logger,
                    logging.WARNING,
                    "gallery_init_retry",
                    "底库初始化失败，稍后重试",
                    attempt=attempt,
                    max_attempts=max_attempts,
                    retry_delay_s=retry_delay_s,
                    error=last_error,
                )
                self._sleep(retry_delay_s)
        raise GalleryReloadError(
            f"底库初始化失败（已尝试 {max_attempts} 次）：{last_error or '未知错误'}"
        )

    def poll_forever(
        self,
        stop_event: threading.Event,
        *,
        interval_seconds: float | None = None,
    ) -> None:
        """后台轮询循环（兜底路径）；``stop_event`` 置位后在间隔内退出。"""
        interval = (
            self._poll_interval_seconds if interval_seconds is None else float(interval_seconds)
        )
        if interval <= 0:
            raise ValueError("interval_seconds 必须大于 0")
        while not stop_event.is_set():
            if stop_event.wait(interval):
                break
            try:
                self.reload(force=False)
            except Exception as exc:  # noqa: BLE001 - 后台线程不得因单次异常退出
                log_event(
                    self._logger,
                    logging.ERROR,
                    "gallery_poll_failed",
                    "底库轮询发生未预期异常",
                    error=redact_text(str(exc)),
                    error_type=exc.__class__.__name__,
                )


__all__ = [
    "GalleryBuildError",
    "GalleryManager",
    "GalleryProvider",
    "GalleryReloadError",
    "GallerySnapshot",
    "GalleryStatus",
    "ReloadOutcome",
]
