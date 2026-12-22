"""数据保留期截止计算（DESIGN 3.6 / config.retention / 10.2）。

- 事件保留 ``events_days`` 天：``events_at < now_utc - events_days`` 可清理；
- 抓拍图保留 ``snapshots_days`` 天：``created_at < now_utc - snapshots_days`` 可清理；
- 孤儿文件（无事件记录引用的文件）宽限 ``orphan_grace_hours`` 小时：
  ``mtime < now_utc - orphan_grace_hours`` 可清理；
- 约束：``1 <= snapshots_days <= events_days``，``orphan_grace_hours >= 0``；
- 所有截止时间统一为 UTC，时间由调用方传入。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from face_access.domain.errors import ValidationError

DEFAULT_EVENTS_DAYS = 90
DEFAULT_SNAPSHOTS_DAYS = 30
DEFAULT_ORPHAN_GRACE_HOURS = 24.0


def _validate_days(value: object, field: str, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{label}必须是整数天数，收到 {value!r}", field=field)
    if value < 1:
        raise ValidationError(f"{label}必须 ≥ 1 天，收到 {value}", field=field)
    return value


def _validate_grace_hours(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(
            f"孤儿文件宽限小时数必须是数值，收到 {value!r}", field="orphan_grace_hours"
        )
    grace = float(value)
    if not math.isfinite(grace):
        raise ValidationError(
            f"孤儿文件宽限小时数必须是有限数值，收到 {value!r}", field="orphan_grace_hours"
        )
    if grace < 0:
        raise ValidationError(
            f"孤儿文件宽限小时数不能为负数，收到 {value!r}", field="orphan_grace_hours"
        )
    return grace


def validate_retention_policy(
    events_days: int,
    snapshots_days: int,
    orphan_grace_hours: float = DEFAULT_ORPHAN_GRACE_HOURS,
) -> None:
    """校验保留期参数的关系约束（不满足时抛出 ValidationError）。"""
    _validate_days(events_days, "events_days", "事件保留天数")
    _validate_days(snapshots_days, "snapshots_days", "抓拍图保留天数")
    if snapshots_days > events_days:
        raise ValidationError(
            f"抓拍图保留天数（{snapshots_days}）不能大于事件保留天数（{events_days}）",
            field="snapshots_days",
        )
    _validate_grace_hours(orphan_grace_hours)


@dataclass(frozen=True)
class RetentionPolicy:
    """保留期策略配置（默认值与 config.retention 一致）。"""

    events_days: int = DEFAULT_EVENTS_DAYS
    snapshots_days: int = DEFAULT_SNAPSHOTS_DAYS
    orphan_grace_hours: float = DEFAULT_ORPHAN_GRACE_HOURS

    def __post_init__(self) -> None:
        validate_retention_policy(
            self.events_days, self.snapshots_days, self.orphan_grace_hours
        )
        object.__setattr__(
            self, "orphan_grace_hours", float(self.orphan_grace_hours)
        )


@dataclass(frozen=True)
class RetentionCutoffs:
    """保留期截止时间（全部为 UTC datetime）。"""

    now_utc: datetime
    events_cutoff: datetime
    snapshots_cutoff: datetime
    orphan_cutoff: datetime


def _require_aware(value: datetime, name: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} 必须是带时区的 datetime")


def compute_retention_cutoffs(
    now_utc: datetime,
    *,
    events_days: int = DEFAULT_EVENTS_DAYS,
    snapshots_days: int = DEFAULT_SNAPSHOTS_DAYS,
    orphan_grace_hours: float = DEFAULT_ORPHAN_GRACE_HOURS,
) -> RetentionCutoffs:
    """计算三类清理截止时间（严格早于截止时间的数据可清理）。"""
    _require_aware(now_utc, "now_utc")
    validate_retention_policy(events_days, snapshots_days, orphan_grace_hours)

    utc_now = now_utc.astimezone(UTC)
    return RetentionCutoffs(
        now_utc=utc_now,
        events_cutoff=utc_now - timedelta(days=events_days),
        snapshots_cutoff=utc_now - timedelta(days=snapshots_days),
        orphan_cutoff=utc_now - timedelta(hours=float(orphan_grace_hours)),
    )


__all__ = [
    "DEFAULT_EVENTS_DAYS",
    "DEFAULT_ORPHAN_GRACE_HOURS",
    "DEFAULT_SNAPSHOTS_DAYS",
    "RetentionCutoffs",
    "RetentionPolicy",
    "compute_retention_cutoffs",
    "validate_retention_policy",
]
