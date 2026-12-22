"""通行权限规则：每日时段值对象与纯函数权限判定（DESIGN 5.4）。

时间规则：
- 有效期按本地自然日判断，含边界日；
- 每日时段左闭右开 ``[start_minute, end_minute)``；
- ``end_minute < start_minute`` 表示跨午夜，``weekdays_mask`` 指时段“开始那天”的星期几；
- 多条时段规则取并集；无规则表示全天可通行；
- 校验顺序：停用状态 > 有效期 > 每日时段。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, tzinfo
from typing import Protocol, runtime_checkable

from face_access.domain.enums import PersonStatus, ReasonCode
from face_access.domain.errors import ValidationError

MINUTES_PER_DAY = 1440
MAX_WEEKDAYS_MASK = 0b111_1111
MAX_SCHEDULES_PER_PERSON = 50


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def weekdays_to_mask(weekdays: Iterable[int]) -> int:
    """把 ISO 星期（1=周一 … 7=周日）集合转换为位掩码（bit0=周一 … bit6=周日）。"""
    mask = 0
    for day in weekdays:
        if not _is_int(day) or not 1 <= day <= 7:
            raise ValidationError(
                f"星期必须在 1~7 之间（1=周一，7=周日），收到 {day!r}",
                field="weekdays_mask",
            )
        mask |= 1 << (day - 1)
    return mask


def mask_to_weekdays(mask: int) -> tuple[int, ...]:
    """把位掩码还原为 ISO 星期元组。"""
    if not _is_int(mask) or not 1 <= mask <= MAX_WEEKDAYS_MASK:
        raise ValidationError(
            f"weekdays_mask 必须在 1~127 之间，收到 {mask!r}",
            field="weekdays_mask",
        )
    return tuple(day for day in range(1, 8) if mask & (1 << (day - 1)))


def format_minute(minute: int) -> str:
    """把当日分钟数格式化为 ``HH:MM``。"""
    if not _is_int(minute) or not 0 <= minute < MINUTES_PER_DAY:
        raise ValueError(f"minute 必须在 0~1439 之间，收到 {minute!r}")
    return f"{minute // 60:02d}:{minute % 60:02d}"


def _has_weekday(mask: int, weekday: int) -> bool:
    return bool(mask & (1 << (weekday - 1)))


@dataclass(frozen=True)
class AccessSchedule:
    """单条每日可通行时段规则。

    ``weekdays_mask``：bit0=周一 … bit6=周日；
    ``start_minute`` / ``end_minute``：当日分钟数 0~1439，且不能相等；
    ``start_minute > end_minute`` 表示跨午夜时段（结束于次日 ``end_minute``）。
    """

    weekdays_mask: int
    start_minute: int
    end_minute: int

    def __post_init__(self) -> None:
        if not _is_int(self.weekdays_mask) or not 1 <= self.weekdays_mask <= MAX_WEEKDAYS_MASK:
            raise ValidationError(
                f"weekdays_mask 必须在 1~127 之间，收到 {self.weekdays_mask!r}",
                field="weekdays_mask",
            )
        if not _is_int(self.start_minute) or not 0 <= self.start_minute < MINUTES_PER_DAY:
            raise ValidationError(
                f"start_minute 必须在 0~1439 之间，收到 {self.start_minute!r}",
                field="start_minute",
            )
        if not _is_int(self.end_minute) or not 0 <= self.end_minute < MINUTES_PER_DAY:
            raise ValidationError(
                f"end_minute 必须在 0~1439 之间，收到 {self.end_minute!r}",
                field="end_minute",
            )
        if self.start_minute == self.end_minute:
            raise ValidationError("start_minute 与 end_minute 不能相等", field="end_minute")

    @classmethod
    def from_weekdays(
        cls,
        weekdays: Iterable[int],
        start_minute: int,
        end_minute: int,
    ) -> AccessSchedule:
        """由 ISO 星期集合构造规则。"""
        return cls(
            weekdays_mask=weekdays_to_mask(weekdays),
            start_minute=start_minute,
            end_minute=end_minute,
        )

    def weekdays(self) -> tuple[int, ...]:
        """返回规则覆盖的 ISO 星期元组。"""
        return mask_to_weekdays(self.weekdays_mask)

    @property
    def is_overnight(self) -> bool:
        """是否跨午夜。"""
        return self.start_minute > self.end_minute

    def matches(self, weekday: int, minute: int) -> bool:
        """判断某 ISO 星期（1~7）与当日分钟（0~1439）是否落在时段内（左闭右开）。"""
        if not _is_int(weekday) or not 1 <= weekday <= 7:
            raise ValueError(f"weekday 必须在 1~7 之间，收到 {weekday!r}")
        if not _is_int(minute) or not 0 <= minute < MINUTES_PER_DAY:
            raise ValueError(f"minute 必须在 0~1439 之间，收到 {minute!r}")

        if not self.is_overnight:
            return (
                _has_weekday(self.weekdays_mask, weekday)
                and self.start_minute <= minute < self.end_minute
            )

        # 跨午夜：当天 start 之后属于本周的规则；次日 end 之前属于“前一天”的规则。
        if minute >= self.start_minute:
            return _has_weekday(self.weekdays_mask, weekday)
        if minute < self.end_minute:
            previous_weekday = (weekday - 2) % 7 + 1
            return _has_weekday(self.weekdays_mask, previous_weekday)
        return False


def validate_schedules(schedules: Sequence[AccessSchedule]) -> None:
    """校验单个人员的时段规则数量上限（DESIGN 4.2：最多 50 条）。"""
    if len(schedules) > MAX_SCHEDULES_PER_PERSON:
        raise ValidationError(
            f"单个人员最多允许 {MAX_SCHEDULES_PER_PERSON} 条时段规则，收到 {len(schedules)} 条",
            field="schedules",
        )
    for schedule in schedules:
        if not isinstance(schedule, AccessSchedule):
            raise ValidationError("时段规则必须是 AccessSchedule", field="schedules")


@runtime_checkable
class PermissionSubject(Protocol):
    """权限判定所需的最小人员视图（Person 或 PersonSnapshot 均满足）。

    若对象额外带有 ``schedules`` 属性，则在没有显式传入 ``schedules`` 时使用它；
    没有该属性的对象（如 Person 实体）视为无时段限制（全天可通行）。
    """

    status: PersonStatus
    valid_from: date | None
    valid_until: date | None


@dataclass(frozen=True)
class PermissionResult:
    """权限判定结果。"""

    allowed: bool
    reason_code: ReasonCode


def _require_aware(value: datetime, name: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} 必须是带时区的 datetime")


def to_local_datetime(now_utc: datetime, tz: tzinfo) -> datetime:
    """把带时区的时间转换为指定时区的本地时间（纯计算，不读取系统时钟）。"""
    if tz is None:
        raise ValueError("tz 不能为空")
    _require_aware(now_utc, "now_utc")
    return now_utc.astimezone(tz)


def evaluate_permission(
    person: PermissionSubject,
    now_local: datetime,
    *,
    schedules: Sequence[AccessSchedule] | None = None,
) -> PermissionResult:
    """纯函数权限判定。

    :param person: 人员实体或人员快照（需有 status / valid_from / valid_until）；
    :param now_local: 带时区的本地时间（调用方通过 ``to_local_datetime`` 转换）；
    :param schedules: 可选显式时段规则；为 None 时使用 ``person.schedules``（若有），
        否则视为无时段限制。
    """
    _require_aware(now_local, "now_local")

    if person.status != PersonStatus.ACTIVE:
        return PermissionResult(allowed=False, reason_code=ReasonCode.PERSON_DISABLED)

    local_date = now_local.date()
    if person.valid_from is not None and local_date < person.valid_from:
        return PermissionResult(
            allowed=False, reason_code=ReasonCode.PERMISSION_NOT_YET_VALID
        )
    if person.valid_until is not None and local_date > person.valid_until:
        return PermissionResult(allowed=False, reason_code=ReasonCode.PERMISSION_EXPIRED)

    if schedules is not None:
        effective_schedules: Sequence[AccessSchedule] = schedules
    else:
        effective_schedules = getattr(person, "schedules", ())
    if not effective_schedules:
        return PermissionResult(allowed=True, reason_code=ReasonCode.ALLOWED)

    weekday = local_date.isoweekday()
    minute = now_local.hour * 60 + now_local.minute
    if any(schedule.matches(weekday, minute) for schedule in effective_schedules):
        return PermissionResult(allowed=True, reason_code=ReasonCode.ALLOWED)
    return PermissionResult(allowed=False, reason_code=ReasonCode.OUT_OF_SCHEDULE)
