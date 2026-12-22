"""权限判定领域测试（DESIGN 5.4 / 10.2）。"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from face_access.domain.enums import PersonStatus, ReasonCode
from face_access.domain.errors import ValidationError
from face_access.domain.permission import (
    MAX_SCHEDULES_PER_PERSON,
    AccessSchedule,
    PermissionResult,
    evaluate_permission,
    format_minute,
    mask_to_weekdays,
    to_local_datetime,
    validate_schedules,
    weekdays_to_mask,
)
from face_access.domain.person import Person, PersonSnapshot

SHANGHAI = ZoneInfo("Asia/Shanghai")
UTC = UTC


def _snapshot(
    *,
    status: PersonStatus = PersonStatus.ACTIVE,
    valid_from: date | None = None,
    valid_until: date | None = None,
    schedules: tuple[AccessSchedule, ...] = (),
) -> PersonSnapshot:
    return PersonSnapshot(
        person_id="p-001",
        person_no="E001",
        name="张三",
        status=status,
        valid_from=valid_from,
        valid_until=valid_until,
        schedules=schedules,
    )


def _local(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=SHANGHAI)


# --- AccessSchedule 值对象 ---


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"weekdays_mask": 0, "start_minute": 0, "end_minute": 60}, "weekdays_mask"),
        ({"weekdays_mask": 128, "start_minute": 0, "end_minute": 60}, "weekdays_mask"),
        ({"weekdays_mask": 1, "start_minute": -1, "end_minute": 60}, "start_minute"),
        ({"weekdays_mask": 1, "start_minute": 1440, "end_minute": 60}, "start_minute"),
        ({"weekdays_mask": 1, "start_minute": 0, "end_minute": -1}, "end_minute"),
        ({"weekdays_mask": 1, "start_minute": 0, "end_minute": 1440}, "end_minute"),
        ({"weekdays_mask": 1, "start_minute": 480, "end_minute": 480}, "end_minute"),
    ],
)
def test_schedule_validation_rejects_invalid_values(kwargs: dict[str, int], field: str) -> None:
    with pytest.raises(ValidationError) as excinfo:
        AccessSchedule(**kwargs)
    assert excinfo.value.field == field


@pytest.mark.parametrize("weekdays", [[0], [8], [-1]])
def test_from_weekdays_rejects_out_of_range_days(weekdays: list[int]) -> None:
    with pytest.raises(ValidationError) as excinfo:
        AccessSchedule.from_weekdays(weekdays, 480, 1080)
    assert excinfo.value.field == "weekdays_mask"


def test_weekday_mask_roundtrip() -> None:
    assert weekdays_to_mask([1, 2, 3, 4, 5]) == 0b0011111
    assert weekdays_to_mask([1, 7]) == 0b1000001
    assert mask_to_weekdays(0b0011111) == (1, 2, 3, 4, 5)
    assert mask_to_weekdays(0b1000001) == (1, 7)
    assert mask_to_weekdays(127) == (1, 2, 3, 4, 5, 6, 7)


def test_schedule_from_weekdays_and_is_overnight() -> None:
    daytime = AccessSchedule.from_weekdays([1, 2, 3, 4, 5], 8 * 60, 18 * 60)
    assert daytime.weekdays_mask == 31
    assert daytime.is_overnight is False
    night = AccessSchedule.from_weekdays([1], 22 * 60, 2 * 60)
    assert night.weekdays_mask == 1
    assert night.is_overnight is True


def test_normal_schedule_is_left_closed_right_open() -> None:
    schedule = AccessSchedule.from_weekdays([1], 8 * 60, 18 * 60)  # 周一
    assert schedule.matches(1, 8 * 60 - 1) is False
    assert schedule.matches(1, 8 * 60) is True
    assert schedule.matches(1, 18 * 60 - 1) is True
    assert schedule.matches(1, 18 * 60) is False
    assert schedule.matches(2, 10 * 60) is False  # 周二不在掩码内


def test_overnight_schedule_matches_next_day_early_morning() -> None:
    # 仅周一：周一 22:00 ~ 周二 02:00
    schedule = AccessSchedule.from_weekdays([1], 22 * 60, 2 * 60)
    assert schedule.matches(1, 21 * 60 + 59) is False
    assert schedule.matches(1, 22 * 60) is True
    assert schedule.matches(1, 23 * 60 + 59) is True
    assert schedule.matches(2, 0) is True
    assert schedule.matches(2, 2 * 60 - 1) is True
    assert schedule.matches(2, 2 * 60) is False
    assert schedule.matches(2, 22 * 60) is False  # 周二 22:00 属于周二自己的规则
    assert schedule.matches(7, 23 * 60) is False  # 周日 23:00 不在范围内
    assert schedule.matches(1, 1 * 60) is False  # 周一凌晨不属于周一晚上的规则


def test_overnight_schedule_sunday_spans_to_monday() -> None:
    schedule = AccessSchedule.from_weekdays([7], 22 * 60, 2 * 60)
    assert schedule.matches(7, 23 * 60) is True
    assert schedule.matches(1, 1 * 60) is True  # 周一凌晨承接周日
    assert schedule.matches(1, 2 * 60) is False


def test_overnight_schedule_adjacent_weekdays_union() -> None:
    schedule = AccessSchedule.from_weekdays([1, 2], 22 * 60, 2 * 60)
    assert schedule.matches(2, 1 * 60) is True  # 周一夜段延续
    assert schedule.matches(2, 22 * 60) is True  # 周二自己的夜段
    assert schedule.matches(3, 1 * 60) is True


def test_validate_schedules_limits_count() -> None:
    schedule = AccessSchedule(weekdays_mask=1, start_minute=480, end_minute=1080)
    validate_schedules([schedule] * MAX_SCHEDULES_PER_PERSON)
    with pytest.raises(ValidationError) as excinfo:
        validate_schedules([schedule] * (MAX_SCHEDULES_PER_PERSON + 1))
    assert excinfo.value.field == "schedules"


def test_format_minute() -> None:
    assert format_minute(0) == "00:00"
    assert format_minute(8 * 60 + 5) == "08:05"
    assert format_minute(1439) == "23:59"
    with pytest.raises(ValueError):
        format_minute(1440)


# --- 时区转换 ---


def test_to_local_datetime_shanghai_from_utc() -> None:
    utc_dt = datetime(2026, 3, 1, 0, 30, tzinfo=UTC)
    local = to_local_datetime(utc_dt, SHANGHAI)
    assert local.hour == 8
    assert local.minute == 30
    assert local.date() == date(2026, 3, 1)
    assert local.utcoffset() == timedelta(hours=8)


def test_to_local_datetime_rejects_naive_or_missing_tz() -> None:
    with pytest.raises(ValueError):
        to_local_datetime(datetime(2026, 3, 1, 0, 30), SHANGHAI)
    with pytest.raises(ValueError):
        to_local_datetime(datetime(2026, 3, 1, 0, 30, tzinfo=UTC), None)  # type: ignore[arg-type]


# --- evaluate_permission ---


def test_evaluate_requires_timezone_aware_time() -> None:
    person = _snapshot()
    with pytest.raises(ValueError):
        evaluate_permission(person, datetime(2026, 3, 1, 10, 0))


def test_no_schedule_means_24h_allowed() -> None:
    person = _snapshot()
    result = evaluate_permission(person, _local(2026, 3, 1, 3, 17))
    assert result == PermissionResult(allowed=True, reason_code=ReasonCode.ALLOWED)


def test_person_entity_without_schedules_is_allowed_24h() -> None:
    person = Person.create(id="p-001", person_no="E001", name="张三", now=_local(2026, 1, 1, 0, 0))
    result = evaluate_permission(person, _local(2026, 3, 1, 23, 0))
    assert result.allowed is True
    assert result.reason_code is ReasonCode.ALLOWED


def test_disabled_takes_priority_over_validity() -> None:
    person = _snapshot(
        status=PersonStatus.DISABLED,
        valid_from=date(2030, 1, 1),
        valid_until=date(2030, 12, 31),
    )
    result = evaluate_permission(person, _local(2026, 3, 1, 10, 0))
    assert result.allowed is False
    assert result.reason_code is ReasonCode.PERSON_DISABLED


def test_validity_boundaries_are_inclusive_local_days() -> None:
    person = _snapshot(valid_from=date(2026, 3, 1), valid_until=date(2026, 3, 31))

    before = evaluate_permission(person, _local(2026, 2, 28, 23, 59))
    assert before.reason_code is ReasonCode.PERMISSION_NOT_YET_VALID

    first_day = evaluate_permission(person, _local(2026, 3, 1, 0, 0))
    assert first_day.allowed is True

    last_day = evaluate_permission(person, _local(2026, 3, 31, 23, 59))
    assert last_day.allowed is True

    after = evaluate_permission(person, _local(2026, 4, 1, 0, 0))
    assert after.reason_code is ReasonCode.PERMISSION_EXPIRED


def test_validity_uses_local_date_not_utc_date() -> None:
    person = _snapshot(valid_until=date(2026, 3, 31))
    utc_dt = datetime(2026, 3, 31, 16, 30, tzinfo=UTC)  # 上海已是 4 月 1 日 00:30
    local = to_local_datetime(utc_dt, SHANGHAI)
    assert local.date() == date(2026, 4, 1)
    result = evaluate_permission(person, local)
    assert result.reason_code is ReasonCode.PERMISSION_EXPIRED

    person_start = _snapshot(valid_from=date(2026, 3, 1))
    utc_before = datetime(2026, 2, 28, 16, 30, tzinfo=UTC)  # 上海已是 3 月 1 日 00:30
    assert evaluate_permission(person_start, to_local_datetime(utc_before, SHANGHAI)).allowed


def test_schedule_out_of_schedule_normal() -> None:
    schedule = AccessSchedule.from_weekdays([1, 2, 3, 4, 5], 8 * 60, 18 * 60)
    person = _snapshot(schedules=(schedule,))

    assert evaluate_permission(person, _local(2026, 3, 2, 10, 0)).allowed is True  # 周一
    assert evaluate_permission(person, _local(2026, 3, 2, 18, 0)).reason_code is (
        ReasonCode.OUT_OF_SCHEDULE
    )
    assert evaluate_permission(person, _local(2026, 3, 2, 7, 59)).reason_code is (
        ReasonCode.OUT_OF_SCHEDULE
    )
    # 2026-03-07 是周六
    assert evaluate_permission(person, _local(2026, 3, 7, 10, 0)).reason_code is (
        ReasonCode.OUT_OF_SCHEDULE
    )


def test_schedule_overnight_evaluation() -> None:
    schedule = AccessSchedule.from_weekdays([1], 22 * 60, 2 * 60)  # 周一 22:00 ~ 周二 02:00
    person = _snapshot(schedules=(schedule,))

    assert evaluate_permission(person, _local(2026, 3, 2, 22, 0)).allowed is True  # 周一 22:00
    assert evaluate_permission(person, _local(2026, 3, 3, 1, 30)).allowed is True  # 周二 01:30
    assert evaluate_permission(person, _local(2026, 3, 3, 2, 0)).reason_code is (
        ReasonCode.OUT_OF_SCHEDULE
    )
    assert evaluate_permission(person, _local(2026, 3, 3, 23, 0)).reason_code is (
        ReasonCode.OUT_OF_SCHEDULE
    )


def test_multiple_schedules_are_union() -> None:
    weekday = AccessSchedule.from_weekdays([1, 2, 3, 4, 5], 8 * 60, 18 * 60)
    saturday = AccessSchedule.from_weekdays([6], 9 * 60, 12 * 60)
    person = _snapshot(schedules=(weekday, saturday))

    assert evaluate_permission(person, _local(2026, 3, 2, 10, 0)).allowed is True  # 周一
    assert evaluate_permission(person, _local(2026, 3, 7, 10, 0)).allowed is True  # 周六
    assert evaluate_permission(person, _local(2026, 3, 7, 12, 0)).reason_code is (
        ReasonCode.OUT_OF_SCHEDULE
    )
    # 2026-03-08 是周日
    assert evaluate_permission(person, _local(2026, 3, 8, 10, 0)).reason_code is (
        ReasonCode.OUT_OF_SCHEDULE
    )


def test_explicit_schedules_argument_overrides_person_schedules() -> None:
    weekday = AccessSchedule.from_weekdays([1, 2, 3, 4, 5], 8 * 60, 18 * 60)
    person = _snapshot()
    result = evaluate_permission(person, _local(2026, 3, 2, 10, 0), schedules=[weekday])
    assert result.allowed is True
    result_outside = evaluate_permission(person, _local(2026, 3, 2, 20, 0), schedules=[weekday])
    assert result_outside.reason_code is ReasonCode.OUT_OF_SCHEDULE


def test_validation_happens_before_schedule_check() -> None:
    schedule = AccessSchedule.from_weekdays([1], 8 * 60, 18 * 60)  # 周一 08:00~18:00
    expired = _snapshot(valid_until=date(2026, 1, 31), schedules=(schedule,))
    result = evaluate_permission(expired, _local(2026, 3, 2, 20, 0))
    assert result.reason_code is ReasonCode.PERMISSION_EXPIRED
