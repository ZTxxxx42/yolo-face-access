"""Person 实体与 PersonSnapshot 测试。"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from face_access.domain.enums import PersonStatus
from face_access.domain.errors import ValidationError
from face_access.domain.permission import AccessSchedule
from face_access.domain.person import (
    NAME_MAX_LENGTH,
    NOTE_MAX_LENGTH,
    PERSON_NO_MAX_LENGTH,
    Person,
    PersonSnapshot,
)

NOW = datetime(2026, 3, 1, 8, 0, tzinfo=UTC)
LATER = datetime(2026, 3, 2, 9, 0, tzinfo=UTC)


def _person(**overrides: object) -> Person:
    data: dict[str, object] = {
        "id": "p-001",
        "person_no": "E001",
        "name": "张三",
    }
    data.update(overrides)
    return Person(**data)  # type: ignore[arg-type]


# --- 创建与字段校验 ---


def test_create_sets_defaults_and_timestamps() -> None:
    person = Person.create(
        id="p-001",
        person_no="E001",
        name="张三",
        valid_from=date(2026, 1, 1),
        valid_until=date(2026, 12, 31),
        note="正式员工",
        now=NOW,
    )
    assert person.status is PersonStatus.ACTIVE
    assert person.created_at == NOW
    assert person.updated_at == NOW
    assert person.disabled_at is None
    assert person.is_active is True


def test_length_boundaries_are_inclusive() -> None:
    person = _person(
        person_no="N" * PERSON_NO_MAX_LENGTH,
        name="名" * NAME_MAX_LENGTH,
        note="备" * NOTE_MAX_LENGTH,
    )
    assert len(person.person_no) == 32
    assert len(person.name) == 64
    assert len(person.note or "") == 255


@pytest.mark.parametrize("field", ["id", "person_no", "name"])
def test_required_string_fields_reject_blank(field: str) -> None:
    with pytest.raises(ValidationError) as excinfo:
        _person(**{field: "   "})
    assert excinfo.value.field == field


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("person_no", "N" * 33),
        ("name", "名" * 65),
        ("note", "备" * 256),
    ],
)
def test_length_limit_exceeded_raises(field: str, value: str) -> None:
    with pytest.raises(ValidationError) as excinfo:
        _person(**{field: value})
    assert excinfo.value.field == field


def test_validity_range_must_be_ordered() -> None:
    with pytest.raises(ValidationError) as excinfo:
        _person(valid_from=date(2026, 5, 1), valid_until=date(2026, 4, 30))
    assert excinfo.value.field == "valid_until"


def test_same_day_validity_is_allowed() -> None:
    person = _person(valid_from=date(2026, 5, 1), valid_until=date(2026, 5, 1))
    assert person.valid_from == person.valid_until


# --- 状态与停用时间一致性 ---


def test_disabled_person_requires_disabled_at() -> None:
    with pytest.raises(ValidationError) as excinfo:
        _person(status=PersonStatus.DISABLED)
    assert excinfo.value.field == "disabled_at"


def test_active_person_must_not_have_disabled_at() -> None:
    with pytest.raises(ValidationError) as excinfo:
        _person(disabled_at=NOW)
    assert excinfo.value.field == "disabled_at"


def test_status_string_is_coerced_to_enum() -> None:
    person = _person(status="active")
    assert person.status is PersonStatus.ACTIVE


def test_unknown_status_string_raises() -> None:
    with pytest.raises(ValidationError) as excinfo:
        _person(status="unknown")
    assert excinfo.value.field == "status"


# --- 状态转换 ---


def test_disable_sets_status_and_timestamp() -> None:
    person = Person.create(id="p-001", person_no="E001", name="张三", now=NOW)
    disabled = person.disable(LATER)
    assert disabled.status is PersonStatus.DISABLED
    assert disabled.disabled_at == LATER
    assert disabled.updated_at == LATER
    assert disabled.created_at == NOW
    assert person.status is PersonStatus.ACTIVE  # 原对象不可变


def test_disable_is_idempotent() -> None:
    person = Person.create(id="p-001", person_no="E001", name="张三", now=NOW)
    disabled = person.disable(LATER)
    again = disabled.disable(NOW)
    assert again == disabled
    assert again.disabled_at == LATER


def test_enable_clears_disabled_at() -> None:
    person = Person.create(id="p-001", person_no="E001", name="张三", now=NOW)
    enabled = person.disable(LATER).enable(datetime(2026, 3, 3, tzinfo=UTC))
    assert enabled.status is PersonStatus.ACTIVE
    assert enabled.disabled_at is None
    assert enabled.updated_at == datetime(2026, 3, 3, tzinfo=UTC)


def test_enable_on_active_person_is_idempotent() -> None:
    person = Person.create(id="p-001", person_no="E001", name="张三", now=NOW)
    assert person.enable(LATER) == person


# --- 更新 ---


def test_with_updates_replaces_fields_and_timestamp() -> None:
    person = Person.create(id="p-001", person_no="E001", name="张三", note="旧备注", now=NOW)
    updated = person.with_updates(
        name="李四",
        valid_from=date(2026, 2, 1),
        valid_until=date(2026, 6, 30),
        note=None,
        now=LATER,
    )
    assert updated.name == "李四"
    assert updated.valid_from == date(2026, 2, 1)
    assert updated.valid_until == date(2026, 6, 30)
    assert updated.note is None
    assert updated.person_no == "E001"
    assert updated.created_at == NOW
    assert updated.updated_at == LATER
    assert person.name == "张三"


def test_with_updates_validates_result() -> None:
    person = Person.create(
        id="p-001",
        person_no="E001",
        name="张三",
        valid_from=date(2026, 1, 1),
        valid_until=date(2026, 12, 31),
        now=NOW,
    )
    with pytest.raises(ValidationError):
        person.with_updates(valid_from=date(2027, 1, 1), now=LATER)


# --- PersonSnapshot ---


def test_snapshot_from_person_copies_permission_fields() -> None:
    person = Person.create(
        id="p-001",
        person_no="E001",
        name="张三",
        valid_from=date(2026, 1, 1),
        valid_until=date(2026, 12, 31),
        now=NOW,
    )
    schedule = AccessSchedule(weekdays_mask=31, start_minute=480, end_minute=1080)
    snapshot = PersonSnapshot.from_person(person, schedules=[schedule])
    assert snapshot.person_id == "p-001"
    assert snapshot.person_no == "E001"
    assert snapshot.name == "张三"
    assert snapshot.status is PersonStatus.ACTIVE
    assert snapshot.valid_from == date(2026, 1, 1)
    assert snapshot.valid_until == date(2026, 12, 31)
    assert snapshot.schedules == (schedule,)


def test_snapshot_validates_dates_and_schedule_count() -> None:
    with pytest.raises(ValidationError):
        PersonSnapshot(
            person_id="p-001",
            person_no="E001",
            name="张三",
            valid_from=date(2026, 5, 1),
            valid_until=date(2026, 4, 1),
        )
    schedule = AccessSchedule(weekdays_mask=1, start_minute=480, end_minute=1080)
    with pytest.raises(ValidationError) as excinfo:
        PersonSnapshot(
            person_id="p-001",
            person_no="E001",
            name="张三",
            schedules=tuple([schedule] * 51),
        )
    assert excinfo.value.field == "schedules"


def test_snapshot_accepts_up_to_fifty_schedules() -> None:
    schedule = AccessSchedule(weekdays_mask=1, start_minute=480, end_minute=1080)
    snapshot = PersonSnapshot(
        person_id="p-001",
        person_no="E001",
        name="张三",
        schedules=tuple([schedule] * 50),
    )
    assert len(snapshot.schedules) == 50
