"""人员实体与人员快照（DESIGN 4.2）。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from typing import Self

from face_access.domain.enums import PersonStatus
from face_access.domain.errors import ValidationError
from face_access.domain.permission import AccessSchedule, validate_schedules

PERSON_NO_MAX_LENGTH = 32
NAME_MAX_LENGTH = 64
NOTE_MAX_LENGTH = 255


class _UnsetType:
    """``with_updates`` 的“未提供”哨兵，用于区分“保持原值”和“清空为 None”。"""

    __slots__ = ()

    def __repr__(self) -> str:
        return "UNSET"


UNSET = _UnsetType()


def _validate_required_text(value: object, field: str, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{label}不能为空", field=field)


def _validate_optional_text_length(
    value: object, field: str, label: str, max_length: int
) -> None:
    if value is None:
        return
    if not isinstance(value, str):
        raise ValidationError(f"{label}必须是字符串", field=field)
    if len(value) > max_length:
        raise ValidationError(
            f"{label}长度不能超过 {max_length}，收到 {len(value)}", field=field
        )


def _validate_validity_range(valid_from: date | None, valid_until: date | None) -> None:
    for field, value in (("valid_from", valid_from), ("valid_until", valid_until)):
        if value is not None and not isinstance(value, date):
            raise ValidationError(f"{field} 必须是 date", field=field)
    if valid_from is not None and valid_until is not None and valid_from > valid_until:
        raise ValidationError("valid_from 不能晚于 valid_until", field="valid_until")


def _coerce_status(status: PersonStatus) -> PersonStatus:
    if isinstance(status, PersonStatus):
        return status
    try:
        return PersonStatus(status)
    except ValueError as exc:
        raise ValidationError(f"无效的人员状态：{status!r}", field="status") from exc


@dataclass(frozen=True)
class Person:
    """人员实体（不可变；状态转换与更新返回新实例）。

    校验规则：``person_no`` 1~32 字符、``name`` 1~64 字符、``note`` ≤255 字符、
    ``valid_from <= valid_until``；停用人员必须带 ``disabled_at``，启用人员不得带。
    """

    id: str
    person_no: str
    name: str
    status: PersonStatus = PersonStatus.ACTIVE
    valid_from: date | None = None
    valid_until: date | None = None
    note: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    disabled_at: datetime | None = None

    def __post_init__(self) -> None:
        _validate_required_text(self.id, "id", "人员 ID")
        _validate_required_text(self.person_no, "person_no", "人员编号")
        if len(self.person_no) > PERSON_NO_MAX_LENGTH:
            raise ValidationError(
                f"人员编号长度不能超过 {PERSON_NO_MAX_LENGTH}，收到 {len(self.person_no)}",
                field="person_no",
            )
        _validate_required_text(self.name, "name", "姓名")
        if len(self.name) > NAME_MAX_LENGTH:
            raise ValidationError(
                f"姓名长度不能超过 {NAME_MAX_LENGTH}，收到 {len(self.name)}",
                field="name",
            )
        _validate_optional_text_length(self.note, "note", "备注", NOTE_MAX_LENGTH)
        _validate_validity_range(self.valid_from, self.valid_until)

        status = _coerce_status(self.status)
        object.__setattr__(self, "status", status)
        if status is PersonStatus.DISABLED and self.disabled_at is None:
            raise ValidationError("停用人员必须设置 disabled_at", field="disabled_at")
        if status is PersonStatus.ACTIVE and self.disabled_at is not None:
            raise ValidationError("启用人员不能带有 disabled_at", field="disabled_at")

    @classmethod
    def create(
        cls,
        *,
        id: str,
        person_no: str,
        name: str,
        valid_from: date | None = None,
        valid_until: date | None = None,
        note: str | None = None,
        now: datetime,
    ) -> Self:
        """创建启用状态的新人员（时间由调用方传入）。"""
        return cls(
            id=id,
            person_no=person_no,
            name=name,
            status=PersonStatus.ACTIVE,
            valid_from=valid_from,
            valid_until=valid_until,
            note=note,
            created_at=now,
            updated_at=now,
            disabled_at=None,
        )

    @property
    def is_active(self) -> bool:
        return self.status is PersonStatus.ACTIVE

    def disable(self, now: datetime) -> Person:
        """停用人员（幂等：已停用时原样返回）。"""
        if self.status is PersonStatus.DISABLED:
            return self
        return replace(
            self,
            status=PersonStatus.DISABLED,
            disabled_at=now,
            updated_at=now,
        )

    def enable(self, now: datetime) -> Person:
        """重新启用人员（幂等：已启用时原样返回；清空 disabled_at）。"""
        if self.status is PersonStatus.ACTIVE:
            return self
        return replace(
            self,
            status=PersonStatus.ACTIVE,
            disabled_at=None,
            updated_at=now,
        )

    def with_updates(
        self,
        *,
        person_no: str | _UnsetType = UNSET,
        name: str | _UnsetType = UNSET,
        valid_from: date | None | _UnsetType = UNSET,
        valid_until: date | None | _UnsetType = UNSET,
        note: str | None | _UnsetType = UNSET,
        now: datetime,
    ) -> Person:
        """返回更新指定字段后的新实例；未传入的字段保持原值，并刷新 updated_at。"""
        return replace(
            self,
            person_no=self.person_no if isinstance(person_no, _UnsetType) else person_no,
            name=self.name if isinstance(name, _UnsetType) else name,
            valid_from=self.valid_from if isinstance(valid_from, _UnsetType) else valid_from,
            valid_until=(
                self.valid_until if isinstance(valid_until, _UnsetType) else valid_until
            ),
            note=self.note if isinstance(note, _UnsetType) else note,
            updated_at=now,
        )


@dataclass(frozen=True)
class PersonSnapshot:
    """识别/决策用的只读人员快照（含时段规则），由底库快照或数据库映射构造。"""

    person_id: str
    person_no: str
    name: str
    status: PersonStatus = PersonStatus.ACTIVE
    valid_from: date | None = None
    valid_until: date | None = None
    schedules: tuple[AccessSchedule, ...] = ()

    def __post_init__(self) -> None:
        _validate_required_text(self.person_id, "person_id", "人员 ID")
        _validate_required_text(self.person_no, "person_no", "人员编号")
        if len(self.person_no) > PERSON_NO_MAX_LENGTH:
            raise ValidationError(
                f"人员编号长度不能超过 {PERSON_NO_MAX_LENGTH}，收到 {len(self.person_no)}",
                field="person_no",
            )
        _validate_required_text(self.name, "name", "姓名")
        if len(self.name) > NAME_MAX_LENGTH:
            raise ValidationError(
                f"姓名长度不能超过 {NAME_MAX_LENGTH}，收到 {len(self.name)}",
                field="name",
            )
        _validate_validity_range(self.valid_from, self.valid_until)

        status = _coerce_status(self.status)
        object.__setattr__(self, "status", status)

        schedules = tuple(self.schedules)
        validate_schedules(schedules)
        object.__setattr__(self, "schedules", schedules)

    @classmethod
    def from_person(
        cls,
        person: Person,
        schedules: Sequence[AccessSchedule] = (),
    ) -> PersonSnapshot:
        """由 Person 实体与时段规则构造快照。"""
        return cls(
            person_id=person.id,
            person_no=person.person_no,
            name=person.name,
            status=person.status,
            valid_from=person.valid_from,
            valid_until=person.valid_until,
            schedules=tuple(schedules),
        )
