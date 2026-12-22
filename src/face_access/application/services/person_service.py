"""人员与通行时段管理用例（DESIGN 6.2 人员与通行权限）。"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from face_access.application.ports import (
    UNSET,
    Clock,
    ConflictError,
    DataValidationError,
    FaceTemplateRecord,
    FaceTemplateRepository,
    NotFoundError,
    PersonListItem,
    PersonListPage,
    PersonRecord,
    PersonRepository,
    ScheduleData,
    UnsetType,
)
from face_access.application.services.embedder import EmbedderVersionTracker
from face_access.application.services.errors import (
    NotFoundAppError,
    PersonNoConflictError,
    ValidationAppError,
)
from face_access.application.services.notifier import GalleryNotifier
from face_access.application.services.time_utils import ensure_utc
from face_access.domain.enums import PersonStatus
from face_access.domain.errors import ValidationError as DomainValidationError
from face_access.domain.permission import AccessSchedule, validate_schedules
from face_access.domain.person import Person

_logger = logging.getLogger("face_access.person")


@dataclass(frozen=True, slots=True)
class PersonDetail:
    """人员详情：人员记录 + 时段规则 + 人脸模板 + 当前模型版本。"""

    record: PersonRecord
    schedules: tuple[AccessSchedule, ...]
    faces: tuple[FaceTemplateRecord, ...]
    current_embedder_version: str | None


@dataclass(frozen=True, slots=True)
class PersonMutationResult:
    """人员变更结果（含底库重载是否成功）。"""

    detail: PersonDetail
    gallery_reloaded: bool


@dataclass(frozen=True, slots=True)
class PersonListResult:
    """人员分页列表 + 每人的可用模板计数。"""

    page: PersonListPage
    usable_template_counts: dict[str, int]
    current_embedder_version: str | None


def _schedule_data_to_domain(data: ScheduleData, index: int) -> AccessSchedule:
    try:
        return AccessSchedule(
            weekdays_mask=data.weekdays_mask,
            start_minute=data.start_minute,
            end_minute=data.end_minute,
        )
    except DomainValidationError as exc:
        field = exc.field or "schedules"
        mapping = {
            "weekdays_mask": "weekdays",
            "start_minute": "start",
            "end_minute": "end",
            "schedules": "schedules",
        }
        api_field = f"schedules[{index}].{mapping.get(field, field)}"
        raise ValidationAppError({api_field: str(exc)}) from exc


def schedules_to_domain(schedules: Sequence[ScheduleData]) -> list[AccessSchedule]:
    """把仓储/API 的 ``ScheduleData`` 序列转换为已校验的领域时段规则。"""
    result = [_schedule_data_to_domain(item, idx) for idx, item in enumerate(schedules)]
    try:
        validate_schedules(result)
    except DomainValidationError as exc:
        raise ValidationAppError({exc.field or "schedules": str(exc)}) from exc
    return result


def _record_to_domain(record: PersonRecord) -> Person:
    try:
        return Person(
            id=record.id,
            person_no=record.person_no,
            name=record.name,
            status=PersonStatus(record.status),
            valid_from=record.valid_from,
            valid_until=record.valid_until,
            note=record.note,
            created_at=record.created_at,
            updated_at=record.updated_at,
            disabled_at=record.disabled_at,
        )
    except DomainValidationError as exc:
        raise ValidationAppError({exc.field or "person": str(exc)}) from exc


def _normalize_note(note: str | None) -> str | None:
    if note is None:
        return None
    return note if note != "" else None


class PersonService:
    """人员 CRUD、启停与通行时段整体替换用例。"""

    def __init__(
        self,
        *,
        person: PersonRepository,
        face_template: FaceTemplateRepository,
        notifier: GalleryNotifier,
        embedder_tracker: EmbedderVersionTracker,
        clock: Clock,
        logger: logging.Logger | None = None,
    ) -> None:
        self._person = person
        self._face_template = face_template
        self._notifier = notifier
        self._tracker = embedder_tracker
        self._clock = clock
        self._logger = logger or _logger

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def list_persons(
        self,
        *,
        query: str | None = None,
        status: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> PersonListResult:
        fields: dict[str, str] = {}
        if status is not None and status not in (
            PersonStatus.ACTIVE.value,
            PersonStatus.DISABLED.value,
        ):
            fields["status"] = "status 只能是 active 或 disabled"
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            fields["page"] = "page 必须是 ≥ 1 的整数"
        if (
            isinstance(page_size, bool)
            or not isinstance(page_size, int)
            or not 1 <= page_size <= 200
        ):
            fields["page_size"] = "page_size 必须在 1~200 之间"
        if fields:
            raise ValidationAppError(fields)

        cleaned_query = query.strip() if isinstance(query, str) else None
        if cleaned_query == "":
            cleaned_query = None

        result = self._person.list(
            status=status,
            query=cleaned_query,
            page=page,
            page_size=page_size,
        )
        current_version = self._tracker.current()
        usable_counts: dict[str, int] = {}
        for item in result.items:
            usable_counts[item.person.id] = self._count_usable(item, current_version)
        return PersonListResult(
            page=result,
            usable_template_counts=usable_counts,
            current_embedder_version=current_version,
        )

    def _count_usable(self, item: PersonListItem, current_version: str | None) -> int:
        if current_version is None:
            return item.template_count
        templates = self._face_template.list_by_person(item.person.id)
        return sum(1 for tpl in templates if tpl.embedder_version == current_version)

    def get_detail(self, person_id: str) -> PersonDetail:
        record = self._person.get(person_id)
        if record is None:
            raise NotFoundAppError("人员不存在")
        schedules = self._load_schedules(person_id)
        faces = tuple(self._face_template.list_by_person(person_id))
        current_version = self._tracker.current()
        return PersonDetail(
            record=record,
            schedules=tuple(schedules),
            faces=faces,
            current_embedder_version=current_version,
        )

    # ------------------------------------------------------------------
    # 创建 / 更新 / 启停
    # ------------------------------------------------------------------
    def create(
        self,
        *,
        person_no: str,
        name: str,
        valid_from: date | None = None,
        valid_until: date | None = None,
        schedules: Sequence[ScheduleData] | None = None,
        note: str | None = None,
    ) -> PersonMutationResult:
        now = ensure_utc(self._clock.now())
        try:
            entity = Person.create(
                id=uuid.uuid4().hex,
                person_no=person_no,
                name=name,
                valid_from=valid_from,
                valid_until=valid_until,
                note=note,
                now=now,
            )
        except DomainValidationError as exc:
            raise ValidationAppError({exc.field or "person_no": str(exc)}) from exc

        schedule_data = list(schedules or ())
        schedules_to_domain(schedule_data)

        try:
            record = self._person.create(
                person_id=entity.id,
                person_no=entity.person_no,
                name=entity.name,
                valid_from=entity.valid_from,
                valid_until=entity.valid_until,
                note=_normalize_note(entity.note),
                schedules=schedule_data,
                now=now,
            )
        except ConflictError as exc:
            raise PersonNoConflictError() from exc
        except DataValidationError as exc:
            raise ValidationAppError({"request": str(exc)}) from exc

        reloaded = self._notifier.notify()
        self._logger.info(
            "已创建人员",
            extra={"event": "person_created", "person_id": record.id, "gallery_reloaded": reloaded},
        )
        detail = self._build_detail(record, schedule_data, ())
        return PersonMutationResult(detail=detail, gallery_reloaded=reloaded)

    def update(
        self,
        person_id: str,
        *,
        person_no: str | None = None,
        name: str | None = None,
        valid_from: date | None | UnsetType = UNSET,
        valid_until: date | None | UnsetType = UNSET,
        note: str | None | UnsetType = UNSET,
        schedules: Sequence[ScheduleData] | UnsetType = UNSET,
    ) -> PersonMutationResult:
        record = self._person.get(person_id)
        if record is None:
            raise NotFoundAppError("人员不存在")
        now = ensure_utc(self._clock.now())
        existing = _record_to_domain(record)

        domain_updates: dict[str, object] = {}
        if person_no is not None:
            domain_updates["person_no"] = person_no
        if name is not None:
            domain_updates["name"] = name
        if not isinstance(valid_from, UnsetType):
            domain_updates["valid_from"] = valid_from
        if not isinstance(valid_until, UnsetType):
            domain_updates["valid_until"] = valid_until
        note_given = not isinstance(note, UnsetType)
        if note_given:
            domain_updates["note"] = note

        try:
            updated = existing.with_updates(**domain_updates, now=now)  # type: ignore[arg-type]
        except DomainValidationError as exc:
            raise ValidationAppError({exc.field or "person": str(exc)}) from exc

        repo_schedules: Sequence[ScheduleData] | UnsetType = UNSET
        if not isinstance(schedules, UnsetType):
            repo_schedules = list(schedules)
            schedules_to_domain(repo_schedules)

        try:
            record = self._person.update(
                person_id,
                person_no=None if person_no is None else updated.person_no,
                name=None if name is None else updated.name,
                valid_from=valid_from,
                valid_until=valid_until,
                note=_normalize_note(updated.note) if note_given else UNSET,
                schedules=repo_schedules,
                now=now,
            )
        except NotFoundError as exc:
            raise NotFoundAppError("人员不存在") from exc
        except ConflictError as exc:
            raise PersonNoConflictError() from exc
        except DataValidationError as exc:
            raise ValidationAppError({"request": str(exc)}) from exc

        reloaded = self._notifier.notify()
        self._logger.info(
            "已更新人员",
            extra={"event": "person_updated", "person_id": person_id, "gallery_reloaded": reloaded},
        )
        return PersonMutationResult(detail=self._build_detail(record), gallery_reloaded=reloaded)

    def set_enabled(self, person_id: str, *, enabled: bool) -> PersonMutationResult:
        record = self._person.get(person_id)
        if record is None:
            raise NotFoundAppError("人员不存在")
        now = ensure_utc(self._clock.now())
        target_status = PersonStatus.ACTIVE.value if enabled else PersonStatus.DISABLED.value
        try:
            record = self._person.set_status(person_id, target_status, now)
        except NotFoundError as exc:
            raise NotFoundAppError("人员不存在") from exc
        except DataValidationError as exc:
            raise ValidationAppError({"status": str(exc)}) from exc
        reloaded = self._notifier.notify()
        self._logger.info(
            "已切换人员状态",
            extra={
                "event": "person_status_changed",
                "person_id": person_id,
                "status": record.status,
                "gallery_reloaded": reloaded,
            },
        )
        return PersonMutationResult(detail=self._build_detail(record), gallery_reloaded=reloaded)

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------
    def _load_schedules(self, person_id: str) -> list[AccessSchedule]:
        return schedules_to_domain(self._person.list_schedules(person_id))

    def _build_detail(
        self,
        record: PersonRecord,
        schedule_data: Sequence[ScheduleData] | None = None,
        faces: Sequence[FaceTemplateRecord] | None = None,
    ) -> PersonDetail:
        if schedule_data is None:
            schedules = tuple(self._load_schedules(record.id))
        else:
            schedules = tuple(schedules_to_domain(schedule_data))
        if faces is None:
            faces = tuple(self._face_template.list_by_person(record.id))
        return PersonDetail(
            record=record,
            schedules=schedules,
            faces=tuple(faces),
            current_embedder_version=self._tracker.current(),
        )


__all__ = [
    "PersonDetail",
    "PersonListResult",
    "PersonMutationResult",
    "PersonService",
    "schedules_to_domain",
]
