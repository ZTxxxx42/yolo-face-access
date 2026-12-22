"""SQLAlchemy 仓储实现（实现 ``application.ports`` 中的仓储端口）。

要点：
- 每个方法通过 :meth:`Database.run` 在**单个短事务**内完成，写锁冲突自动重试；
- 人员新增/编辑/启停用/时段变化、模板新增/删除时，在同一事务内递增
  ``gallery_state.version``（设计上显式递增，不依赖触发器）；
- 所有时间入参可为 aware/naive（naive 按 UTC 解释），落库为 UTC naive；
  返回记录中的时间均为 UTC naive；
- 集成约束错误翻译为 ``ConflictError`` / ``NotFoundError`` / ``DataValidationError``；
- 人员不提供物理删除方法（DESIGN 4.2）。
"""

from __future__ import annotations

import builtins
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime
from typing import Any, TypeVar

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from face_access.application.ports import (
    UNSET,
    AccessEventCreate,
    AccessEventRecord,
    AdminSessionRecord,
    AdminUserRecord,
    ConflictError,
    DataValidationError,
    EventListFilter,
    EventPage,
    FaceTemplateRecord,
    GalleryStateRecord,
    GalleryTemplateRecord,
    NotFoundError,
    PersonListItem,
    PersonListPage,
    PersonRecord,
    RepositoryError,
    ScheduleData,
    SnapshotCandidate,
    UnsetType,
)
from face_access.infrastructure.db.engine import Database
from face_access.infrastructure.db.orm import (
    AccessEvent,
    AccessSchedule,
    AdminSession,
    AdminUser,
    FaceTemplate,
    GalleryState,
    Person,
)

T = TypeVar("T")

#: 单人员最多时段规则数（DESIGN 4.2）
MAX_SCHEDULES_PER_PERSON = 50
#: 分页上限（DESIGN 5.8 / 6.1）
MAX_PAGE_SIZE = 200
#: 清理批次上限（DESIGN 5.8）
MAX_BATCH_SIZE = 500
#: 单管理员固定主键
ADMIN_USER_ID = 1
#: 底库版本单例固定主键
GALLERY_STATE_ID = 1

VALID_PERSON_STATUSES: frozenset[str] = frozenset({"active", "disabled"})
VALID_TEMPLATE_SOURCES: frozenset[str] = frozenset({"upload", "camera_capture"})
VALID_DECISIONS: frozenset[str] = frozenset({"allowed", "denied"})
VALID_SNAPSHOT_STATUSES: frozenset[str] = frozenset({"stored", "expired", "missing"})


# ---------------------------------------------------------------------------
# 通用辅助
# ---------------------------------------------------------------------------
def _db_dt(value: datetime) -> datetime:
    """把 datetime 归一化为 UTC naive（带时区则换算到 UTC，naive 视为 UTC）。"""
    if value.tzinfo is not None and value.utcoffset() is not None:
        return value.astimezone(UTC).replace(tzinfo=None)
    return value


def _escape_like(value: str) -> str:
    """转义 LIKE 通配符（配合 ``escape="\\\\"`` 使用）。"""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _validate_page(page: int, page_size: int) -> None:
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise DataValidationError(f"page 必须 >= 1，实际为 {page!r}")
    if (
        isinstance(page_size, bool)
        or not isinstance(page_size, int)
        or page_size < 1
        or page_size > MAX_PAGE_SIZE
    ):
        raise DataValidationError(f"page_size 必须在 1..{MAX_PAGE_SIZE} 之间，实际为 {page_size!r}")


def _validate_batch_size(batch_size: int) -> None:
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
        or batch_size > MAX_BATCH_SIZE
    ):
        raise DataValidationError(
            f"batch_size 必须在 1..{MAX_BATCH_SIZE} 之间，实际为 {batch_size!r}"
        )


def _validate_person_no(person_no: str) -> None:
    if not isinstance(person_no, str) or not (1 <= len(person_no) <= 32):
        raise DataValidationError("person_no 长度必须在 1..32 之间")


def _validate_person_name(name: str) -> None:
    if not isinstance(name, str) or not (1 <= len(name) <= 64):
        raise DataValidationError("name 长度必须在 1..64 之间")


def _validate_note(note: str | None) -> None:
    if note is not None and len(note) > 255:
        raise DataValidationError("note 长度不能超过 255")


def _validate_valid_range(valid_from: date | None, valid_until: date | None) -> None:
    if valid_from is not None and valid_until is not None and valid_from > valid_until:
        raise DataValidationError("valid_from 不能晚于 valid_until")


def _validate_schedules(schedules: Sequence[ScheduleData]) -> list[ScheduleData]:
    items = list(schedules)
    if len(items) > MAX_SCHEDULES_PER_PERSON:
        raise DataValidationError(
            f"单人员时段规则最多 {MAX_SCHEDULES_PER_PERSON} 条，实际 {len(items)} 条"
        )
    for item in items:
        if not isinstance(item, ScheduleData):
            raise DataValidationError("时段规则必须是 ScheduleData")
        if not 1 <= item.weekdays_mask <= 127:
            raise DataValidationError(f"weekdays_mask 必须在 1..127 之间: {item.weekdays_mask}")
        if not 0 <= item.start_minute <= 1439:
            raise DataValidationError(f"start_minute 必须在 0..1439 之间: {item.start_minute}")
        if not 0 <= item.end_minute <= 1439:
            raise DataValidationError(f"end_minute 必须在 0..1439 之间: {item.end_minute}")
        if item.start_minute == item.end_minute:
            raise DataValidationError("start_minute 不能等于 end_minute")
    return items


def _translate_integrity_error(
    exc: IntegrityError, *, unique_messages: Mapping[str, str] | None = None
) -> RepositoryError:
    message = str(getattr(exc, "orig", exc))
    lower = message.lower()
    if "unique" in lower:
        if unique_messages:
            for needle, text in unique_messages.items():
                if needle.lower() in lower:
                    return ConflictError(text)
        return ConflictError("唯一约束冲突")
    if "foreign key" in lower:
        return NotFoundError("外键引用的记录不存在")
    if "check constraint" in lower:
        return DataValidationError("数据不满足数据库约束")
    return DataValidationError(f"数据库约束错误: {message}")


def _affected_rows(result: Any) -> int:
    """读取 DML 语句受影响行数（SQLAlchemy ``Result`` 的类型未暴露 ``rowcount``）。"""
    return int(getattr(result, "rowcount", 0) or 0)


def _bump_gallery_version(session: Session, now: datetime) -> int:
    """在调用方事务内递增 ``gallery_state.version`` 并返回新版本号。"""
    now_db = _db_dt(now)
    result = session.execute(
        update(GalleryState)
        .where(GalleryState.id == GALLERY_STATE_ID)
        .values(version=GalleryState.version + 1, updated_at=now_db)
        .execution_options(synchronize_session=False)
    )
    if _affected_rows(result) == 0:
        # 理论上迁移已插入初始行；缺失时按“从 1 bump 到 2”补齐，保证事务不静默失效
        session.add(GalleryState(id=GALLERY_STATE_ID, version=2, updated_at=now_db))
        session.flush()
        return 2
    version = session.scalar(
        select(GalleryState.version).where(GalleryState.id == GALLERY_STATE_ID)
    )
    if version is None:  # pragma: no cover - 防御性检查
        raise RepositoryError("gallery_state 状态读取失败")
    return int(version)


def _person_to_record(row: Person) -> PersonRecord:
    return PersonRecord(
        id=row.id,
        person_no=row.person_no,
        name=row.name,
        status=row.status,
        valid_from=row.valid_from,
        valid_until=row.valid_until,
        note=row.note,
        created_at=row.created_at,
        updated_at=row.updated_at,
        disabled_at=row.disabled_at,
    )


def _template_to_record(row: FaceTemplate) -> FaceTemplateRecord:
    return FaceTemplateRecord(
        id=row.id,
        person_id=row.person_id,
        image_path=row.image_path,
        embedding=bytes(row.embedding),
        embedding_dim=row.embedding_dim,
        embedder_version=row.embedder_version,
        det_score=row.det_score,
        blur_score=row.blur_score,
        face_size_px=row.face_size_px,
        source=row.source,
        created_at=row.created_at,
    )


def _event_to_record(row: AccessEvent) -> AccessEventRecord:
    return AccessEventRecord(
        id=row.id,
        occurred_at=row.occurred_at,
        person_id=row.person_id,
        person_no_snapshot=row.person_no_snapshot,
        person_name_snapshot=row.person_name_snapshot,
        decision=row.decision,
        decision_reason=row.decision_reason,
        similarity=row.similarity,
        threshold_snapshot=row.threshold_snapshot,
        face_count=row.face_count,
        track_id=row.track_id,
        landmarks=row.landmarks,
        snapshot_path=row.snapshot_path,
        snapshot_status=row.snapshot_status,
        created_at=row.created_at,
    )


def _admin_to_record(row: AdminUser) -> AdminUserRecord:
    return AdminUserRecord(
        id=row.id,
        username=row.username,
        password_hash=row.password_hash,
        must_change_password=bool(row.must_change_password),
        password_changed_at=row.password_changed_at,
        last_login_at=row.last_login_at,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _session_to_record(row: AdminSession) -> AdminSessionRecord:
    return AdminSessionRecord(
        id=row.id,
        admin_id=row.admin_id,
        created_at=row.created_at,
        expires_at=row.expires_at,
        last_seen_at=row.last_seen_at,
        revoked_at=row.revoked_at,
    )


class _RepositoryBase:
    """仓储公共基类：持有 :class:`Database`，统一执行事务并翻译完整性约束错误。"""

    def __init__(self, database: Database) -> None:
        self._db = database

    def _run(
        self,
        operation: Callable[[Session], T],
        *,
        unique_messages: Mapping[str, str] | None = None,
    ) -> T:
        try:
            return self._db.run(operation)
        except IntegrityError as exc:
            raise _translate_integrity_error(exc, unique_messages=unique_messages) from exc


# ---------------------------------------------------------------------------
# gallery_state
# ---------------------------------------------------------------------------
class SqlAlchemyGalleryStateRepository(_RepositoryBase):
    """``gallery_state`` 单例读写实现。"""

    def get_state(self) -> GalleryStateRecord:
        def op(session: Session) -> GalleryStateRecord:
            row = session.get(GalleryState, GALLERY_STATE_ID)
            if row is None:
                raise RepositoryError("gallery_state 初始行缺失（数据库未正确迁移）")
            return GalleryStateRecord(version=row.version, updated_at=row.updated_at)

        return self._run(op)

    def get_version(self) -> int:
        return self.get_state().version

    def bump(self, now: datetime) -> int:
        def op(session: Session) -> int:
            version = _bump_gallery_version(session, now)
            session.flush()
            return version

        return self._run(op)


# ---------------------------------------------------------------------------
# person
# ---------------------------------------------------------------------------
class SqlAlchemyPersonRepository(_RepositoryBase):
    """``person`` 与 ``access_schedule`` 仓储实现（人员禁止物理删除）。"""

    _UNIQUE_MESSAGES: Mapping[str, str] = {
        "person.person_no": "人员编号（person_no）已存在",
    }

    def create(
        self,
        *,
        person_id: str,
        person_no: str,
        name: str,
        valid_from: date | None = None,
        valid_until: date | None = None,
        note: str | None = None,
        schedules: Sequence[ScheduleData] = (),
        now: datetime,
    ) -> PersonRecord:
        if not person_id:
            raise DataValidationError("person_id 不能为空")
        _validate_person_no(person_no)
        _validate_person_name(name)
        _validate_note(note)
        _validate_valid_range(valid_from, valid_until)
        schedule_items = _validate_schedules(schedules)
        now_db = _db_dt(now)

        def op(session: Session) -> PersonRecord:
            duplicate = session.scalar(
                select(Person.id).where(Person.person_no == person_no)
            )
            if duplicate is not None:
                raise ConflictError(f"人员编号已存在: {person_no}")
            row = Person(
                id=person_id,
                person_no=person_no,
                name=name,
                status="active",
                valid_from=valid_from,
                valid_until=valid_until,
                note=note,
                created_at=now_db,
                updated_at=now_db,
                disabled_at=None,
            )
            session.add(row)
            session.flush()
            for item in schedule_items:
                session.add(
                    AccessSchedule(
                        person_id=person_id,
                        weekdays_mask=item.weekdays_mask,
                        start_minute=item.start_minute,
                        end_minute=item.end_minute,
                        created_at=now_db,
                    )
                )
            session.flush()
            _bump_gallery_version(session, now)
            session.flush()
            return _person_to_record(row)

        return self._run(op, unique_messages=self._UNIQUE_MESSAGES)

    def get(self, person_id: str) -> PersonRecord | None:
        def op(session: Session) -> PersonRecord | None:
            row = session.get(Person, person_id)
            return _person_to_record(row) if row is not None else None

        return self._run(op)

    def get_by_person_no(self, person_no: str) -> PersonRecord | None:
        def op(session: Session) -> PersonRecord | None:
            row = session.scalar(select(Person).where(Person.person_no == person_no))
            return _person_to_record(row) if row is not None else None

        return self._run(op)

    def list(
        self,
        *,
        status: str | None = None,
        query: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> PersonListPage:
        _validate_page(page, page_size)
        if status is not None and status not in VALID_PERSON_STATUSES:
            raise DataValidationError(f"非法的人员状态: {status!r}")

        conditions: list[Any] = []
        if status is not None:
            conditions.append(Person.status == status)
        keyword = query.strip() if query else ""
        if keyword:
            pattern = f"%{_escape_like(keyword)}%"
            conditions.append(
                or_(
                    Person.person_no.like(pattern, escape="\\"),
                    Person.name.like(pattern, escape="\\"),
                )
            )

        def op(session: Session) -> PersonListPage:
            base = select(Person)
            count_stmt = select(func.count()).select_from(Person)
            if conditions:
                base = base.where(*conditions)
                count_stmt = count_stmt.where(*conditions)
            total = int(session.scalar(count_stmt) or 0)
            rows = list(
                session.scalars(
                    base.order_by(Person.created_at.desc(), Person.id.asc())
                    .offset((page - 1) * page_size)
                    .limit(page_size)
                )
            )
            ids = [row.id for row in rows]
            schedule_counts: dict[str, int] = {}
            template_counts: dict[str, int] = {}
            if ids:
                schedule_counts = dict(
                    session.execute(
                        select(AccessSchedule.person_id, func.count())
                        .where(AccessSchedule.person_id.in_(ids))
                        .group_by(AccessSchedule.person_id)
                    ).all()
                )
                template_counts = dict(
                    session.execute(
                        select(FaceTemplate.person_id, func.count())
                        .where(FaceTemplate.person_id.in_(ids))
                        .group_by(FaceTemplate.person_id)
                    ).all()
                )
            items = tuple(
                PersonListItem(
                    person=_person_to_record(row),
                    schedule_count=int(schedule_counts.get(row.id, 0)),
                    template_count=int(template_counts.get(row.id, 0)),
                )
                for row in rows
            )
            return PersonListPage(items=items, total=total, page=page, page_size=page_size)

        return self._run(op)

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
        now: datetime,
    ) -> PersonRecord:
        if person_no is not None:
            _validate_person_no(person_no)
        if name is not None:
            _validate_person_name(name)
        if not isinstance(note, UnsetType):
            _validate_note(note)
        schedule_items: list[ScheduleData] | None = None
        if not isinstance(schedules, UnsetType):
            schedule_items = _validate_schedules(schedules)
        now_db = _db_dt(now)

        def op(session: Session) -> PersonRecord:
            row = session.get(Person, person_id)
            if row is None:
                raise NotFoundError(f"人员不存在: {person_id}")
            if person_no is not None and person_no != row.person_no:
                duplicate = session.scalar(
                    select(Person.id).where(
                        Person.person_no == person_no, Person.id != person_id
                    )
                )
                if duplicate is not None:
                    raise ConflictError(f"人员编号已存在: {person_no}")
            changed = False
            if person_no is not None and person_no != row.person_no:
                row.person_no = person_no
                changed = True
            if name is not None and name != row.name:
                row.name = name
                changed = True
            new_valid_from = row.valid_from if isinstance(valid_from, UnsetType) else valid_from
            new_valid_until = (
                row.valid_until if isinstance(valid_until, UnsetType) else valid_until
            )
            _validate_valid_range(new_valid_from, new_valid_until)
            if new_valid_from != row.valid_from:
                row.valid_from = new_valid_from
                changed = True
            if new_valid_until != row.valid_until:
                row.valid_until = new_valid_until
                changed = True
            if not isinstance(note, UnsetType) and note != row.note:
                row.note = note
                changed = True
            if schedule_items is not None:
                existing_rows = list(
                    session.scalars(
                        select(AccessSchedule).where(AccessSchedule.person_id == person_id)
                    )
                )
                existing_key = sorted(
                    (item.weekdays_mask, item.start_minute, item.end_minute)
                    for item in existing_rows
                )
                new_key = sorted(
                    (item.weekdays_mask, item.start_minute, item.end_minute)
                    for item in schedule_items
                )
                if existing_key != new_key:
                    for existing_row in existing_rows:
                        session.delete(existing_row)
                    session.flush()
                    for item in schedule_items:
                        session.add(
                            AccessSchedule(
                                person_id=person_id,
                                weekdays_mask=item.weekdays_mask,
                                start_minute=item.start_minute,
                                end_minute=item.end_minute,
                                created_at=now_db,
                            )
                        )
                    changed = True
            if changed:
                row.updated_at = now_db
                session.flush()
                _bump_gallery_version(session, now)
                session.flush()
            return _person_to_record(row)

        return self._run(op, unique_messages=self._UNIQUE_MESSAGES)

    def set_status(self, person_id: str, status: str, now: datetime) -> PersonRecord:
        if status not in VALID_PERSON_STATUSES:
            raise DataValidationError(f"非法的人员状态: {status!r}")
        now_db = _db_dt(now)

        def op(session: Session) -> PersonRecord:
            row = session.get(Person, person_id)
            if row is None:
                raise NotFoundError(f"人员不存在: {person_id}")
            if row.status != status:
                row.status = status
                row.disabled_at = now_db if status == "disabled" else None
                row.updated_at = now_db
                session.flush()
                _bump_gallery_version(session, now)
                session.flush()
            return _person_to_record(row)

        return self._run(op)

    def list_schedules(self, person_id: str) -> builtins.list[ScheduleData]:
        def op(session: Session) -> list[ScheduleData]:
            rows = session.scalars(
                select(AccessSchedule)
                .where(AccessSchedule.person_id == person_id)
                .order_by(AccessSchedule.id.asc())
            )
            return [
                ScheduleData(
                    weekdays_mask=row.weekdays_mask,
                    start_minute=row.start_minute,
                    end_minute=row.end_minute,
                )
                for row in rows
            ]

        return self._run(op)

    def replace_schedules(
        self, person_id: str, schedules: Sequence[ScheduleData], now: datetime
    ) -> builtins.list[ScheduleData]:
        items = _validate_schedules(schedules)
        now_db = _db_dt(now)

        def op(session: Session) -> list[ScheduleData]:
            row = session.get(Person, person_id)
            if row is None:
                raise NotFoundError(f"人员不存在: {person_id}")
            existing_rows = list(
                session.scalars(
                    select(AccessSchedule).where(AccessSchedule.person_id == person_id)
                )
            )
            existing_key = sorted(
                (item.weekdays_mask, item.start_minute, item.end_minute)
                for item in existing_rows
            )
            new_key = sorted(
                (item.weekdays_mask, item.start_minute, item.end_minute) for item in items
            )
            if existing_key != new_key:
                for existing_row in existing_rows:
                    session.delete(existing_row)
                session.flush()
                for item in items:
                    session.add(
                        AccessSchedule(
                            person_id=person_id,
                            weekdays_mask=item.weekdays_mask,
                            start_minute=item.start_minute,
                            end_minute=item.end_minute,
                            created_at=now_db,
                        )
                    )
                row.updated_at = now_db
                session.flush()
                _bump_gallery_version(session, now)
                session.flush()
            return items

        return self._run(op)


# ---------------------------------------------------------------------------
# face_template
# ---------------------------------------------------------------------------
class SqlAlchemyFaceTemplateRepository(_RepositoryBase):
    """``face_template`` 仓储实现（新增/删除同事务递增底库版本）。"""

    _UNIQUE_MESSAGES: Mapping[str, str] = {
        "face_template.id": "人脸模板 id 已存在",
    }

    def add(
        self,
        *,
        template_id: str,
        person_id: str,
        image_path: str,
        embedding: bytes,
        embedding_dim: int,
        embedder_version: str,
        det_score: float,
        blur_score: float,
        face_size_px: float,
        source: str,
        now: datetime,
    ) -> FaceTemplateRecord:
        if not template_id:
            raise DataValidationError("template_id 不能为空")
        if not image_path:
            raise DataValidationError("image_path 不能为空")
        if not embedder_version:
            raise DataValidationError("embedder_version 不能为空")
        if source not in VALID_TEMPLATE_SOURCES:
            raise DataValidationError(f"非法的模板来源: {source!r}")
        if (
            isinstance(embedding_dim, bool)
            or not isinstance(embedding_dim, int)
            or embedding_dim <= 0
        ):
            raise DataValidationError(f"embedding_dim 必须为正整数: {embedding_dim!r}")
        if len(embedding) != embedding_dim * 4:
            raise DataValidationError(
                "embedding 字节长度必须为 "
                f"embedding_dim*4={embedding_dim * 4}，实际 {len(embedding)}"
            )
        now_db = _db_dt(now)

        def op(session: Session) -> FaceTemplateRecord:
            if session.get(Person, person_id) is None:
                raise NotFoundError(f"人员不存在: {person_id}")
            if session.get(FaceTemplate, template_id) is not None:
                raise ConflictError(f"人脸模板 id 已存在: {template_id}")
            row = FaceTemplate(
                id=template_id,
                person_id=person_id,
                image_path=image_path,
                embedding=bytes(embedding),
                embedding_dim=embedding_dim,
                embedder_version=embedder_version,
                det_score=det_score,
                blur_score=blur_score,
                face_size_px=face_size_px,
                source=source,
                created_at=now_db,
            )
            session.add(row)
            session.flush()
            _bump_gallery_version(session, now)
            session.flush()
            return _template_to_record(row)

        return self._run(op, unique_messages=self._UNIQUE_MESSAGES)

    def get(self, template_id: str) -> FaceTemplateRecord | None:
        def op(session: Session) -> FaceTemplateRecord | None:
            row = session.get(FaceTemplate, template_id)
            return _template_to_record(row) if row is not None else None

        return self._run(op)

    def list_by_person(self, person_id: str) -> list[FaceTemplateRecord]:
        def op(session: Session) -> list[FaceTemplateRecord]:
            rows = session.scalars(
                select(FaceTemplate)
                .where(FaceTemplate.person_id == person_id)
                .order_by(FaceTemplate.created_at.asc(), FaceTemplate.id.asc())
            )
            return [_template_to_record(row) for row in rows]

        return self._run(op)

    def list_all_usable(self) -> list[GalleryTemplateRecord]:
        def op(session: Session) -> list[GalleryTemplateRecord]:
            rows = session.execute(
                select(FaceTemplate, Person)
                .join(Person, FaceTemplate.person_id == Person.id)
                .order_by(
                    Person.id.asc(),
                    FaceTemplate.created_at.asc(),
                    FaceTemplate.id.asc(),
                )
            ).all()
            person_ids = {person.id for _, person in rows}
            schedules_map: dict[str, list[ScheduleData]] = {}
            if person_ids:
                schedule_rows = session.scalars(
                    select(AccessSchedule)
                    .where(AccessSchedule.person_id.in_(person_ids))
                    .order_by(AccessSchedule.id.asc())
                )
                for schedule in schedule_rows:
                    schedules_map.setdefault(schedule.person_id, []).append(
                        ScheduleData(
                            weekdays_mask=schedule.weekdays_mask,
                            start_minute=schedule.start_minute,
                            end_minute=schedule.end_minute,
                        )
                    )
            return [
                GalleryTemplateRecord(
                    template_id=template.id,
                    person_id=person.id,
                    person_no=person.person_no,
                    person_name=person.name,
                    person_status=person.status,
                    valid_from=person.valid_from,
                    valid_until=person.valid_until,
                    image_path=template.image_path,
                    embedding=bytes(template.embedding),
                    embedding_dim=template.embedding_dim,
                    embedder_version=template.embedder_version,
                    schedules=tuple(schedules_map.get(person.id, ())),
                )
                for template, person in rows
            ]

        return self._run(op)

    def delete(self, template_id: str, now: datetime) -> FaceTemplateRecord | None:
        def op(session: Session) -> FaceTemplateRecord | None:
            row = session.get(FaceTemplate, template_id)
            if row is None:
                return None
            record = _template_to_record(row)
            session.delete(row)
            session.flush()
            _bump_gallery_version(session, now)
            session.flush()
            return record

        return self._run(op)

    def count_all(self) -> int:
        def op(session: Session) -> int:
            return int(session.scalar(select(func.count()).select_from(FaceTemplate)) or 0)

        return self._run(op)

    def count_by_person(self, person_id: str) -> int:
        def op(session: Session) -> int:
            return int(
                session.scalar(
                    select(func.count())
                    .select_from(FaceTemplate)
                    .where(FaceTemplate.person_id == person_id)
                )
                or 0
            )

        return self._run(op)


# ---------------------------------------------------------------------------
# access_event
# ---------------------------------------------------------------------------
class SqlAlchemyEventRepository(_RepositoryBase):
    """``access_event`` 仓储实现（写入、筛选分页、快照状态、保留期清理）。"""

    _UNIQUE_MESSAGES: Mapping[str, str] = {
        "access_event.id": "通行事件 id 已存在",
    }

    def insert(self, event: AccessEventCreate) -> AccessEventRecord:
        if not event.id:
            raise DataValidationError("event id 不能为空")
        if event.decision not in VALID_DECISIONS:
            raise DataValidationError(f"非法的通行决策: {event.decision!r}")
        if not isinstance(event.decision_reason, str) or not event.decision_reason:
            raise DataValidationError("decision_reason 不能为空")
        if (
            isinstance(event.face_count, bool)
            or not isinstance(event.face_count, int)
            or event.face_count < 1
        ):
            raise DataValidationError(f"face_count 必须 >= 1，实际为 {event.face_count!r}")
        if event.snapshot_status not in VALID_SNAPSHOT_STATUSES:
            raise DataValidationError(f"非法的抓拍图状态: {event.snapshot_status!r}")
        if event.person_id is None and (
            event.person_no_snapshot is not None or event.person_name_snapshot is not None
        ):
            raise DataValidationError("陌生人事件（person_id 为空）的编号/姓名快照必须为空")
        occurred_at = _db_dt(event.occurred_at)
        created_at = _db_dt(event.created_at) if event.created_at is not None else occurred_at

        def op(session: Session) -> AccessEventRecord:
            if event.person_id is not None and session.get(Person, event.person_id) is None:
                raise NotFoundError(f"人员不存在: {event.person_id}")
            if session.get(AccessEvent, event.id) is not None:
                raise ConflictError(f"通行事件 id 已存在: {event.id}")
            row = AccessEvent(
                id=event.id,
                occurred_at=occurred_at,
                person_id=event.person_id,
                person_no_snapshot=event.person_no_snapshot,
                person_name_snapshot=event.person_name_snapshot,
                decision=event.decision,
                decision_reason=event.decision_reason,
                similarity=event.similarity,
                threshold_snapshot=event.threshold_snapshot,
                face_count=event.face_count,
                track_id=event.track_id,
                landmarks=event.landmarks,
                snapshot_path=event.snapshot_path,
                snapshot_status=event.snapshot_status,
                created_at=created_at,
            )
            session.add(row)
            session.flush()
            return _event_to_record(row)

        return self._run(op, unique_messages=self._UNIQUE_MESSAGES)

    def get(self, event_id: str) -> AccessEventRecord | None:
        def op(session: Session) -> AccessEventRecord | None:
            row = session.get(AccessEvent, event_id)
            return _event_to_record(row) if row is not None else None

        return self._run(op)

    def list(self, filters: EventListFilter | None = None) -> EventPage:
        f = filters or EventListFilter()
        _validate_page(f.page, f.page_size)
        if f.decision is not None and f.decision not in VALID_DECISIONS:
            raise DataValidationError(f"非法的通行决策: {f.decision!r}")

        conditions: list[Any] = []
        if f.occurred_from is not None:
            conditions.append(AccessEvent.occurred_at >= _db_dt(f.occurred_from))
        if f.occurred_to is not None:
            conditions.append(AccessEvent.occurred_at < _db_dt(f.occurred_to))
        if f.person_id is not None:
            conditions.append(AccessEvent.person_id == f.person_id)
        if f.decision is not None:
            conditions.append(AccessEvent.decision == f.decision)
        if f.decision_reasons is not None:
            reasons = tuple(f.decision_reasons)
            if not reasons:
                return EventPage(items=(), total=0, page=f.page, page_size=f.page_size)
            conditions.append(AccessEvent.decision_reason.in_(reasons))
        if f.is_stranger is not None:
            conditions.append(
                AccessEvent.person_id.is_(None)
                if f.is_stranger
                else AccessEvent.person_id.is_not(None)
            )
        keyword = f.query.strip() if f.query else ""
        if keyword:
            pattern = f"%{_escape_like(keyword)}%"
            conditions.append(
                or_(
                    AccessEvent.person_no_snapshot.like(pattern, escape="\\"),
                    AccessEvent.person_name_snapshot.like(pattern, escape="\\"),
                )
            )

        def op(session: Session) -> EventPage:
            count_stmt = select(func.count()).select_from(AccessEvent)
            if conditions:
                count_stmt = count_stmt.where(*conditions)
            total = int(session.scalar(count_stmt) or 0)
            stmt = select(AccessEvent)
            if conditions:
                stmt = stmt.where(*conditions)
            rows = list(
                session.scalars(
                    stmt.order_by(AccessEvent.occurred_at.desc(), AccessEvent.id.desc())
                    .offset((f.page - 1) * f.page_size)
                    .limit(f.page_size)
                )
            )
            return EventPage(
                items=tuple(_event_to_record(row) for row in rows),
                total=total,
                page=f.page,
                page_size=f.page_size,
            )

        return self._run(op)

    def set_snapshot_status(self, event_id: str, status: str) -> bool:
        if status not in VALID_SNAPSHOT_STATUSES:
            raise DataValidationError(f"非法的抓拍图状态: {status!r}")

        def op(session: Session) -> bool:
            row = session.get(AccessEvent, event_id)
            if row is None:
                return False
            if row.snapshot_status != status:
                row.snapshot_status = status
                session.flush()
            return True

        return self._run(op)

    def mark_snapshots_expired(self, event_ids: Sequence[str]) -> int:
        ids = [event_id for event_id in event_ids if event_id]
        if not ids:
            return 0

        def op(session: Session) -> int:
            changed = 0
            for start in range(0, len(ids), MAX_BATCH_SIZE):
                chunk = ids[start : start + MAX_BATCH_SIZE]
                result = session.execute(
                    update(AccessEvent)
                    .where(
                        AccessEvent.id.in_(chunk),
                        AccessEvent.snapshot_status == "stored",
                    )
                    .values(snapshot_status="expired")
                    .execution_options(synchronize_session=False)
                )
                changed += _affected_rows(result)
            return changed

        return self._run(op)

    def list_snapshot_cleanup_candidates(
        self, cutoff: datetime, limit: int = 500
    ) -> builtins.list[SnapshotCandidate]:
        _validate_batch_size(limit)
        cutoff_db = _db_dt(cutoff)

        def op(session: Session) -> list[SnapshotCandidate]:
            rows = session.execute(
                select(AccessEvent.id, AccessEvent.snapshot_path)
                .where(
                    AccessEvent.occurred_at < cutoff_db,
                    AccessEvent.snapshot_status == "stored",
                    AccessEvent.snapshot_path.is_not(None),
                    AccessEvent.snapshot_path != "",
                )
                .order_by(AccessEvent.occurred_at.asc(), AccessEvent.id.asc())
                .limit(limit)
            ).all()
            return [
                SnapshotCandidate(event_id=str(event_id), snapshot_path=str(snapshot_path))
                for event_id, snapshot_path in rows
            ]

        return self._run(op)

    def delete_before(self, cutoff: datetime, batch_size: int = 500) -> int:
        _validate_batch_size(batch_size)
        cutoff_db = _db_dt(cutoff)

        def op(session: Session) -> int:
            subquery = (
                select(AccessEvent.id)
                .where(AccessEvent.occurred_at < cutoff_db)
                .order_by(AccessEvent.occurred_at.asc(), AccessEvent.id.asc())
                .limit(batch_size)
            )
            result = session.execute(
                delete(AccessEvent)
                .where(AccessEvent.id.in_(subquery))
                .execution_options(synchronize_session=False)
            )
            return _affected_rows(result)

        return self._run(op)

    def count_before(self, cutoff: datetime) -> int:
        cutoff_db = _db_dt(cutoff)

        def op(session: Session) -> int:
            return int(
                session.scalar(
                    select(func.count())
                    .select_from(AccessEvent)
                    .where(AccessEvent.occurred_at < cutoff_db)
                )
                or 0
            )

        return self._run(op)

    def count_all(self) -> int:
        def op(session: Session) -> int:
            return int(session.scalar(select(func.count()).select_from(AccessEvent)) or 0)

        return self._run(op)


# ---------------------------------------------------------------------------
# admin_user
# ---------------------------------------------------------------------------
class SqlAlchemyAdminUserRepository(_RepositoryBase):
    """``admin_user`` 仓储实现（单管理员，id 固定为 1）。"""

    _UNIQUE_MESSAGES: Mapping[str, str] = {
        "admin_user.username": "管理员用户名已存在",
        "admin_user.id": "管理员记录已存在",
    }

    def get(self) -> AdminUserRecord | None:
        def op(session: Session) -> AdminUserRecord | None:
            row = session.get(AdminUser, ADMIN_USER_ID)
            return _admin_to_record(row) if row is not None else None

        return self._run(op)

    def get_by_username(self, username: str) -> AdminUserRecord | None:
        def op(session: Session) -> AdminUserRecord | None:
            row = session.scalar(select(AdminUser).where(AdminUser.username == username))
            return _admin_to_record(row) if row is not None else None

        return self._run(op)

    def ensure_initial(
        self,
        *,
        username: str,
        password_hash: str,
        must_change_password: bool = True,
        now: datetime,
    ) -> AdminUserRecord:
        if not username or not username.strip():
            raise DataValidationError("管理员用户名不能为空")
        if not password_hash:
            raise DataValidationError("管理员口令哈希不能为空")
        now_db = _db_dt(now)

        def op(session: Session) -> AdminUserRecord:
            existing = session.get(AdminUser, ADMIN_USER_ID)
            if existing is not None:
                return _admin_to_record(existing)
            row = AdminUser(
                id=ADMIN_USER_ID,
                username=username,
                password_hash=password_hash,
                must_change_password=1 if must_change_password else 0,
                password_changed_at=now_db,
                last_login_at=None,
                created_at=now_db,
                updated_at=now_db,
            )
            session.add(row)
            session.flush()
            return _admin_to_record(row)

        try:
            return self._run(op, unique_messages=self._UNIQUE_MESSAGES)
        except ConflictError:
            # 并发首次初始化：另一进程已写入，读回已有行
            existing = self.get()
            if existing is not None:
                return existing
            raise

    def update_password(
        self, admin_id: int, password_hash: str, now: datetime
    ) -> AdminUserRecord:
        if not password_hash:
            raise DataValidationError("管理员口令哈希不能为空")
        now_db = _db_dt(now)

        def op(session: Session) -> AdminUserRecord:
            row = session.get(AdminUser, admin_id)
            if row is None:
                raise NotFoundError(f"管理员不存在: id={admin_id}")
            row.password_hash = password_hash
            row.must_change_password = 0
            row.password_changed_at = now_db
            row.updated_at = now_db
            session.flush()
            return _admin_to_record(row)

        return self._run(op)

    def update_last_login(self, admin_id: int, now: datetime) -> AdminUserRecord:
        now_db = _db_dt(now)

        def op(session: Session) -> AdminUserRecord:
            row = session.get(AdminUser, admin_id)
            if row is None:
                raise NotFoundError(f"管理员不存在: id={admin_id}")
            row.last_login_at = now_db
            row.updated_at = now_db
            session.flush()
            return _admin_to_record(row)

        return self._run(op)


# ---------------------------------------------------------------------------
# admin_session
# ---------------------------------------------------------------------------
class SqlAlchemyAdminSessionRepository(_RepositoryBase):
    """``admin_session`` 仓储实现。"""

    _UNIQUE_MESSAGES: Mapping[str, str] = {
        "admin_session.id": "会话 id 已存在",
    }

    def create(
        self,
        *,
        session_id: str,
        admin_id: int,
        created_at: datetime,
        expires_at: datetime,
        last_seen_at: datetime | None = None,
    ) -> AdminSessionRecord:
        if not session_id:
            raise DataValidationError("session_id 不能为空")
        created_db = _db_dt(created_at)
        expires_db = _db_dt(expires_at)
        last_seen_db = _db_dt(last_seen_at) if last_seen_at is not None else created_db
        if expires_db <= created_db:
            raise DataValidationError("expires_at 必须晚于 created_at")

        def op(session: Session) -> AdminSessionRecord:
            if session.get(AdminUser, admin_id) is None:
                raise NotFoundError(f"管理员不存在: id={admin_id}")
            if session.get(AdminSession, session_id) is not None:
                raise ConflictError(f"会话 id 已存在: {session_id}")
            row = AdminSession(
                id=session_id,
                admin_id=admin_id,
                created_at=created_db,
                expires_at=expires_db,
                last_seen_at=last_seen_db,
                revoked_at=None,
            )
            session.add(row)
            session.flush()
            return _session_to_record(row)

        return self._run(op, unique_messages=self._UNIQUE_MESSAGES)

    def get(self, session_id: str) -> AdminSessionRecord | None:
        def op(session: Session) -> AdminSessionRecord | None:
            row = session.get(AdminSession, session_id)
            return _session_to_record(row) if row is not None else None

        return self._run(op)

    def update_last_seen(self, session_id: str, now: datetime) -> bool:
        now_db = _db_dt(now)

        def op(session: Session) -> bool:
            row = session.get(AdminSession, session_id)
            if row is None:
                return False
            row.last_seen_at = now_db
            session.flush()
            return True

        return self._run(op)

    def revoke(self, session_id: str, now: datetime) -> bool:
        now_db = _db_dt(now)

        def op(session: Session) -> bool:
            row = session.get(AdminSession, session_id)
            if row is None:
                return False
            if row.revoked_at is None:
                row.revoked_at = now_db
                session.flush()
            return True

        return self._run(op)

    def revoke_all_for_admin(
        self, admin_id: int, now: datetime, *, exclude_session_id: str | None = None
    ) -> int:
        now_db = _db_dt(now)

        def op(session: Session) -> int:
            stmt = (
                update(AdminSession)
                .where(AdminSession.admin_id == admin_id, AdminSession.revoked_at.is_(None))
                .values(revoked_at=now_db)
                .execution_options(synchronize_session=False)
            )
            if exclude_session_id is not None:
                stmt = stmt.where(AdminSession.id != exclude_session_id)
            result = session.execute(stmt)
            return _affected_rows(result)

        return self._run(op)

    def delete_expired(self, cutoff: datetime, batch_size: int = 500) -> int:
        _validate_batch_size(batch_size)
        cutoff_db = _db_dt(cutoff)

        def op(session: Session) -> int:
            condition = or_(
                AdminSession.expires_at < cutoff_db,
                (AdminSession.revoked_at.is_not(None)) & (AdminSession.revoked_at < cutoff_db),
            )
            subquery = (
                select(AdminSession.id)
                .where(condition)
                .order_by(AdminSession.expires_at.asc(), AdminSession.id.asc())
                .limit(batch_size)
            )
            result = session.execute(
                delete(AdminSession)
                .where(AdminSession.id.in_(subquery))
                .execution_options(synchronize_session=False)
            )
            return _affected_rows(result)

        return self._run(op)


# ---------------------------------------------------------------------------
# 组装辅助
# ---------------------------------------------------------------------------
class Repositories:
    """一组仓储实例的容器（便于组装根一次性构建与注入）。"""

    __slots__ = (
        "admin_session",
        "admin_user",
        "event",
        "face_template",
        "gallery_state",
        "person",
    )

    def __init__(self, database: Database) -> None:
        self.person = SqlAlchemyPersonRepository(database)
        self.face_template = SqlAlchemyFaceTemplateRepository(database)
        self.event = SqlAlchemyEventRepository(database)
        self.admin_user = SqlAlchemyAdminUserRepository(database)
        self.admin_session = SqlAlchemyAdminSessionRepository(database)
        self.gallery_state = SqlAlchemyGalleryStateRepository(database)


def create_repositories(database: Database) -> Repositories:
    """基于同一个 :class:`Database` 构建全部仓储。"""
    return Repositories(database)


__all__ = [
    "ADMIN_USER_ID",
    "GALLERY_STATE_ID",
    "MAX_BATCH_SIZE",
    "MAX_PAGE_SIZE",
    "MAX_SCHEDULES_PER_PERSON",
    "VALID_DECISIONS",
    "VALID_PERSON_STATUSES",
    "VALID_SNAPSHOT_STATUSES",
    "VALID_TEMPLATE_SOURCES",
    "Repositories",
    "SqlAlchemyAdminSessionRepository",
    "SqlAlchemyAdminUserRepository",
    "SqlAlchemyEventRepository",
    "SqlAlchemyFaceTemplateRepository",
    "SqlAlchemyGalleryStateRepository",
    "SqlAlchemyPersonRepository",
    "create_repositories",
]
