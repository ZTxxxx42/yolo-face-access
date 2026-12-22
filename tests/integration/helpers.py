"""集成测试辅助函数（非 fixture）。"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from alembic.config import Config

from face_access.application.ports import (
    AccessEventCreate,
    AdminSessionRepository,
    AdminUserRepository,
    EventRepository,
    FaceTemplateRepository,
    GalleryStateRepository,
    PersonRepository,
    ScheduleData,
)
from face_access.infrastructure.db.repository import Repositories

REPO_ROOT = Path(__file__).resolve().parents[2]


def make_alembic_config() -> Config:
    """构建指向仓库 ``migrations/`` 的 Alembic 配置。"""
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    cfg.set_main_option("prepend_sys_path", str(REPO_ROOT / "src"))
    return cfg


def utc(*args: int) -> datetime:
    """构造带 UTC 时区的 datetime，例如 ``utc(2026, 1, 2, 3, 4, 5)``。"""
    return datetime(*args, tzinfo=UTC)


def naive(*args: int) -> datetime:
    """构造 UTC naive datetime。"""
    return datetime(*args)


def assert_implements_port(repos: Repositories) -> None:
    """运行时确认仓储实现全部端口 Protocol。"""
    assert isinstance(repos.person, PersonRepository)
    assert isinstance(repos.face_template, FaceTemplateRepository)
    assert isinstance(repos.event, EventRepository)
    assert isinstance(repos.admin_user, AdminUserRepository)
    assert isinstance(repos.admin_session, AdminSessionRepository)
    assert isinstance(repos.gallery_state, GalleryStateRepository)


def sample_schedules(*triples: tuple[int, int, int]) -> list[ScheduleData]:
    return [ScheduleData(weekdays_mask=m, start_minute=s, end_minute=e) for m, s, e in triples]


def make_event(
    event_id: str,
    *,
    occurred_at: datetime | None = None,
    person_id: str | None = None,
    person_no: str | None = None,
    person_name: str | None = None,
    decision: str = "allowed",
    decision_reason: str = "allowed",
    snapshot_path: str | None = None,
    snapshot_status: str = "stored",
    **overrides: object,
) -> AccessEventCreate:
    """构造事件插入 DTO 的测试辅助。"""
    payload: dict[str, object] = {
        "id": event_id,
        "occurred_at": occurred_at or utc(2026, 1, 2, 3, 4, 5),
        "person_id": person_id,
        "person_no_snapshot": person_no,
        "person_name_snapshot": person_name,
        "decision": decision,
        "decision_reason": decision_reason,
        "similarity": 0.9 if person_id is not None else None,
        "threshold_snapshot": 0.6,
        "face_count": 1,
        "track_id": None,
        "landmarks": None,
        "snapshot_path": snapshot_path,
        "snapshot_status": snapshot_status,
        "created_at": None,
    }
    payload.update(overrides)
    return AccessEventCreate(**payload)  # type: ignore[arg-type]
