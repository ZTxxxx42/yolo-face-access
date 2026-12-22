"""SQLAlchemy 2.0 Declarative ORM 映射（与迁移 ``0002_core_schema`` 严格一致）。

约定（DESIGN 4.2）：
- 时间列使用 ``DateTime(timezone=False)`` 存 UTC naive ``datetime``；
- 布尔语义列（``must_change_password``）使用 ``Integer`` 0/1；
- 特征向量存 ``LargeBinary``（float32 小端，长度 = ``embedding_dim * 4``）；
- 主键业务表使用 UUIDv4 字符串（``Text``）；
- 不定义 ORM relationship（级联由数据库外键 ON DELETE CASCADE 保证，查询显式 JOIN）。
"""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import (
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    Text,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """所有 ORM 模型的声明式基类（``Base.metadata`` 供 Alembic 使用）。"""


class Person(Base):
    """人员表（禁止物理删除）。"""

    __tablename__ = "person"
    __table_args__ = (
        CheckConstraint("status IN ('active', 'disabled')", name="ck_person_status"),
        CheckConstraint("length(person_no) BETWEEN 1 AND 32", name="ck_person_person_no_len"),
        CheckConstraint("length(name) BETWEEN 1 AND 64", name="ck_person_name_len"),
        CheckConstraint("note IS NULL OR length(note) <= 255", name="ck_person_note_len"),
        CheckConstraint(
            "valid_from IS NULL OR valid_until IS NULL OR valid_from <= valid_until",
            name="ck_person_valid_range",
        ),
        Index("uq_person_person_no", "person_no", unique=True),
        Index("ix_person_status", "status"),
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    person_no: Mapped[str] = mapped_column(Text, nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'active'"))
    valid_from: Mapped[date | None] = mapped_column(Date, nullable=True)
    valid_until: Mapped[date | None] = mapped_column(Date, nullable=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    disabled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=False), nullable=True)


class AccessSchedule(Base):
    """通行权限：每日允许时段规则。"""

    __tablename__ = "access_schedule"
    __table_args__ = (
        CheckConstraint(
            "weekdays_mask BETWEEN 1 AND 127", name="ck_access_schedule_weekdays_mask"
        ),
        CheckConstraint("start_minute BETWEEN 0 AND 1439", name="ck_access_schedule_start_minute"),
        CheckConstraint("end_minute BETWEEN 0 AND 1439", name="ck_access_schedule_end_minute"),
        CheckConstraint("start_minute != end_minute", name="ck_access_schedule_not_equal"),
        Index("ix_access_schedule_person_id", "person_id"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    person_id: Mapped[str] = mapped_column(
        Text,
        ForeignKey("person.id", ondelete="CASCADE", name="fk_access_schedule_person"),
        nullable=False,
    )
    weekdays_mask: Mapped[int] = mapped_column(Integer, nullable=False)
    start_minute: Mapped[int] = mapped_column(Integer, nullable=False)
    end_minute: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)


class FaceTemplate(Base):
    """人脸模板（人脸注册结果；特征以 float32 小端 BLOB 存储）。"""

    __tablename__ = "face_template"
    __table_args__ = (
        CheckConstraint(
            "source IN ('upload', 'camera_capture')", name="ck_face_template_source"
        ),
        CheckConstraint("embedding_dim > 0", name="ck_face_template_embedding_dim"),
        CheckConstraint(
            "length(embedding) = embedding_dim * 4", name="ck_face_template_embedding_len"
        ),
        Index("ix_face_template_person_id", "person_id"),
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    person_id: Mapped[str] = mapped_column(
        Text,
        ForeignKey("person.id", ondelete="CASCADE", name="fk_face_template_person"),
        nullable=False,
    )
    image_path: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    embedding_dim: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("512")
    )
    embedder_version: Mapped[str] = mapped_column(Text, nullable=False)
    det_score: Mapped[float] = mapped_column(Float, nullable=False)
    blur_score: Mapped[float] = mapped_column(Float, nullable=False)
    face_size_px: Mapped[float] = mapped_column(Float, nullable=False)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)


class AccessEvent(Base):
    """通行事件（含拒绝与陌生人；快照冗余保存当时编号/姓名）。"""

    __tablename__ = "access_event"
    __table_args__ = (
        CheckConstraint("decision IN ('allowed', 'denied')", name="ck_access_event_decision"),
        CheckConstraint("face_count >= 1", name="ck_access_event_face_count"),
        CheckConstraint(
            "snapshot_status IN ('stored', 'expired', 'missing')",
            name="ck_access_event_snapshot_status",
        ),
        Index("ix_access_event_occurred_at", "occurred_at"),
        Index("ix_access_event_person_id_occurred_at", "person_id", "occurred_at"),
        Index("ix_access_event_decision_occurred_at", "decision", "occurred_at"),
        Index(
            "ix_access_event_decision_reason_occurred_at", "decision_reason", "occurred_at"
        ),
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    person_id: Mapped[str | None] = mapped_column(
        Text,
        ForeignKey("person.id", name="fk_access_event_person"),
        nullable=True,
    )
    person_no_snapshot: Mapped[str | None] = mapped_column(Text, nullable=True)
    person_name_snapshot: Mapped[str | None] = mapped_column(Text, nullable=True)
    decision: Mapped[str] = mapped_column(Text, nullable=False)
    decision_reason: Mapped[str] = mapped_column(Text, nullable=False)
    similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    threshold_snapshot: Mapped[float] = mapped_column(Float, nullable=False)
    face_count: Mapped[int] = mapped_column(Integer, nullable=False)
    track_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    landmarks: Mapped[str | None] = mapped_column(Text, nullable=True)
    snapshot_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    snapshot_status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'stored'")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)


class AdminUser(Base):
    """管理员账号（单管理员，id 固定为 1）。"""

    __tablename__ = "admin_user"
    __table_args__ = (
        CheckConstraint("id = 1", name="ck_admin_user_single_row"),
        CheckConstraint(
            "must_change_password IN (0, 1)", name="ck_admin_user_must_change_password"
        ),
        Index("uq_admin_user_username", "username", unique=True),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    username: Mapped[str] = mapped_column(Text, nullable=False)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    must_change_password: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    password_changed_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    last_login_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=False), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)


class AdminSession(Base):
    """管理员会话（id 为随机令牌的 SHA-256 十六进制摘要，不存明文令牌）。"""

    __tablename__ = "admin_session"
    __table_args__ = (
        Index("ix_admin_session_expires_at", "expires_at"),
        Index("ix_admin_session_admin_id", "admin_id"),
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    admin_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("admin_user.id", name="fk_admin_session_admin"),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=False), nullable=True)


class GalleryState(Base):
    """人脸底库版本单例（初始行 id=1, version=1）。"""

    __tablename__ = "gallery_state"
    __table_args__ = (
        CheckConstraint("id = 1", name="ck_gallery_state_single_row"),
        CheckConstraint("version >= 1", name="ck_gallery_state_version"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)


__all__ = [
    "AccessEvent",
    "AccessSchedule",
    "AdminSession",
    "AdminUser",
    "Base",
    "FaceTemplate",
    "GalleryState",
    "Person",
]
