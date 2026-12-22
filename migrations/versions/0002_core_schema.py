"""M2 核心表结构：人员、权限时段、人脸模板、通行事件、管理员、会话、底库版本。

Revision ID: 0002_core_schema
Revises: 0001_initial
Create Date: 2026-12-22

与 DESIGN 4.2 表结构、4.3 并发设置一致。约束名与 ``infrastructure.db.orm`` 保持一致。
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_core_schema"
down_revision: str | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """创建全部 7 张业务表、索引与初始底库版本行。"""
    op.create_table(
        "person",
        sa.Column("id", sa.Text(), nullable=False),
        sa.Column("person_no", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False, server_default=sa.text("'active'")),
        sa.Column("valid_from", sa.Date(), nullable=True),
        sa.Column("valid_until", sa.Date(), nullable=True),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=False), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=False), nullable=False),
        sa.Column("disabled_at", sa.DateTime(timezone=False), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_person"),
        sa.CheckConstraint("status IN ('active', 'disabled')", name="ck_person_status"),
        sa.CheckConstraint("length(person_no) BETWEEN 1 AND 32", name="ck_person_person_no_len"),
        sa.CheckConstraint("length(name) BETWEEN 1 AND 64", name="ck_person_name_len"),
        sa.CheckConstraint("note IS NULL OR length(note) <= 255", name="ck_person_note_len"),
        sa.CheckConstraint(
            "valid_from IS NULL OR valid_until IS NULL OR valid_from <= valid_until",
            name="ck_person_valid_range",
        ),
    )
    op.create_index("uq_person_person_no", "person", ["person_no"], unique=True)
    op.create_index("ix_person_status", "person", ["status"], unique=False)

    op.create_table(
        "admin_user",
        sa.Column("id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("username", sa.Text(), nullable=False),
        sa.Column("password_hash", sa.Text(), nullable=False),
        sa.Column(
            "must_change_password", sa.Integer(), nullable=False, server_default=sa.text("0")
        ),
        sa.Column("password_changed_at", sa.DateTime(timezone=False), nullable=False),
        sa.Column("last_login_at", sa.DateTime(timezone=False), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=False), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=False), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_admin_user"),
        sa.CheckConstraint("id = 1", name="ck_admin_user_single_row"),
        sa.CheckConstraint(
            "must_change_password IN (0, 1)", name="ck_admin_user_must_change_password"
        ),
    )
    op.create_index("uq_admin_user_username", "admin_user", ["username"], unique=True)

    op.create_table(
        "access_schedule",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("person_id", sa.Text(), nullable=False),
        sa.Column("weekdays_mask", sa.Integer(), nullable=False),
        sa.Column("start_minute", sa.Integer(), nullable=False),
        sa.Column("end_minute", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=False), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_access_schedule"),
        sa.ForeignKeyConstraint(
            ["person_id"],
            ["person.id"],
            name="fk_access_schedule_person",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "weekdays_mask BETWEEN 1 AND 127", name="ck_access_schedule_weekdays_mask"
        ),
        sa.CheckConstraint("start_minute BETWEEN 0 AND 1439", name="ck_access_schedule_start_minute"),
        sa.CheckConstraint("end_minute BETWEEN 0 AND 1439", name="ck_access_schedule_end_minute"),
        sa.CheckConstraint("start_minute != end_minute", name="ck_access_schedule_not_equal"),
        sqlite_autoincrement=True,
    )
    op.create_index("ix_access_schedule_person_id", "access_schedule", ["person_id"], unique=False)

    op.create_table(
        "face_template",
        sa.Column("id", sa.Text(), nullable=False),
        sa.Column("person_id", sa.Text(), nullable=False),
        sa.Column("image_path", sa.Text(), nullable=False),
        sa.Column("embedding", sa.LargeBinary(), nullable=False),
        sa.Column("embedding_dim", sa.Integer(), nullable=False, server_default=sa.text("512")),
        sa.Column("embedder_version", sa.Text(), nullable=False),
        sa.Column("det_score", sa.Float(), nullable=False),
        sa.Column("blur_score", sa.Float(), nullable=False),
        sa.Column("face_size_px", sa.Float(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=False), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_face_template"),
        sa.ForeignKeyConstraint(
            ["person_id"],
            ["person.id"],
            name="fk_face_template_person",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint("source IN ('upload', 'camera_capture')", name="ck_face_template_source"),
        sa.CheckConstraint("embedding_dim > 0", name="ck_face_template_embedding_dim"),
        sa.CheckConstraint(
            "length(embedding) = embedding_dim * 4", name="ck_face_template_embedding_len"
        ),
    )
    op.create_index("ix_face_template_person_id", "face_template", ["person_id"], unique=False)

    op.create_table(
        "access_event",
        sa.Column("id", sa.Text(), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=False), nullable=False),
        sa.Column("person_id", sa.Text(), nullable=True),
        sa.Column("person_no_snapshot", sa.Text(), nullable=True),
        sa.Column("person_name_snapshot", sa.Text(), nullable=True),
        sa.Column("decision", sa.Text(), nullable=False),
        sa.Column("decision_reason", sa.Text(), nullable=False),
        sa.Column("similarity", sa.Float(), nullable=True),
        sa.Column("threshold_snapshot", sa.Float(), nullable=False),
        sa.Column("face_count", sa.Integer(), nullable=False),
        sa.Column("track_id", sa.Integer(), nullable=True),
        sa.Column("landmarks", sa.Text(), nullable=True),
        sa.Column("snapshot_path", sa.Text(), nullable=True),
        sa.Column(
            "snapshot_status", sa.Text(), nullable=False, server_default=sa.text("'stored'")
        ),
        sa.Column("created_at", sa.DateTime(timezone=False), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_access_event"),
        sa.ForeignKeyConstraint(["person_id"], ["person.id"], name="fk_access_event_person"),
        sa.CheckConstraint("decision IN ('allowed', 'denied')", name="ck_access_event_decision"),
        sa.CheckConstraint("face_count >= 1", name="ck_access_event_face_count"),
        sa.CheckConstraint(
            "snapshot_status IN ('stored', 'expired', 'missing')",
            name="ck_access_event_snapshot_status",
        ),
    )
    op.create_index("ix_access_event_occurred_at", "access_event", ["occurred_at"], unique=False)
    op.create_index(
        "ix_access_event_person_id_occurred_at",
        "access_event",
        ["person_id", "occurred_at"],
        unique=False,
    )
    op.create_index(
        "ix_access_event_decision_occurred_at",
        "access_event",
        ["decision", "occurred_at"],
        unique=False,
    )
    op.create_index(
        "ix_access_event_decision_reason_occurred_at",
        "access_event",
        ["decision_reason", "occurred_at"],
        unique=False,
    )

    op.create_table(
        "admin_session",
        sa.Column("id", sa.Text(), nullable=False),
        sa.Column("admin_id", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=False), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=False), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=False), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=False), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_admin_session"),
        sa.ForeignKeyConstraint(["admin_id"], ["admin_user.id"], name="fk_admin_session_admin"),
    )
    op.create_index("ix_admin_session_expires_at", "admin_session", ["expires_at"], unique=False)
    op.create_index("ix_admin_session_admin_id", "admin_session", ["admin_id"], unique=False)

    op.create_table(
        "gallery_state",
        sa.Column("id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=False), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_gallery_state"),
        sa.CheckConstraint("id = 1", name="ck_gallery_state_single_row"),
        sa.CheckConstraint("version >= 1", name="ck_gallery_state_version"),
    )
    # 初始单例行：version = 1（updated_at 使用 SQLite CURRENT_TIMESTAMP，UTC）
    op.execute(
        "INSERT INTO gallery_state (id, version, updated_at) "
        "VALUES (1, 1, CURRENT_TIMESTAMP)"
    )


def downgrade() -> None:
    """删除全部索引与 7 张业务表（alembic_version 由 Alembic 管理）。"""
    op.drop_index("ix_admin_session_admin_id", table_name="admin_session")
    op.drop_index("ix_admin_session_expires_at", table_name="admin_session")
    op.drop_table("admin_session")

    op.drop_index("ix_access_event_decision_reason_occurred_at", table_name="access_event")
    op.drop_index("ix_access_event_decision_occurred_at", table_name="access_event")
    op.drop_index("ix_access_event_person_id_occurred_at", table_name="access_event")
    op.drop_index("ix_access_event_occurred_at", table_name="access_event")
    op.drop_table("access_event")

    op.drop_index("ix_face_template_person_id", table_name="face_template")
    op.drop_table("face_template")

    op.drop_index("ix_access_schedule_person_id", table_name="access_schedule")
    op.drop_table("access_schedule")

    op.drop_index("uq_admin_user_username", table_name="admin_user")
    op.drop_table("admin_user")

    op.drop_index("ix_person_status", table_name="person")
    op.drop_index("uq_person_person_no", table_name="person")
    op.drop_table("person")

    op.drop_table("gallery_state")
