"""Alembic 迁移与 schema 版本校验测试（DESIGN 4.2 / 10.3 M2）。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from alembic import command
from helpers import make_alembic_config
from sqlalchemy import CheckConstraint, ForeignKeyConstraint, create_engine, inspect

from face_access.infrastructure.db import schema_version
from face_access.infrastructure.db.orm import Base

EXPECTED_TABLES = {
    "person",
    "access_schedule",
    "face_template",
    "access_event",
    "admin_user",
    "admin_session",
    "gallery_state",
}

EXPECTED_INDEXES: dict[str, set[str]] = {
    "person": {"uq_person_person_no", "ix_person_status"},
    "admin_user": {"uq_admin_user_username"},
    "access_schedule": {"ix_access_schedule_person_id"},
    "face_template": {"ix_face_template_person_id"},
    "access_event": {
        "ix_access_event_occurred_at",
        "ix_access_event_person_id_occurred_at",
        "ix_access_event_decision_occurred_at",
        "ix_access_event_decision_reason_occurred_at",
    },
    "admin_session": {"ix_admin_session_expires_at", "ix_admin_session_admin_id"},
}


def _sqlite_master_sql(db_path: Path, table: str) -> str:
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        return str(row[0]) if row and row[0] else ""
    finally:
        conn.close()


def test_upgrade_head_creates_all_tables_indexes_and_seed_row(migrated_db_path: Path) -> None:
    engine = create_engine(f"sqlite:///{migrated_db_path}")
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names()) - {"alembic_version"}
        assert tables == EXPECTED_TABLES

        for table, expected_names in EXPECTED_INDEXES.items():
            actual = {idx["name"]: bool(idx["unique"]) for idx in inspector.get_indexes(table)}
            assert set(actual) == expected_names, table
        # 唯一索引标记
        person_indexes = {i["name"]: bool(i["unique"]) for i in inspector.get_indexes("person")}
        assert person_indexes["uq_person_person_no"] is True
        assert person_indexes["ix_person_status"] is False
        admin_indexes = {
            i["name"]: bool(i["unique"]) for i in inspector.get_indexes("admin_user")
        }
        assert admin_indexes["uq_admin_user_username"] is True

        with engine.connect() as conn:
            row = conn.exec_driver_sql(
                "SELECT id, version, updated_at FROM gallery_state"
            ).one()
            assert row[0] == 1
            assert row[1] == 1
            assert row[2] is not None
    finally:
        engine.dispose()


def test_autoincrement_and_foreign_key_actions(migrated_db_path: Path) -> None:
    schedule_sql = _sqlite_master_sql(migrated_db_path, "access_schedule")
    assert "AUTOINCREMENT" in schedule_sql.upper()

    engine = create_engine(f"sqlite:///{migrated_db_path}")
    try:
        inspector = inspect(engine)
        fks = inspector.get_foreign_keys("access_schedule")
        assert len(fks) == 1
        assert fks[0]["referred_table"] == "person"
        assert fks[0]["options"].get("ondelete", "").upper() == "CASCADE"

        template_fks = inspector.get_foreign_keys("face_template")
        assert template_fks[0]["referred_table"] == "person"
        assert template_fks[0]["options"].get("ondelete", "").upper() == "CASCADE"

        event_fks = inspector.get_foreign_keys("access_event")
        assert event_fks[0]["referred_table"] == "person"
        # 事件表禁止级联删除人员（保留审计快照语义）
        assert not event_fks[0]["options"].get("ondelete")

        session_fks = inspector.get_foreign_keys("admin_session")
        assert session_fks[0]["referred_table"] == "admin_user"
    finally:
        engine.dispose()


def test_migration_matches_orm_metadata(migrated_db_path: Path) -> None:
    """迁移创建的表结构与 ORM 声明（列、索引、CHECK、外键）保持一致。"""
    engine = create_engine(f"sqlite:///{migrated_db_path}")
    try:
        inspector = inspect(engine)
        for table_name, table in Base.metadata.tables.items():
            db_columns = {col["name"]: col for col in inspector.get_columns(table_name)}
            assert set(db_columns) == set(table.columns.keys()), table_name
            for column in table.columns:
                db_col = db_columns[column.name]
                assert bool(db_col["nullable"]) == bool(column.nullable), (
                    f"{table_name}.{column.name}"
                )
            pk = inspector.get_pk_constraint(table_name)["constrained_columns"]
            assert pk == [c.name for c in table.primary_key.columns], table_name

            expected_indexes = {
                index.name: bool(index.unique) for index in table.indexes if index.name
            }
            actual_indexes = {
                idx["name"]: bool(idx["unique"]) for idx in inspector.get_indexes(table_name)
            }
            assert actual_indexes == expected_indexes, table_name

            sql = _sqlite_master_sql(migrated_db_path, table_name)
            expected_checks = {
                constraint.name
                for constraint in table.constraints
                if isinstance(constraint, CheckConstraint) and constraint.name
            }
            for check_name in expected_checks:
                assert check_name in sql, f"缺少 CHECK 约束 {check_name}"

            expected_fks = {
                (fk.name, fk.ondelete)
                for fk in table.constraints
                if isinstance(fk, ForeignKeyConstraint)
            }
            actual_fks = {
                (fk["name"], (fk["options"].get("ondelete") or None))
                for fk in inspector.get_foreign_keys(table_name)
            }
            assert actual_fks == expected_fks, table_name
    finally:
        engine.dispose()


def test_downgrade_to_base_and_reupgrade(migrated_db_path: Path) -> None:
    cfg = make_alembic_config()
    command.downgrade(cfg, "base")

    engine = create_engine(f"sqlite:///{migrated_db_path}")
    try:
        inspector = inspect(engine)
        remaining = set(inspector.get_table_names())
        assert remaining <= {"alembic_version"}
        assert schema_version.read_schema_version(migrated_db_path) is None
    finally:
        engine.dispose()

    command.upgrade(cfg, "head")
    engine = create_engine(f"sqlite:///{migrated_db_path}")
    try:
        tables = set(inspect(engine).get_table_names()) - {"alembic_version"}
        assert tables == EXPECTED_TABLES
        with engine.connect() as conn:
            assert conn.exec_driver_sql("SELECT version FROM gallery_state").scalar_one() == 1
    finally:
        engine.dispose()


def test_schema_version_constants_and_helpers(migrated_db_path: Path, tmp_path: Path) -> None:
    assert schema_version.EXPECTED_SCHEMA_VERSION == "0002_core_schema"
    assert schema_version.read_schema_version(migrated_db_path) == "0002_core_schema"
    assert schema_version.verify_schema_version(migrated_db_path) == "0002_core_schema"

    missing = tmp_path / "not_exist.db"
    assert schema_version.read_schema_version(missing) is None
    assert not missing.exists()  # 只读检查不会创建文件
    with pytest.raises(schema_version.SchemaVersionError) as exc_info:
        schema_version.verify_schema_version(missing)
    assert "未初始化" in str(exc_info.value)
    assert "0002_core_schema" in str(exc_info.value)

    # 未迁移的空数据库文件：无 alembic_version 表
    empty_db = tmp_path / "empty.db"
    sqlite3.connect(empty_db).close()
    assert schema_version.read_schema_version(empty_db) is None


def test_schema_version_detects_wrong_revision(migrated_db_path: Path) -> None:
    command.downgrade(make_alembic_config(), "0001_initial")
    assert schema_version.read_schema_version(migrated_db_path) == "0001_initial"
    with pytest.raises(schema_version.SchemaVersionError) as exc_info:
        schema_version.verify_schema_version(migrated_db_path)
    message = str(exc_info.value)
    assert "0001_initial" in message
    assert "0002_core_schema" in message
    assert "Web" in message


def test_schema_version_custom_expected(migrated_db_path: Path) -> None:
    assert (
        schema_version.verify_schema_version(migrated_db_path, expected="0002_core_schema")
        == "0002_core_schema"
    )
    with pytest.raises(schema_version.SchemaVersionError):
        schema_version.verify_schema_version(migrated_db_path, expected="9999_future")
