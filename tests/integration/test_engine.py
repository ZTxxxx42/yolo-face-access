"""SQLite 引擎、PRAGMA、约束与写冲突重试测试（DESIGN 4.3 / 5.8）。"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest
from helpers import utc
from sqlalchemy import event, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.exc import OperationalError as SAOperationalError

from face_access.infrastructure.config import load_config
from face_access.infrastructure.db.engine import (
    DEFAULT_RETRY_DELAYS,
    Database,
    RetryPolicy,
    create_engine_for_path,
    create_engine_from_config,
    is_sqlite_busy_error,
)
from face_access.infrastructure.db.repository import create_repositories

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def _busy_error(message: str = "database is locked") -> SAOperationalError:
    return SAOperationalError(
        "UPDATE gallery_state SET version = version + 1",
        {},
        sqlite3.OperationalError(message),
    )


# ---------------------------------------------------------------------------
# PRAGMA 与引擎构造
# ---------------------------------------------------------------------------
def test_engine_pragmas_and_parent_dir(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "dir" / "face_access.db"
    engine = create_engine_for_path(db_path)
    try:
        assert db_path.parent.is_dir()
        with engine.connect() as conn:
            assert conn.exec_driver_sql("PRAGMA journal_mode").scalar() == "wal"
            assert conn.exec_driver_sql("PRAGMA synchronous").scalar() == 1
            assert conn.exec_driver_sql("PRAGMA busy_timeout").scalar() == 5000
            assert conn.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
            assert conn.exec_driver_sql("PRAGMA temp_store").scalar() == 2
    finally:
        engine.dispose()


def test_engine_from_config(app_env: Path) -> None:
    settings = load_config()
    engine = create_engine_from_config(settings)
    try:
        assert Path(str(engine.url.database)) == settings.app.db_path
        assert settings.app.db_path.parent.is_dir()
    finally:
        engine.dispose()


def test_wal_mode_two_connections_see_committed_data(migrated_db_path: Path) -> None:
    db1 = Database.from_path(migrated_db_path)
    db2 = Database.from_path(migrated_db_path)
    try:
        repos1 = create_repositories(db1)
        repos2 = create_repositories(db2)
        repos1.person.create(
            person_id="p1", person_no="A001", name="张三", now=NOW
        )
        assert repos2.person.get("p1") is not None
        assert repos2.gallery_state.get_version() == 2
    finally:
        db1.dispose()
        db2.dispose()


# ---------------------------------------------------------------------------
# 数据库层约束（必须强制生效：PRAGMA foreign_keys=ON + CHECK）
# ---------------------------------------------------------------------------
def _raw_insert(db: Database, sql: str, params: dict[str, object]) -> None:
    db.run(lambda session: session.execute(text(sql), params))


def test_foreign_keys_enforced_and_cascade(migrated_db_path: Path) -> None:
    with Database.from_path(migrated_db_path) as db:
        with pytest.raises(IntegrityError):
            _raw_insert(
                db,
                "INSERT INTO face_template (id, person_id, image_path, embedding, embedding_dim,"
                " embedder_version, det_score, blur_score, face_size_px, source, created_at)"
                " VALUES (:id, :pid, 'faces/a.jpg', :emb, 4, 'v1', 0.9, 80.0, 100.0,"
                " 'upload', :now)",
                {"id": "t1", "pid": "missing", "emb": b"\x00" * 16, "now": NOW},
            )

        now_s = NOW.replace(tzinfo=None).isoformat(sep=" ")
        _raw_insert(
            db,
            "INSERT INTO person (id, person_no, name, status, created_at, updated_at)"
            " VALUES ('p1', 'A001', '张三', 'active', :now, :now)",
            {"now": now_s},
        )
        _raw_insert(
            db,
            "INSERT INTO access_schedule (person_id, weekdays_mask, start_minute, end_minute,"
            " created_at) VALUES ('p1', 31, 480, 1080, :now)",
            {"now": now_s},
        )
        _raw_insert(
            db,
            "INSERT INTO face_template (id, person_id, image_path, embedding, embedding_dim,"
            " embedder_version, det_score, blur_score, face_size_px, source, created_at)"
            " VALUES ('t1', 'p1', 'faces/a.jpg', :emb, 4, 'v1', 0.9, 80.0, 100.0, 'upload', :now)",
            {"emb": b"\x00" * 16, "now": now_s},
        )
        _raw_insert(
            db,
            "INSERT INTO access_event (id, occurred_at, person_id, decision, decision_reason,"
            " threshold_snapshot, face_count, snapshot_status, created_at)"
            " VALUES ('e1', :now, 'p1', 'allowed', 'allowed', 0.6, 1, 'stored', :now)",
            {"now": now_s},
        )
        # 有事件引用时禁止删除人员（无级联）
        with pytest.raises(IntegrityError):
            _raw_insert(db, "DELETE FROM person WHERE id = 'p1'", {})

        # 删除事件后，删除人员级联清理时段与模板
        _raw_insert(db, "DELETE FROM access_event WHERE id = 'e1'", {})
        _raw_insert(db, "DELETE FROM person WHERE id = 'p1'", {})

        counts = db.run(
            lambda s: (
                s.execute(text("SELECT COUNT(*) FROM access_schedule")).scalar_one(),
                s.execute(text("SELECT COUNT(*) FROM face_template")).scalar_one(),
            )
        )
        assert counts == (0, 0)


@pytest.mark.parametrize(
    ("table_sql", "params"),
    [
        (
            "INSERT INTO person (id, person_no, name, status, created_at, updated_at)"
            " VALUES (:id, 'A001', '张三', 'unknown', :now, :now)",
            {},
        ),
        (
            "INSERT INTO person (id, person_no, name, status, created_at, updated_at)"
            " VALUES (:id, '', '张三', 'active', :now, :now)",
            {},
        ),
        (
            "INSERT INTO person (id, person_no, name, status, valid_from, valid_until,"
            " created_at, updated_at)"
            " VALUES (:id, 'A001', '张三', 'active', '2026-02-01', '2026-01-01', :now, :now)",
            {},
        ),
        (
            "INSERT INTO admin_user (id, username, password_hash, must_change_password,"
            " password_changed_at, created_at, updated_at)"
            " VALUES (2, 'admin', 'hash', 0, :now, :now, :now)",
            {},
        ),
        (
            "INSERT INTO gallery_state (id, version, updated_at) VALUES (2, 1, :now)",
            {},
        ),
        (
            "UPDATE gallery_state SET version = 0 WHERE id = 1",
            {},
        ),
    ],
)
def test_check_constraints_person_admin_gallery(
    migrated_db_path: Path,
    table_sql: str,
    params: dict[str, object],
) -> None:
    with Database.from_path(migrated_db_path) as db:
        merged = dict(params)
        merged.setdefault("id", "p1")
        merged.setdefault("now", NOW)
        with pytest.raises(IntegrityError):
            _raw_insert(db, table_sql, merged)


def test_check_constraints_schedule_template_event(migrated_db_path: Path) -> None:
    now_s = NOW.replace(tzinfo=None).isoformat(sep=" ")
    with Database.from_path(migrated_db_path) as db:
        _raw_insert(
            db,
            "INSERT INTO person (id, person_no, name, status, created_at, updated_at)"
            " VALUES ('p1', 'A001', '张三', 'active', :now, :now)",
            {"now": now_s},
        )
        # 时段：start == end、mask 越界、分钟越界均被 CHECK 拒绝
        bad_schedules = [
            "( 'p1', 31, 600, 600, :now)",
            "( 'p1', 0, 600, 700, :now)",
            "( 'p1', 128, 600, 700, :now)",
            "( 'p1', 31, -1, 700, :now)",
            "( 'p1', 31, 600, 1440, :now)",
        ]
        for values in bad_schedules:
            with pytest.raises(IntegrityError):
                _raw_insert(
                    db,
                    "INSERT INTO access_schedule (person_id, weekdays_mask, start_minute,"
                    f" end_minute, created_at) VALUES {values}",
                    {"now": now_s},
                )
        # 模板：embedding 长度与 dim 不匹配、非法 source
        template_sql = (
            "INSERT INTO face_template (id, person_id, image_path, embedding, embedding_dim,"
            " embedder_version, det_score, blur_score, face_size_px, source, created_at)"
            " VALUES (:id, 'p1', 'faces/a.jpg', :emb, :dim, 'v1', 0.9, 80.0, 100.0, :src, :now)"
        )
        with pytest.raises(IntegrityError):
            _raw_insert(
                db,
                template_sql,
                {"id": "t1", "emb": b"\x00" * 15, "dim": 4, "src": "upload", "now": now_s},
            )
        with pytest.raises(IntegrityError):
            _raw_insert(
                db,
                template_sql,
                {"id": "t2", "emb": b"\x00" * 16, "dim": 4, "src": "webcam", "now": now_s},
            )
        # 事件：非法 decision / face_count=0 / 非法 snapshot_status
        event_sql = (
            "INSERT INTO access_event (id, occurred_at, decision, decision_reason,"
            " threshold_snapshot, face_count, snapshot_status, created_at)"
            " VALUES (:id, :now, :decision, 'reason', 0.6, :face_count, :status, :now)"
        )
        for event_id, decision, face_count, status in [
            ("e1", "maybe", 1, "stored"),
            ("e2", "allowed", 0, "stored"),
            ("e3", "allowed", 1, "lost"),
        ]:
            with pytest.raises(IntegrityError):
                _raw_insert(
                    db,
                    event_sql,
                    {
                        "id": event_id,
                        "decision": decision,
                        "face_count": face_count,
                        "status": status,
                        "now": now_s,
                    },
                )


# ---------------------------------------------------------------------------
# 事务边界
# ---------------------------------------------------------------------------
def test_database_run_commits_and_rolls_back(migrated_db_path: Path) -> None:
    with Database.from_path(migrated_db_path) as db:
        def failing(session: object) -> None:
            session.execute(text("UPDATE gallery_state SET version = 99 WHERE id = 1"))  # type: ignore[attr-defined]
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            db.run(failing)
        version = db.run(
            lambda s: s.execute(text("SELECT version FROM gallery_state")).scalar_one()
        )
        assert version == 1

        def succeeding(session: object) -> int:
            session.execute(text("UPDATE gallery_state SET version = 5 WHERE id = 1"))  # type: ignore[attr-defined]
            return 5

        assert db.run(succeeding) == 5
        assert db.run(
            lambda s: s.execute(text("SELECT version FROM gallery_state")).scalar_one()
        ) == 5


# ---------------------------------------------------------------------------
# 重试策略（注入 sleep/rand 确定性测试）
# ---------------------------------------------------------------------------
def test_retry_policy_delay_for_with_and_without_jitter() -> None:
    policy = RetryPolicy(sleep=lambda _: None, rand=lambda: 1.0)
    assert [policy.delay_for(i) for i in range(3)] == pytest.approx([0.06, 0.18, 0.48])
    assert policy.delay_for(99) == pytest.approx(0.48)

    plain = RetryPolicy(sleep=lambda _: None, rand=lambda: 0.0)
    assert [plain.delay_for(i) for i in range(3)] == list(DEFAULT_RETRY_DELAYS)

    with pytest.raises(ValueError):
        RetryPolicy(max_retries=-1)
    with pytest.raises(ValueError):
        RetryPolicy(delays=())
    with pytest.raises(ValueError):
        RetryPolicy(delays=(-0.1,))
    with pytest.raises(ValueError):
        RetryPolicy(jitter_ratio=-0.1)


def test_database_run_retries_busy_then_succeeds(tmp_path: Path) -> None:
    sleeps: list[float] = []
    policy = RetryPolicy(sleep=sleeps.append, rand=lambda: 0.0)
    with Database.from_path(tmp_path / "retry.db", retry_policy=policy) as db:
        attempts: list[int] = []

        def flaky(_session: object) -> str:
            attempts.append(len(attempts) + 1)
            if len(attempts) <= 2:
                raise _busy_error()
            return "ok"

        assert db.run(flaky) == "ok"
        assert len(attempts) == 3
        assert sleeps == [0.05, 0.15]


def test_database_run_exhausts_retries(tmp_path: Path) -> None:
    sleeps: list[float] = []
    policy = RetryPolicy(max_retries=3, sleep=sleeps.append, rand=lambda: 0.0)
    with Database.from_path(tmp_path / "retry.db", retry_policy=policy) as db:
        attempts: list[int] = []

        def always_busy(_session: object) -> None:
            attempts.append(len(attempts) + 1)
            raise _busy_error("database is busy")

        with pytest.raises(SAOperationalError):
            db.run(always_busy)
        assert len(attempts) == 4  # 1 次初始 + 3 次重试
        assert sleeps == [0.05, 0.15, 0.4]


def test_database_run_applies_jitter(tmp_path: Path) -> None:
    sleeps: list[float] = []
    policy = RetryPolicy(max_retries=1, sleep=sleeps.append, rand=lambda: 1.0)
    with Database.from_path(tmp_path / "retry.db", retry_policy=policy) as db:
        with pytest.raises(SAOperationalError):
            db.run(lambda _s: (_ for _ in ()).throw(_busy_error()))
        assert sleeps == pytest.approx([0.06])


def test_database_run_no_retry_when_max_retries_zero(tmp_path: Path) -> None:
    sleeps: list[float] = []
    policy = RetryPolicy(max_retries=0, sleep=sleeps.append)
    with Database.from_path(tmp_path / "retry.db", retry_policy=policy) as db:
        attempts: list[int] = []

        def busy(_session: object) -> None:
            attempts.append(1)
            raise _busy_error()

        with pytest.raises(SAOperationalError):
            db.run(busy)
        assert len(attempts) == 1
        assert sleeps == []


def test_database_run_does_not_retry_non_busy_errors(tmp_path: Path) -> None:
    sleeps: list[float] = []
    policy = RetryPolicy(sleep=sleeps.append)
    with Database.from_path(tmp_path / "retry.db", retry_policy=policy) as db:
        attempts: list[int] = []

        def other(_session: object) -> None:
            attempts.append(1)
            raise ValueError("bad value")

        with pytest.raises(ValueError):
            db.run(other)
        assert len(attempts) == 1
        assert sleeps == []

        attempts.clear()

        def sqlite_other(_session: object) -> None:
            attempts.append(1)
            raise SAOperationalError(
                "SELECT 1", {}, sqlite3.OperationalError("no such table: x")
            )

        with pytest.raises(SAOperationalError):
            db.run(sqlite_other)
        assert len(attempts) == 1
        assert sleeps == []


def test_is_sqlite_busy_error() -> None:
    assert is_sqlite_busy_error(sqlite3.OperationalError("database is locked"))
    assert is_sqlite_busy_error(sqlite3.OperationalError("database table is locked"))
    assert is_sqlite_busy_error(sqlite3.OperationalError("database is busy"))
    assert is_sqlite_busy_error(_busy_error("database is locked"))
    assert not is_sqlite_busy_error(sqlite3.OperationalError("no such table: t"))
    assert not is_sqlite_busy_error(SAOperationalError("x", {}, ValueError("locked")))
    assert not is_sqlite_busy_error(ValueError("database is locked"))


def test_real_write_lock_triggers_retry_and_releases(migrated_db_path: Path) -> None:
    """真实 SQLite 写锁：失败回滚 → 释放锁后重试成功，只 bump 一次。"""
    engine = create_engine_for_path(migrated_db_path)

    def _short_busy_timeout(dbapi_connection: object, _record: object) -> None:
        cursor = dbapi_connection.execute("PRAGMA busy_timeout=50")  # type: ignore[attr-defined]
        cursor.close()

    event.listen(engine, "connect", _short_busy_timeout)

    blocker = sqlite3.connect(migrated_db_path, isolation_level=None)
    blocker.execute("BEGIN IMMEDIATE")
    sleeps: list[float] = []

    def release_lock(delay: float) -> None:
        sleeps.append(delay)
        blocker.execute("ROLLBACK")

    policy = RetryPolicy(max_retries=2, delays=(0.01,), jitter_ratio=0.0, sleep=release_lock)
    try:
        with Database(engine, retry_policy=policy) as db:
            repos = create_repositories(db)
            new_version = repos.gallery_state.bump(utc(2026, 1, 2, 3, 4, 5))
        assert new_version == 2
        assert sleeps == [0.01]
        conn = sqlite3.connect(migrated_db_path)
        try:
            assert conn.execute("SELECT version FROM gallery_state").fetchone()[0] == 2
        finally:
            conn.close()
    finally:
        blocker.close()
        engine.dispose()
