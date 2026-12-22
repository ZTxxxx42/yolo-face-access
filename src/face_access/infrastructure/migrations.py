"""数据库迁移执行（由 Web 进程独占，DESIGN 2.1 / 4）。

- 启动时执行 ``alembic upgrade head``；``migrations/env.py`` 通过
  ``load_config()`` 读取配置（``FACE_ACCESS_CONFIG`` 环境变量或默认 ``config/config.yaml``），
  因此若调用方显式传入了配置路径，这里在升级期间临时设置该环境变量以保证迁移目标一致；
- 升级后调用 :func:`verify_schema_version` 校验 ``alembic_version`` 为期望版本常量。
"""

from __future__ import annotations

import os
from pathlib import Path

from alembic import command
from alembic.config import Config as AlembicConfig

from face_access.infrastructure.config import resolve_config_path
from face_access.infrastructure.db.schema_version import (
    EXPECTED_SCHEMA_VERSION,
    verify_schema_version,
)

#: 仓库根目录（``src/face_access/infrastructure/migrations.py`` → 上三级）
REPO_ROOT = Path(__file__).resolve().parents[3]
MIGRATIONS_DIR = REPO_ROOT / "migrations"


class MigrationError(Exception):
    """迁移执行失败或迁移后的 schema 版本不符合预期。"""


def _build_alembic_config() -> AlembicConfig:
    # 不传 alembic.ini：script_location 直接指向仓库内 migrations 目录，避免依赖 cwd。
    config = AlembicConfig()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    return config


def upgrade_database(
    config_path: str | Path | None = None,
    *,
    revision: str = "head",
) -> None:
    """执行 ``alembic upgrade <revision>``（默认 head）。"""
    resolved = resolve_config_path(config_path)
    alembic_config = _build_alembic_config()
    previous = os.environ.get("FACE_ACCESS_CONFIG")
    os.environ["FACE_ACCESS_CONFIG"] = str(resolved)
    try:
        command.upgrade(alembic_config, revision)
    except Exception as exc:  # noqa: BLE001 - 统一包装为迁移错误（保留原因链）
        raise MigrationError(f"数据库迁移失败: {exc}") from exc
    finally:
        if previous is None:
            os.environ.pop("FACE_ACCESS_CONFIG", None)
        else:
            os.environ["FACE_ACCESS_CONFIG"] = previous


def ensure_database_ready(
    db_path: str | Path,
    *,
    config_path: str | Path | None = None,
    expected_version: str = EXPECTED_SCHEMA_VERSION,
) -> None:
    """执行迁移并校验 schema 版本；任一失败抛 :class:`MigrationError`。"""
    upgrade_database(config_path)
    try:
        verify_schema_version(db_path, expected=expected_version)
    except Exception as exc:  # noqa: BLE001 - SchemaVersionError 等统一包装
        raise MigrationError(f"数据库 schema 版本校验失败: {exc}") from exc


__all__ = [
    "MIGRATIONS_DIR",
    "REPO_ROOT",
    "MigrationError",
    "ensure_database_ready",
    "upgrade_database",
]
