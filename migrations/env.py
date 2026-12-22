# ruff: noqa: E402, I001
"""Alembic 迁移环境。

数据库 URL 来自应用配置：``load_config().app.db_path`` → ``sqlite:///...``。
配置文件路径遵循 ``FACE_ACCESS_CONFIG`` 环境变量或默认 ``config/config.yaml``。
SQLite 的 ALTER 能力有限，在线/离线迁移均开启 ``render_as_batch=True``。
"""

from __future__ import annotations

import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import create_engine, pool
from sqlalchemy.engine import URL

# 兼容未通过 alembic.ini 的 prepend_sys_path 注入 src 的运行方式
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from face_access.infrastructure.config import load_config
from face_access.infrastructure.db.orm import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# 挂载 ORM 声明式基类的 metadata，供 autogenerate / 迁移比对使用（M2）
target_metadata = Base.metadata


def _database_url() -> URL:
    settings = load_config()
    db_path = settings.app.db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return URL.create("sqlite", database=str(db_path))


def run_migrations_offline() -> None:
    """离线模式：只生成 SQL，不连接数据库。"""
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """在线模式：连接 SQLite 并执行迁移。"""
    connectable = create_engine(_database_url(), poolclass=pool.NullPool)
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=True,
        )
        with context.begin_transaction():
            context.run_migrations()
    connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
