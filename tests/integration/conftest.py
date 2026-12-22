"""集成测试公共 fixture：真实 SQLite（临时目录）+ Alembic 迁移 + 媒体目录。

说明：
- 不修改 ``tests/conftest.py``；复用其 ``write_config`` 与 ``_clean_face_access_env``
  （自动清理 ``FACE_ACCESS_CONFIG``）；
- 迁移通过 Alembic 命令 API 执行，``FACE_ACCESS_CONFIG`` 指向临时配置，数据库与媒体
  文件全部落在 pytest ``tmp_path`` 下，不污染仓库 ``config/`` 与 ``data/``。
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from alembic import command
from helpers import make_alembic_config

from face_access.infrastructure.config import load_config
from face_access.infrastructure.db.engine import Database
from face_access.infrastructure.db.repository import Repositories, create_repositories
from face_access.infrastructure.media.local_store import LocalMediaStore


@pytest.fixture
def app_env(
    tmp_path: Path,
    write_config: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """写出临时配置并设置 ``FACE_ACCESS_CONFIG``；返回临时配置路径。"""
    data_dir = tmp_path / "data"
    config_path = write_config({"app": {"data_dir": str(data_dir)}})
    monkeypatch.setenv("FACE_ACCESS_CONFIG", str(config_path))
    return config_path


@pytest.fixture
def db_path(app_env: Path) -> Path:
    return load_config().app.db_path


@pytest.fixture
def migrated_db_path(app_env: Path, db_path: Path) -> Path:
    """执行 ``alembic upgrade head`` 后的数据库文件路径。"""
    command.upgrade(make_alembic_config(), "head")
    return db_path


@pytest.fixture
def database(migrated_db_path: Path) -> Iterator[Database]:
    db = Database.from_path(migrated_db_path)
    try:
        yield db
    finally:
        db.dispose()


@pytest.fixture
def repos(database: Database) -> Repositories:
    return create_repositories(database)


@pytest.fixture
def media_store(tmp_path: Path) -> LocalMediaStore:
    return LocalMediaStore(tmp_path / "media")
