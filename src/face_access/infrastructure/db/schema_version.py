"""数据库 schema 版本约定与读取/校验辅助。

- 期望版本常量 :data:`EXPECTED_SCHEMA_VERSION` 对应 Alembic 的 ``head`` revision；
- 推理服务启动时用 :func:`verify_schema_version` 校验数据库是否已由 Web 服务迁移到
  期望版本，不一致则快速失败（DESIGN 9.3 / D1）；
- 本模块只依赖标准库 ``sqlite3``，不创建数据库引擎，也不修改数据库。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

#: 运行时期望的 Alembic revision id（与 ``migrations/versions`` 的 head 一致）。
EXPECTED_SCHEMA_VERSION: str = "0002_core_schema"


class SchemaVersionError(RuntimeError):
    """数据库结构版本与运行时代码期望不一致。"""


def read_schema_version(db_path: Path | str) -> str | None:
    """读取数据库当前的 Alembic revision id。

    - 数据库文件不存在、无 ``alembic_version`` 表或无版本行时返回 ``None``；
    - 只读打开（不会自动创建数据库文件）。
    """
    path = Path(db_path)
    if not path.is_file():
        return None
    uri = path.resolve().as_uri() + "?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5)
    except sqlite3.Error:
        return None
    try:
        try:
            row = conn.execute("SELECT version_num FROM alembic_version LIMIT 1").fetchone()
        except sqlite3.Error:
            return None
        if row is None:
            return None
        version = row[0]
        return str(version) if version is not None else None
    finally:
        conn.close()


def verify_schema_version(
    db_path: Path | str, expected: str = EXPECTED_SCHEMA_VERSION
) -> str:
    """校验数据库版本等于 ``expected``，返回当前版本；不匹配抛出 :class:`SchemaVersionError`。"""
    current = read_schema_version(db_path)
    if current != expected:
        current_text = current if current is not None else "未初始化"
        raise SchemaVersionError(
            f"数据库结构版本不匹配：当前 {current_text}，期望 {expected}。"
            "请先启动 Web 管理服务完成数据库迁移，再启动推理服务。"
        )
    return current


__all__ = [
    "EXPECTED_SCHEMA_VERSION",
    "SchemaVersionError",
    "read_schema_version",
    "verify_schema_version",
]
