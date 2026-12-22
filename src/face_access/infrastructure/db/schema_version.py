"""数据库 schema 版本约定（供 M2 起的启动自检与 Web/推理双进程兼容性检查使用）。

M0 阶段尚无 Alembic 迁移，期望版本保持 ``None``（表示不做检查）。
M2 落地首个真实迁移时，将其改为对应的 Alembic revision id。
"""

from __future__ import annotations

#: 运行时期望的 Alembic revision id；M2 落地首个真实迁移后填写。
EXPECTED_SCHEMA_VERSION: str | None = None

__all__ = ["EXPECTED_SCHEMA_VERSION"]
