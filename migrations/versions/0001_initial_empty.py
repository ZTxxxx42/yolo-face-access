"""M0 占位迁移：空迁移，建立 Alembic 版本链起点。

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-22

真实表结构在 M2 的迁移中创建。
"""

from __future__ import annotations

from collections.abc import Sequence

revision: str = "0001_initial"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """应用本次迁移（空）。"""
    pass


def downgrade() -> None:
    """回滚本次迁移（空）。"""
    pass
