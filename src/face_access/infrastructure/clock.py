"""系统时钟（实现 ``application.ports.Clock``）。"""

from __future__ import annotations

from datetime import UTC, datetime


class SystemClock:
    """返回当前 UTC 时间（带时区）；测试用固定时钟替换。"""

    def now(self) -> datetime:
        return datetime.now(UTC)


__all__ = ["SystemClock"]
