"""SQLite 引擎、连接 PRAGMA 与写事务重试（DESIGN 4.3 / 5.8）。

- 每个进程创建自己的 SQLAlchemy ``Engine``，URL 为 ``sqlite:///{db_path}``；
- 连接参数 ``timeout=5``、``check_same_thread=False``（每线程从连接池取独立连接）；
- 每个新连接执行 ``journal_mode=WAL``、``synchronous=NORMAL``、``busy_timeout=5000``、
  ``foreign_keys=ON``、``temp_store=MEMORY``；
- :class:`Database` 封装短事务边界（每个操作一个事务，失败回滚后重开）与写冲突重试：
  仅对 SQLite ``database is locked`` / ``busy`` 重试最多 3 次，延迟 50/150/400 ms 加抖动，
  sleep 函数可注入便于单测。**禁止在事务中做推理/编解码/网络 IO/文件 IO**。
"""

from __future__ import annotations

import random
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import URL
from sqlalchemy.exc import OperationalError as SAOperationalError
from sqlalchemy.orm import Session, sessionmaker

from face_access.infrastructure.config import Settings

T = TypeVar("T")

#: sqlite3 连接参数（秒）：写锁等待 5 秒，允许跨线程使用连接（每线程独立连接）
SQLITE_CONNECT_ARGS: dict[str, object] = {"timeout": 5, "check_same_thread": False}

#: 每个新连接统一执行的 PRAGMA（WAL 设置一次持久有效，其余每连接设置）
SQLITE_PRAGMAS: tuple[str, ...] = (
    "PRAGMA journal_mode=WAL",
    "PRAGMA synchronous=NORMAL",
    "PRAGMA busy_timeout=5000",
    "PRAGMA foreign_keys=ON",
    "PRAGMA temp_store=MEMORY",
)

#: 默认写冲突重试延迟（秒）：50 / 150 / 400 ms，另加 0~20% 抖动
DEFAULT_RETRY_DELAYS: tuple[float, ...] = (0.05, 0.15, 0.4)

#: 默认最多重试次数（总尝试次数 = 1 + max_retries）
DEFAULT_MAX_RETRIES = 3


def _apply_sqlite_pragmas(dbapi_connection: object, _connection_record: object) -> None:
    """SQLAlchemy ``connect`` 事件：为新连接执行统一 PRAGMA。"""
    cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
    try:
        for statement in SQLITE_PRAGMAS:
            cursor.execute(statement)
        cursor.fetchall()
    finally:
        cursor.close()


def create_engine_for_path(
    db_path: Path | str,
    *,
    echo: bool = False,
) -> Engine:
    """按数据库文件路径创建 SQLite 引擎（自动创建父目录并注册 PRAGMA）。"""
    path = Path(db_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    url = URL.create("sqlite", database=str(path))
    engine = create_engine(
        url,
        echo=echo,
        connect_args=dict(SQLITE_CONNECT_ARGS),
        pool_pre_ping=True,
    )
    event.listen(engine, "connect", _apply_sqlite_pragmas)
    return engine


def create_engine_from_config(config: Settings, *, echo: bool = False) -> Engine:
    """按应用配置 ``app.db_path`` 创建 SQLite 引擎。"""
    return create_engine_for_path(config.app.db_path, echo=echo)


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """创建 Session 工厂（``expire_on_commit=False``，便于提交后读取已转换对象）。"""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def is_sqlite_busy_error(exc: BaseException) -> bool:
    """判断异常是否为 SQLite 写锁竞争（``database is locked`` / ``busy``）。"""
    orig = getattr(exc, "orig", None)
    if isinstance(exc, SAOperationalError):
        if not isinstance(orig, sqlite3.OperationalError):
            return False
        message = str(orig).lower()
        return "locked" in message or "busy" in message
    if isinstance(exc, sqlite3.OperationalError):
        message = str(exc).lower()
        return "locked" in message or "busy" in message
    return False


@dataclass(frozen=True)
class RetryPolicy:
    """写冲突重试策略（可注入 ``sleep`` / ``rand`` 便于单测）。"""

    max_retries: int = DEFAULT_MAX_RETRIES
    delays: tuple[float, ...] = DEFAULT_RETRY_DELAYS
    jitter_ratio: float = 0.2
    sleep: Callable[[float], None] = time.sleep
    rand: Callable[[], float] = random.random

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries 不能为负数")
        if not self.delays or any(delay < 0 for delay in self.delays):
            raise ValueError("delays 至少包含一个非负延迟")
        if self.jitter_ratio < 0:
            raise ValueError("jitter_ratio 不能为负数")

    def delay_for(self, retry_index: int) -> float:
        """第 ``retry_index`` 次重试（从 0 起）前的等待秒数（基础延迟 + 正向抖动）。"""
        base = self.delays[min(retry_index, len(self.delays) - 1)]
        jitter = base * self.jitter_ratio * self.rand()
        return base + jitter


class Database:
    """引擎 + Session 工厂 + 短事务执行与写冲突重试的封装。

    每个 :meth:`run` 调用是一个独立事务：正常返回即提交，异常回滚；
    遇到 SQLite 写锁竞争时回滚并在延迟后重试整个操作。
    """

    def __init__(self, engine: Engine, *, retry_policy: RetryPolicy | None = None) -> None:
        self.engine = engine
        self.session_factory: sessionmaker[Session] = create_session_factory(engine)
        self.retry_policy = retry_policy or RetryPolicy()

    @classmethod
    def from_path(
        cls, db_path: Path | str, *, retry_policy: RetryPolicy | None = None, echo: bool = False
    ) -> Database:
        return cls(create_engine_for_path(db_path, echo=echo), retry_policy=retry_policy)

    @classmethod
    def from_config(
        cls,
        config: Settings,
        *,
        retry_policy: RetryPolicy | None = None,
        echo: bool = False,
    ) -> Database:
        return cls(create_engine_from_config(config, echo=echo), retry_policy=retry_policy)

    def run(self, operation: Callable[[Session], T]) -> T:
        """在单个事务中执行 ``operation``；写锁冲突时按策略重试整个操作。"""
        policy = self.retry_policy
        retry_index = 0
        while True:
            try:
                with self.session_factory() as session, session.begin():
                    return operation(session)
            except Exception as exc:
                if not is_sqlite_busy_error(exc) or retry_index >= policy.max_retries:
                    raise
                policy.sleep(policy.delay_for(retry_index))
                retry_index += 1

    def dispose(self) -> None:
        """释放连接池（进程退出或测试清理时调用）。"""
        self.engine.dispose()

    def __enter__(self) -> Database:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.dispose()


__all__ = [
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_RETRY_DELAYS",
    "SQLITE_CONNECT_ARGS",
    "SQLITE_PRAGMAS",
    "Database",
    "RetryPolicy",
    "create_engine_for_path",
    "create_engine_from_config",
    "create_session_factory",
    "is_sqlite_busy_error",
]
