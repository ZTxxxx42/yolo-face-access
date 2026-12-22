"""Argon2id 口令哈希适配器（``argon2-cffi``）。

实现应用层 ``PasswordHasher`` 端口：``hash`` 使用随机盐的 Argon2id；``verify`` 对非法哈希
格式返回 ``False``（不抛异常），避免损坏数据导致登录接口 500。
"""

from __future__ import annotations

from argon2 import PasswordHasher as _Argon2PasswordHasher
from argon2 import Type
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError


class Argon2PasswordHasher:
    """基于 ``argon2-cffi`` 的 Argon2id 实现。"""

    def __init__(self) -> None:
        self._hasher = _Argon2PasswordHasher(type=Type.ID)

    def hash(self, password: str) -> str:
        return self._hasher.hash(password)

    def verify(self, password_hash: str, password: str) -> bool:
        try:
            return bool(self._hasher.verify(password_hash, password))
        except (
            VerifyMismatchError,
            VerificationError,
            InvalidHashError,
            ValueError,
            TypeError,
            AttributeError,
        ):
            return False


__all__ = ["Argon2PasswordHasher"]
