"""领域异常。

领域层不依赖 Web/持久化框架；上层可据此映射为 HTTP 状态码或 API 错误码。
"""

from __future__ import annotations


class DomainError(Exception):
    """领域异常基类。"""


class ValidationError(DomainError):
    """输入或领域不变量校验失败。

    ``field`` 标识出错的字段名，便于 API 层生成字段级错误信息。
    """

    def __init__(self, message: str, *, field: str | None = None) -> None:
        super().__init__(message)
        self.field = field


class NotFoundError(DomainError):
    """请求的领域资源不存在。"""


class ConflictError(DomainError):
    """与现有领域状态冲突（唯一约束、状态冲突等）。"""


class PersonNoConflictError(ConflictError):
    """人员编号（person_no）重复。"""
