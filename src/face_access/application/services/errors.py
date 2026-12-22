"""应用服务层异常（稳定错误码，由 Web 层映射为 HTTP 状态码与错误信封）。

错误码命名遵循 DESIGN 6.1/6.2：``code`` 为稳定英文枚举，``message`` 为人类可读中文说明，
``details`` 为可选结构化字段（如质量指标、阈值、字段级校验错误）。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


class AppError(Exception):
    """应用层异常基类。"""

    def __init__(
        self,
        message: str,
        *,
        code: str = "internal_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details


class StartupError(Exception):
    """进程启动阶段的致命错误（配置/迁移/管理员初始化失败）。"""


# ---------------------------------------------------------------------------
# 认证/鉴权
# ---------------------------------------------------------------------------
class NotAuthenticatedError(AppError):
    """未登录或会话失效（401 unauthenticated）。"""

    def __init__(self, message: str = "未登录或会话已失效") -> None:
        super().__init__(message, code="unauthenticated")


class AuthenticationError(AppError):
    """用户名或口令错误（401 invalid_credentials，不区分用户是否存在）。"""

    def __init__(self, message: str = "用户名或口令错误") -> None:
        super().__init__(message, code="invalid_credentials")


class RateLimitedError(AppError):
    """登录失败次数过多被暂时锁定（429 too_many_login_attempts）。"""

    def __init__(
        self, retry_after_seconds: int, message: str = "登录失败次数过多，请稍后再试"
    ) -> None:
        super().__init__(
            message,
            code="too_many_login_attempts",
            details={"retry_after_seconds": max(0, int(retry_after_seconds))},
        )
        self.retry_after_seconds = max(0, int(retry_after_seconds))


class PasswordChangeRequiredError(AppError):
    """首次登录必须先修改初始口令（403 password_change_required）。"""

    def __init__(self, message: str = "请先修改初始口令") -> None:
        super().__init__(message, code="password_change_required")


# ---------------------------------------------------------------------------
# 通用业务错误
# ---------------------------------------------------------------------------
class ValidationAppError(AppError):
    """字段级业务校验失败（422 validation_error）。"""

    def __init__(self, fields: dict[str, str], message: str = "请求参数校验失败") -> None:
        super().__init__(
            message,
            code="validation_error",
            details={"fields": dict(fields)},
        )
        self.fields = dict(fields)


class NotFoundAppError(AppError):
    """资源不存在（404 not_found）。"""

    def __init__(self, message: str = "资源不存在", *, code: str = "not_found") -> None:
        super().__init__(message, code=code)


class ConflictAppError(AppError):
    """资源冲突（409）。"""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class PersonNoConflictError(AppError):
    """人员编号重复（409 person_no_conflict）。"""

    def __init__(self, message: str = "人员编号已存在") -> None:
        super().__init__(message, code="person_no_conflict")


class TemplateLimitError(AppError):
    """单人模板数量超限（409 template_limit_reached）。"""

    def __init__(self, limit: int, message: str = "该人员的人脸模板数量已达上限") -> None:
        super().__init__(message, code="template_limit_reached", details={"limit": limit})


class RetentionAlreadyRunningError(ConflictAppError):
    """保留期清理正在执行，无法再次触发（409 retention_already_running）。"""

    def __init__(self, message: str = "保留期清理正在执行中，请稍后再试") -> None:
        super().__init__(message, code="retention_already_running")


class InvalidOldPasswordError(AppError):
    """修改口令时旧口令不正确（422 invalid_old_password）。"""

    def __init__(self, message: str = "旧口令不正确") -> None:
        super().__init__(
            message, code="invalid_old_password", details={"fields": {"old_password": message}}
        )


class PasswordPolicyError(AppError):
    """新口令不满足策略（422 password_too_short / password_unchanged）。"""


class MethodNotAllowedAppError(AppError):
    """方法/操作不被允许（405 method_not_allowed，响应可带 ``Allow`` 头）。"""

    def __init__(self, message: str, *, allowed_methods: Sequence[str] = ()) -> None:
        super().__init__(message, code="method_not_allowed")
        self.allowed_methods = tuple(allowed_methods)


class UnsupportedMediaTypeError(AppError):
    """上传文件不是受支持的图片格式（415 unsupported_media_type）。"""

    def __init__(self, message: str = "仅支持 JPEG / PNG / WebP 图片") -> None:
        super().__init__(message, code="unsupported_media_type")


class PayloadTooLargeError(AppError):
    """请求体或图片超出大小上限（413）。"""

    def __init__(
        self,
        message: str,
        *,
        code: str = "payload_too_large",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class InvalidImageError(AppError):
    """图片字节无法解码（422 invalid_image）。"""

    def __init__(self, message: str = "图片无法解码") -> None:
        super().__init__(message, code="invalid_image", details={"fields": {"file": message}})


class SnapshotUnavailableError(AppError):
    """事件抓拍图不可用（404 snapshot_unavailable，details 带 snapshot_status）。"""

    def __init__(self, snapshot_status: str, message: str = "抓拍图不可用") -> None:
        super().__init__(
            message,
            code="snapshot_unavailable",
            details={"snapshot_status": snapshot_status},
        )
        self.snapshot_status = snapshot_status


# ---------------------------------------------------------------------------
# 推理服务交互
# ---------------------------------------------------------------------------
class InferenceUnavailableError(AppError):
    """推理服务不可达或异常（503 inference_unavailable）。"""

    def __init__(self, message: str = "推理服务暂不可用") -> None:
        super().__init__(message, code="inference_unavailable")


class CameraUnavailableError(AppError):
    """摄像头无可用新鲜帧（503 camera_unavailable）。"""

    def __init__(self, message: str = "摄像头暂无可用画面") -> None:
        super().__init__(message, code="camera_unavailable")


class QualityRejectedError(AppError):
    """人脸注册质量校验未通过（422，``code`` 为 API 层质量错误码）。"""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


__all__ = [
    "AppError",
    "AuthenticationError",
    "CameraUnavailableError",
    "ConflictAppError",
    "InferenceUnavailableError",
    "InvalidImageError",
    "InvalidOldPasswordError",
    "MethodNotAllowedAppError",
    "NotAuthenticatedError",
    "NotFoundAppError",
    "PasswordChangeRequiredError",
    "PasswordPolicyError",
    "PayloadTooLargeError",
    "PersonNoConflictError",
    "QualityRejectedError",
    "RateLimitedError",
    "RetentionAlreadyRunningError",
    "SnapshotUnavailableError",
    "StartupError",
    "TemplateLimitError",
    "UnsupportedMediaTypeError",
    "ValidationAppError",
]
