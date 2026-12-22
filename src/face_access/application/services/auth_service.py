"""管理员认证用例（DESIGN 6.2 认证）。

- 首次启动初始化单管理员（默认 ``admin``，初始口令来自配置/环境变量）；
- 登录：Argon2id 校验、统一失败消息、按"用户名+来源 IP"连续失败锁定；
- 会话：随机令牌仅下发 Cookie，数据库只存 SHA-256 十六进制摘要；绝对 TTL + 滑动空闲超时；
- 登出撤销、改密校验旧口令/强度/不同于旧口令，撤销其他会话保留当前；
- 所有审计日志不记录口令与会话令牌。
"""

from __future__ import annotations

import hashlib
import logging
import math
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta

from face_access.application.ports import (
    AdminSessionRepository,
    AdminUserRecord,
    AdminUserRepository,
    Clock,
)
from face_access.application.services.errors import (
    AuthenticationError,
    InvalidOldPasswordError,
    NotAuthenticatedError,
    PasswordPolicyError,
    RateLimitedError,
    StartupError,
)
from face_access.application.services.protocols import PasswordHasher
from face_access.application.services.time_utils import ensure_utc

_logger = logging.getLogger("face_access.auth")

MIN_PASSWORD_LENGTH = 10
_TOKEN_BYTES = 32
_DUMMY_PASSWORD = "dummy-password-for-constant-time-verification"
_MAX_RATE_LIMIT_ENTRIES = 10_000
#: 示例/模板中出现过的占位初始口令（忽略大小写与首尾空白）；配置层与服务层均拒绝。
INITIAL_PASSWORD_PLACEHOLDERS = frozenset({"change-me-before-first-start"})


def initial_password_policy_error(password: str) -> str | None:
    """校验初始管理员口令策略：合规返回 ``None``，否则返回中文错误信息。"""
    if password.strip().lower() in INITIAL_PASSWORD_PLACEHOLDERS:
        return (
            "不能使用示例占位口令（change-me-before-first-start），"
            f"请替换为至少 {MIN_PASSWORD_LENGTH} 字符的真实初始口令"
        )
    if len(password) < MIN_PASSWORD_LENGTH:
        return f"初始口令长度不能少于 {MIN_PASSWORD_LENGTH} 个字符"
    return None


def hash_session_token(token: str) -> str:
    """会话令牌摘要（SHA-256 十六进制），数据库中只保存该值。"""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class AuthContext:
    """已认证请求的上下文：管理员记录 + 会话摘要 ID。"""

    user: AdminUserRecord
    session_id: str


@dataclass(frozen=True, slots=True)
class LoginResult:
    """登录成功结果（明文令牌仅用于 Set-Cookie，绝不入库/记日志）。"""

    token: str
    user: AdminUserRecord
    max_age_seconds: int


@dataclass
class _FailureState:
    failures: int = 0
    locked_until: datetime | None = None


class AuthService:
    """认证与管理员账号用例服务。"""

    def __init__(
        self,
        *,
        admin_user: AdminUserRepository,
        admin_session: AdminSessionRepository,
        password_hasher: PasswordHasher,
        clock: Clock,
        session_ttl_hours: int,
        session_idle_timeout_minutes: int,
        login_max_failures: int,
        login_lockout_seconds: int,
        admin_username: str,
        admin_initial_password: str | None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._admin_user = admin_user
        self._admin_session = admin_session
        self._hasher = password_hasher
        self._clock = clock
        self._session_ttl = timedelta(hours=session_ttl_hours)
        self._idle_timeout = timedelta(minutes=session_idle_timeout_minutes)
        self._login_max_failures = login_max_failures
        self._login_lockout_seconds = login_lockout_seconds
        self._admin_username = admin_username
        self._admin_initial_password = admin_initial_password
        self._logger = logger or _logger
        self._failures: dict[tuple[str, str], _FailureState] = {}
        self._dummy_hash: str | None = None

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------
    def ensure_initial_admin(self) -> AdminUserRecord:
        """首次启动初始化管理员；库中已存在则原样返回（忽略初始口令）。"""
        existing = self._admin_user.get()
        if existing is not None:
            return existing
        if not self._admin_initial_password:
            raise StartupError(
                "首次启动 Web 服务需要初始管理员口令：请在配置 admin.initial_password "
                "中填写，或设置环境变量 FACE_ACCESS__ADMIN__INITIAL_PASSWORD。"
            )
        policy_error = initial_password_policy_error(self._admin_initial_password)
        if policy_error is not None:
            raise StartupError(
                f"初始管理员口令不合规：{policy_error}。请在配置 admin.initial_password "
                "中填写，或设置环境变量 FACE_ACCESS__ADMIN__INITIAL_PASSWORD。"
            )
        now = ensure_utc(self._clock.now())
        password_hash = self._hasher.hash(self._admin_initial_password)
        user = self._admin_user.ensure_initial(
            username=self._admin_username,
            password_hash=password_hash,
            must_change_password=True,
            now=now,
        )
        self._logger.info(
            "已初始化初始管理员账号",
            extra={"event": "admin_initialized", "username": user.username},
        )
        return user

    # ------------------------------------------------------------------
    # 登录 / 登录限流
    # ------------------------------------------------------------------
    def login(self, username: str, password: str, *, client_ip: str) -> LoginResult:
        now = ensure_utc(self._clock.now())
        key = (username, client_ip)
        state = self._failures.get(key)

        if state is not None and state.locked_until is not None:
            if now < state.locked_until:
                retry_after = max(1, math.ceil((state.locked_until - now).total_seconds()))
                self._logger.warning(
                    "登录处于锁定期，拒绝尝试",
                    extra={
                        "event": "login_locked",
                        "username": username,
                        "client_ip": client_ip,
                        "retry_after_seconds": retry_after,
                    },
                )
                raise RateLimitedError(retry_after)
            # 锁定期已过：重新计数
            state = _FailureState()
            self._failures[key] = state

        user = self._admin_user.get_by_username(username)
        if user is None:
            # 用户不存在时也做一次等价哈希校验，降低用户名枚举的时序差异
            dummy = self._dummy_hash or self._hasher.hash(_DUMMY_PASSWORD)
            self._dummy_hash = dummy
            self._hasher.verify(dummy, password)
            matched = False
        else:
            matched = self._hasher.verify(user.password_hash, password)

        if user is None or not matched:
            self._record_failure(key, username, client_ip, now)
            raise AuthenticationError()

        # 登录成功：清空失败计数
        self._failures.pop(key, None)
        token = secrets.token_urlsafe(_TOKEN_BYTES)
        session_id = hash_session_token(token)
        expires_at = now + self._session_ttl
        self._admin_session.create(
            session_id=session_id,
            admin_id=user.id,
            created_at=now,
            expires_at=expires_at,
            last_seen_at=now,
        )
        user = self._admin_user.update_last_login(user.id, now)
        self._logger.info(
            "管理员登录成功",
            extra={"event": "login_succeeded", "username": user.username, "client_ip": client_ip},
        )
        return LoginResult(
            token=token,
            user=user,
            max_age_seconds=int(self._session_ttl.total_seconds()),
        )

    def _record_failure(
        self, key: tuple[str, str], username: str, client_ip: str, now: datetime
    ) -> None:
        state = self._failures.get(key)
        if state is None:
            if len(self._failures) >= _MAX_RATE_LIMIT_ENTRIES:
                self._purge_stale_states(now)
            state = _FailureState()
            self._failures[key] = state
        state.failures += 1
        self._logger.warning(
            "管理员登录失败",
            extra={
                "event": "login_failed",
                "username": username,
                "client_ip": client_ip,
                "failures": state.failures,
            },
        )
        if state.failures >= self._login_max_failures:
            state.locked_until = now + timedelta(seconds=self._login_lockout_seconds)
            self._logger.warning(
                "登录失败次数达到阈值，账号+来源 IP 被临时锁定",
                extra={
                    "event": "login_locked",
                    "username": username,
                    "client_ip": client_ip,
                    "failures": state.failures,
                    "lockout_seconds": self._login_lockout_seconds,
                },
            )
            raise RateLimitedError(self._login_lockout_seconds)

    def _purge_stale_states(self, now: datetime) -> None:
        stale_keys = [
            key
            for key, state in self._failures.items()
            if state.locked_until is None or state.locked_until <= now
        ]
        for key in stale_keys:
            self._failures.pop(key, None)
        if len(self._failures) >= _MAX_RATE_LIMIT_ENTRIES:
            self._failures.clear()

    # ------------------------------------------------------------------
    # 会话校验 / 登出
    # ------------------------------------------------------------------
    def authenticate(self, token: str | None) -> AuthContext:
        """校验会话令牌；无效/过期/空闲超时/已撤销抛 ``NotAuthenticatedError``。"""
        if not token:
            raise NotAuthenticatedError()
        session_id = hash_session_token(token)
        session = self._admin_session.get(session_id)
        if session is None or session.revoked_at is not None:
            raise NotAuthenticatedError()

        now = ensure_utc(self._clock.now())
        if now >= ensure_utc(session.expires_at):
            self._admin_session.revoke(session_id, now)
            raise NotAuthenticatedError()
        if now - ensure_utc(session.last_seen_at) > self._idle_timeout:
            self._admin_session.revoke(session_id, now)
            raise NotAuthenticatedError()

        user = self._admin_user.get()
        if user is None:
            raise NotAuthenticatedError()
        self._admin_session.update_last_seen(session_id, now)
        return AuthContext(user=user, session_id=session_id)

    def logout(self, context: AuthContext) -> None:
        now = ensure_utc(self._clock.now())
        self._admin_session.revoke(context.session_id, now)
        self._logger.info(
            "管理员登出",
            extra={"event": "admin_logged_out", "username": context.user.username},
        )

    # ------------------------------------------------------------------
    # 修改口令
    # ------------------------------------------------------------------
    def change_password(
        self,
        context: AuthContext,
        *,
        old_password: str,
        new_password: str,
    ) -> None:
        user = context.user
        if not self._hasher.verify(user.password_hash, old_password):
            raise InvalidOldPasswordError()
        if not isinstance(new_password, str) or len(new_password) < MIN_PASSWORD_LENGTH:
            raise PasswordPolicyError(
                f"新口令长度不能少于 {MIN_PASSWORD_LENGTH} 个字符",
                code="password_too_short",
                details={
                    "fields": {
                        "new_password": f"新口令长度不能少于 {MIN_PASSWORD_LENGTH} 个字符"
                    },
                    "min_length": MIN_PASSWORD_LENGTH,
                },
            )
        if new_password == old_password:
            raise PasswordPolicyError(
                "新口令不能与旧口令相同",
                code="password_unchanged",
                details={"fields": {"new_password": "新口令不能与旧口令相同"}},
            )

        now = ensure_utc(self._clock.now())
        new_hash = self._hasher.hash(new_password)
        self._admin_user.update_password(user.id, new_hash, now)
        revoked = self._admin_session.revoke_all_for_admin(
            user.id, now, exclude_session_id=context.session_id
        )
        self._logger.info(
            "管理员已修改口令",
            extra={
                "event": "admin_password_changed",
                "username": user.username,
                "revoked_sessions": revoked,
            },
        )


__all__ = [
    "INITIAL_PASSWORD_PLACEHOLDERS",
    "MIN_PASSWORD_LENGTH",
    "AuthContext",
    "AuthService",
    "LoginResult",
    "hash_session_token",
    "initial_password_policy_error",
]
