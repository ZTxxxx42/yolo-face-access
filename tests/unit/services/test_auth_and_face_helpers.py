"""认证/人脸服务辅助函数与 Argon2id 口令哈希器单元测试。"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

import pytest

from face_access.application.services.auth_service import AuthService, hash_session_token
from face_access.application.services.errors import StartupError, ValidationAppError
from face_access.application.services.face_service import api_quality_code
from face_access.domain.enums import FaceQualityRejection
from face_access.domain.enums import api_quality_code as domain_api_quality_code
from face_access.inference.extraction import api_quality_code as inference_api_quality_code
from face_access.infrastructure.auth.password_hasher import Argon2PasswordHasher


def test_hash_session_token_is_sha256_hex() -> None:
    token = "abc-token"
    digest = hash_session_token(token)
    assert digest == hashlib.sha256(token.encode("utf-8")).hexdigest()
    assert len(digest) == 64
    assert all(ch in "0123456789abcdef" for ch in digest)
    assert hash_session_token(token) == digest
    assert hash_session_token("other-token") != digest


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        (FaceQualityRejection.NO_FACE, "no_face"),
        (FaceQualityRejection.MULTIPLE_FACES, "multiple_faces"),
        (FaceQualityRejection.FACE_TOO_SMALL, "face_too_small"),
        (FaceQualityRejection.FACE_RATIO_TOO_SMALL, "face_ratio_too_small"),
        (FaceQualityRejection.LOW_DET_SCORE, "low_detection_score"),
        (FaceQualityRejection.BLURRY, "blurry"),
    ],
)
def test_api_quality_code_maps_low_det_score(
    reason: FaceQualityRejection, expected: str
) -> None:
    assert api_quality_code(reason) == expected


def test_application_and_inference_share_domain_quality_mapping() -> None:
    assert api_quality_code is domain_api_quality_code
    assert inference_api_quality_code is domain_api_quality_code
    for reason in FaceQualityRejection:
        assert api_quality_code(reason) == inference_api_quality_code(reason)


def test_app_error_validation_details_structure() -> None:
    error = ValidationAppError({"name": "name 不能为空"})
    assert error.code == "validation_error"
    assert error.message == "请求参数校验失败"
    assert error.details == {"fields": {"name": "name 不能为空"}}


def test_argon2_password_hasher_roundtrip_and_salted() -> None:
    hasher = Argon2PasswordHasher()
    first = hasher.hash("CorrectHorse1")
    second = hasher.hash("CorrectHorse1")
    assert first.startswith("$argon2id$")
    assert first != second  # 随机盐
    assert hasher.verify(first, "CorrectHorse1") is True
    assert hasher.verify(second, "CorrectHorse1") is True
    assert hasher.verify(first, "WrongHorse1") is False
    assert "CorrectHorse1" not in first


@pytest.mark.parametrize("bad_hash", ["", "not-a-hash", "$argon2id$malformed", None])
def test_argon2_password_hasher_invalid_hash_returns_false(bad_hash: object) -> None:
    hasher = Argon2PasswordHasher()
    assert hasher.verify(bad_hash, "anything") is False  # type: ignore[arg-type]


class _ForbiddenAdminUserRepo:
    """防御性校验测试桩：口令不合规时不得查询/写入管理员。"""

    def get(self) -> None:
        return None

    def ensure_initial(self, **kwargs: object) -> None:
        raise AssertionError("口令不合规时不应创建管理员")

    def get_by_username(self, username: str) -> None:
        return None

    def update_password(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("不应更新口令")

    def update_last_login(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("不应更新登录时间")


class _ForbiddenHasher:
    def hash(self, password: str) -> str:
        raise AssertionError("口令不合规时不应哈希")

    def verify(self, password_hash: str, password: str) -> bool:
        return False


class _FixedClock:
    def now(self) -> datetime:
        return datetime(2026, 1, 1, tzinfo=UTC)


def _auth_service(initial_password: str) -> AuthService:
    return AuthService(
        admin_user=_ForbiddenAdminUserRepo(),  # type: ignore[arg-type]
        admin_session=object(),  # type: ignore[arg-type]
        password_hasher=_ForbiddenHasher(),  # type: ignore[arg-type]
        clock=_FixedClock(),
        session_ttl_hours=12,
        session_idle_timeout_minutes=120,
        login_max_failures=5,
        login_lockout_seconds=60,
        admin_username="admin",
        admin_initial_password=initial_password,
    )


@pytest.mark.parametrize(
    ("password", "expected"),
    [
        ("123456789", "不能少于 10 个字符"),
        ("change-me-before-first-start", "占位"),
        ("  CHANGE-ME-BEFORE-FIRST-START  ", "占位"),
    ],
)
def test_ensure_initial_admin_rejects_noncompliant_password(password: str, expected: str) -> None:
    """服务层防御性校验：绕过配置直接构造 AuthService 时也拒绝短口令与占位口令。"""
    with pytest.raises(StartupError) as excinfo:
        _auth_service(password).ensure_initial_admin()
    message = str(excinfo.value)
    assert expected in message
    assert "admin.initial_password" in message
