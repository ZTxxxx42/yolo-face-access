"""认证相关基础设施适配器。"""

from face_access.infrastructure.auth.password_hasher import Argon2PasswordHasher

__all__ = ["Argon2PasswordHasher"]
