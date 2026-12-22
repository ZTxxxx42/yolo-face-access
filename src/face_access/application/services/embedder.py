"""当前特征提取模型版本跟踪（用于判断人脸模板 ``is_usable``）。

``embedder_version`` 格式（DESIGN L716/L1163）：``{embedder_id}:{sha256前12位}``。
优先取推理服务 ``/internal/health`` 的 ``models.embedder.version``（若推理服务直接提供），
否则由 ``models.embedder.id`` 与 ``models.embedder.sha256_prefix`` 组合得到。
推理服务不可达时回退到上一次成功获取的缓存值；从未成功获取时返回 ``None``
（此时调用方将全部模板视为可用，见交接说明）。
"""

from __future__ import annotations

import logging
from typing import Any

from face_access.application.services.protocols import InferenceClient

_logger = logging.getLogger("face_access.gallery")


def extract_embedder_version(health: dict[str, Any]) -> str | None:
    """从 ``/internal/health`` JSON 中提取当前 ``embedder_version``。"""
    if not isinstance(health, dict):
        return None
    models = health.get("models")
    if not isinstance(models, dict):
        return None
    embedder = models.get("embedder")
    if not isinstance(embedder, dict):
        return None
    version = embedder.get("version")
    if isinstance(version, str) and version.strip():
        return version.strip()
    model_id = embedder.get("id")
    sha_prefix = embedder.get("sha256_prefix")
    if (
        isinstance(model_id, str)
        and model_id.strip()
        and isinstance(sha_prefix, str)
        and sha_prefix.strip()
    ):
        return f"{model_id.strip()}:{sha_prefix.strip()}"
    return None


class EmbedderVersionTracker:
    """带缓存的当前 ``embedder_version`` 读取器。"""

    def __init__(
        self,
        inference: InferenceClient,
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        self._inference = inference
        self._logger = logger or _logger
        self._cached: str | None = None
        self._has_cache = False

    def current(self) -> str | None:
        """尝试从推理服务健康接口刷新当前版本；失败返回缓存（可能为 None）。"""
        try:
            health = self._inference.health()
        except Exception as exc:  # noqa: BLE001 - 健康检查失败按降级处理
            self._logger.debug(
                "读取推理服务健康信息失败，使用缓存的模型版本",
                extra={"event": "embedder_version_lookup_failed", "error_type": type(exc).__name__},
            )
            return self._cached if self._has_cache else None
        version = extract_embedder_version(health)
        if version is not None:
            self._cached = version
            self._has_cache = True
            return version
        return self._cached if self._has_cache else None

    @property
    def cached(self) -> str | None:
        return self._cached if self._has_cache else None


__all__ = ["EmbedderVersionTracker", "extract_embedder_version"]
