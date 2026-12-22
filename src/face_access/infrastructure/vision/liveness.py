"""活体检测占位实现（DESIGN 5.1 / 6 第一版仅 noop）。

第一版明确只支持 ``provider="noop"``：若配置启用活体检测或指定了非 noop
提供方，构造阶段立即报中文错误，避免“看似开启活体实则未防护”的静默降级。
"""

from __future__ import annotations

from typing import Any

from face_access.application.ports import LivenessResult
from face_access.infrastructure.vision.errors import VisionError


class NoopLivenessChecker:
    """禁用状态下的占位活体检查器：恒返回通过且 ``skipped=True``。"""

    def __init__(self, *, enabled: bool = False) -> None:
        if enabled:
            raise VisionError(
                "第一版不支持启用活体检测（liveness.enabled 必须为 false）；"
                "请关闭后再启动服务"
            )
        self._enabled = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    def check(self, aligned: Any) -> LivenessResult:
        return LivenessResult(passed=True, skipped=True, score=None, reason="disabled")


def create_liveness_checker(
    config: Any = None,
    *,
    enabled: bool | None = None,
    provider: str | None = None,
) -> NoopLivenessChecker:
    """按配置创建活体检查器；非 noop 或启用时抛 :class:`VisionError`。"""
    effective_enabled = False
    effective_provider = "noop"
    if config is not None:
        effective_enabled = bool(getattr(config, "enabled", False))
        effective_provider = str(getattr(config, "provider", "noop"))
    if enabled is not None:
        effective_enabled = bool(enabled)
    if provider is not None:
        effective_provider = str(provider)
    if effective_provider != "noop":
        raise VisionError(
            f"不支持的活体检测提供方：{effective_provider!r}（第一版仅支持 noop）"
        )
    return NoopLivenessChecker(enabled=effective_enabled)


__all__ = [
    "NoopLivenessChecker",
    "create_liveness_checker",
]
