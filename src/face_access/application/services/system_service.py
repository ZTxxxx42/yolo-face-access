"""系统状态用例（DESIGN 6.2 系统）：Web 版本/时间/保留期摘要 + 推理服务健康透传。"""

from __future__ import annotations

import logging
from datetime import datetime, tzinfo
from typing import Any

from face_access.application.ports import Clock
from face_access.application.services.protocols import InferenceClient
from face_access.application.services.retention_service import RetentionService
from face_access.application.services.time_utils import format_local_iso

_logger = logging.getLogger("face_access.system")


class SystemService:
    """聚合 Web 自身状态与推理服务健康信息（不暴露内部地址/凭据）。"""

    def __init__(
        self,
        *,
        inference: InferenceClient,
        retention: RetentionService,
        clock: Clock,
        tz: tzinfo,
        version: str,
        logger: logging.Logger | None = None,
    ) -> None:
        self._inference = inference
        self._retention = retention
        self._clock = clock
        self._tz = tz
        self._version = version
        self._logger = logger or _logger

    def status(self) -> dict[str, Any]:
        now = self._clock.now()
        retention_info: dict[str, Any] = {
            "last_run_at": format_local_iso(self._retention.last_run_at, self._tz),
            "last_summary": self._localize_summary(self._retention.last_summary),
        }
        web_info: dict[str, Any] = {
            "version": self._version,
            "time": format_local_iso(now, self._tz),
            "retention": retention_info,
        }
        try:
            health = self._inference.health()
        except Exception as exc:  # noqa: BLE001 - 推理不可达时降级展示
            self._logger.debug(
                "获取推理服务健康信息失败",
                extra={"event": "inference_health_failed", "error_type": type(exc).__name__},
            )
            inference_info: dict[str, Any] = {
                "reachable": False,
                "error": "推理服务暂不可用",
            }
        else:
            inference_info = {"reachable": True}
            if isinstance(health, dict):
                for key, value in health.items():
                    if key == "reachable":
                        continue
                    inference_info[key] = value
        return {"web": web_info, "inference": inference_info}

    def _localize_summary(self, summary: dict[str, object] | None) -> dict[str, object] | None:
        if summary is None:
            return None
        localized = dict(summary)
        for key in ("started_at", "finished_at"):
            raw = localized.get(key)
            if isinstance(raw, str):
                try:
                    parsed = datetime.fromisoformat(raw)
                except ValueError:
                    continue
                localized[key] = format_local_iso(parsed, self._tz)
        return localized


__all__ = ["SystemService"]
