"""门禁执行器占位实现（第一版仅 noop，只记录日志、不驱动真实硬件）。"""

from __future__ import annotations

import logging
from typing import Any

from face_access.application.ports import AccessEventRecord
from face_access.infrastructure.logging_setup import log_event
from face_access.infrastructure.vision.errors import VisionError

_logger = logging.getLogger("face_access.actuator")


class NoopAccessActuator:
    """空执行器：触发时写 ``actuator_invoked`` 日志，不做任何硬件动作。"""

    def __init__(
        self,
        *,
        actuator_type: str = "noop",
        logger: logging.Logger | None = None,
    ) -> None:
        if actuator_type != "noop":
            raise VisionError(
                f"不支持的门禁执行器类型：{actuator_type!r}（第一版仅支持 noop）"
            )
        self._logger = logger if logger is not None else _logger

    @property
    def actuator_type(self) -> str:
        return "noop"

    def trigger(self, event: AccessEventRecord) -> None:
        log_event(
            self._logger,
            logging.INFO,
            "actuator_invoked",
            "门禁执行器触发（noop，仅记录日志）",
            actuator_type="noop",
            event_id=event.id,
            person_id=event.person_id,
            decision=event.decision,
        )


def create_actuator(
    config: Any = None,
    *,
    actuator_type: str | None = None,
    logger: logging.Logger | None = None,
) -> NoopAccessActuator:
    """按配置创建执行器；只有 ``noop`` 可构造，其余抛 :class:`VisionError`。"""
    effective_type = "noop"
    if config is not None:
        effective_type = str(getattr(config, "type", "noop"))
    if actuator_type is not None:
        effective_type = str(actuator_type)
    return NoopAccessActuator(actuator_type=effective_type, logger=logger)


__all__ = [
    "NoopAccessActuator",
    "create_actuator",
]
