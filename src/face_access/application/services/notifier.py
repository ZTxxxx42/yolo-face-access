"""底库重载通知（DESIGN 3.4 / D2）。

人员、人脸模板或通行时段变更并提交成功后，尽力调用推理服务
``POST /internal/gallery/reload``；失败只记录日志，不得让业务操作失败——
推理服务另有 2 秒轮询 ``gallery_state.version`` 作为兜底。
"""

from __future__ import annotations

import logging

from face_access.application.services.protocols import InferenceClient

_logger = logging.getLogger("face_access.gallery")


class GalleryNotifier:
    """调用推理服务重载底库并返回是否成功；永不抛异常。"""

    def __init__(self, inference: InferenceClient, logger: logging.Logger | None = None) -> None:
        self._inference = inference
        self._logger = logger or _logger

    def notify(self) -> bool:
        try:
            self._inference.reload_gallery()
            return True
        except Exception as exc:  # noqa: BLE001 - 通知失败不得影响业务结果
            self._logger.warning(
                "底库重载通知失败，推理服务将在轮询周期内自动生效",
                extra={
                    "event": "gallery_reload_failed",
                    "error_type": type(exc).__name__,
                },
            )
            return False


__all__ = ["GalleryNotifier"]
