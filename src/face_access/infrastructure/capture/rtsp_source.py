"""RTSP / USB 实时帧源与工厂函数（DESIGN 5.7）。

RTSP 约定：
- 默认通过 ``cv2.VideoCapture(url, cv2.CAP_FFMPEG)`` 打开，并在创建前设置
  ``OPENCV_FFMPEG_CAPTURE_OPTIONS``（``rtsp_transport;tcp`` 与
  ``stimeout;<微秒>``，按当前 OpenCV 自带 FFmpeg 后端的选项名约定）；
- 仅使用 :func:`redact_rtsp_url` 脱敏后的标签写日志，任何异常文本都会先把
  原始 URL 替换成脱敏形式；
- 断线重连退避、帧龄状态机由 :class:`LiveCaptureSource` 提供。
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, MutableMapping
from typing import Any

import cv2

from face_access.application.ports import FrameSource
from face_access.infrastructure.capture.backoff import ReconnectBackoff
from face_access.infrastructure.capture.errors import FrameSourceError
from face_access.infrastructure.capture.file_source import FileFrameSource
from face_access.infrastructure.capture.live_source import LiveCaptureSource
from face_access.infrastructure.config import CameraConfig
from face_access.infrastructure.logging_setup import redact_rtsp_url, redact_text

_LOGGER = logging.getLogger("face_access.capture")
_FFMPEG_ENV_VAR = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
_VALID_TRANSPORTS = frozenset({"tcp", "udp"})
_VALID_TIMEOUT_KEYS = frozenset({"stimeout", "timeout"})


def build_ffmpeg_capture_options(
    transport: str = "tcp",
    open_timeout_s: float = 5.0,
    *,
    timeout_key: str = "stimeout",
) -> str:
    """构造 ``OPENCV_FFMPEG_CAPTURE_OPTIONS`` 值（超时单位微秒）。"""
    if transport not in _VALID_TRANSPORTS:
        raise ValueError(f"不支持的 RTSP 传输协议：{transport!r}（仅支持 tcp/udp）")
    if open_timeout_s <= 0:
        raise ValueError("open_timeout_s 必须大于 0")
    if timeout_key not in _VALID_TIMEOUT_KEYS:
        raise ValueError(f"不支持的 FFmpeg 超时选项键：{timeout_key!r}")
    timeout_us = int(round(float(open_timeout_s) * 1_000_000))
    return f"rtsp_transport;{transport}|{timeout_key};{timeout_us}"


def apply_ffmpeg_capture_options(
    transport: str = "tcp",
    open_timeout_s: float = 5.0,
    *,
    timeout_key: str = "stimeout",
    environ: MutableMapping[str, str] | None = None,
) -> str:
    """写入进程环境变量 ``OPENCV_FFMPEG_CAPTURE_OPTIONS`` 并返回该值。"""
    value = build_ffmpeg_capture_options(
        transport,
        open_timeout_s,
        timeout_key=timeout_key,
    )
    target = environ if environ is not None else os.environ
    target[_FFMPEG_ENV_VAR] = value
    return value


def _sanitize_exception(exc: BaseException, raw_url: str, redacted_url: str) -> str:
    text = redact_text(str(exc))
    if raw_url and raw_url in text:
        text = text.replace(raw_url, redacted_url)
    return text


class RtspFrameSource(LiveCaptureSource):
    """RTSP 摄像头帧源。"""

    def __init__(
        self,
        url: str,
        *,
        transport: str = "tcp",
        open_timeout_s: float = 5.0,
        read_timeout_s: float = 5.0,
        reconnect: ReconnectBackoff | None = None,
        capture_factory: Callable[[], Any] | None = None,
        clock: Any = None,
        sleep: Callable[[float], None] = time.sleep,
        logger: logging.Logger | None = None,
        max_reconnect_attempts: int | None = None,
        apply_ffmpeg_options: bool = True,
        timeout_key: str = "stimeout",
    ) -> None:
        if not isinstance(url, str) or not url.strip():
            raise FrameSourceError("RTSP 源未配置 URL（camera.rtsp.url 不能为空）")
        url = url.strip()
        if not url.lower().startswith(("rtsp://", "rtsps://")):
            raise FrameSourceError("RTSP URL 必须以 rtsp:// 或 rtsps:// 开头")
        if transport not in _VALID_TRANSPORTS:
            raise ValueError(f"不支持的 RTSP 传输协议：{transport!r}（仅支持 tcp/udp）")
        if open_timeout_s <= 0 or read_timeout_s <= 0:
            raise ValueError("open_timeout_s 与 read_timeout_s 必须大于 0")
        if timeout_key not in _VALID_TIMEOUT_KEYS:
            raise ValueError(f"不支持的 FFmpeg 超时选项键：{timeout_key!r}")
        self._url = url
        self._transport = transport
        self._open_timeout_s = float(open_timeout_s)
        self._read_timeout_s = float(read_timeout_s)
        self._apply_ffmpeg_options = bool(apply_ffmpeg_options)
        self._timeout_key = timeout_key
        self._redacted_url = redact_rtsp_url(url)
        factory = capture_factory if capture_factory is not None else self._default_factory
        super().__init__(
            label=self._redacted_url,
            reconnect=reconnect,
            clock=clock,
            sleep=sleep,
            capture_factory=factory,
            logger=logger if logger is not None else _LOGGER,
            max_reconnect_attempts=max_reconnect_attempts,
        )

    @property
    def redacted_url(self) -> str:
        return self._redacted_url

    @property
    def transport(self) -> str:
        return self._transport

    def _default_factory(self) -> Any:
        if self._apply_ffmpeg_options:
            apply_ffmpeg_capture_options(
                self._transport,
                self._open_timeout_s,
                timeout_key=self._timeout_key,
            )
        capture = cv2.VideoCapture(self._url, cv2.CAP_FFMPEG)
        open_timeout_prop = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None)
        read_timeout_prop = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)
        try:
            if open_timeout_prop is not None:
                capture.set(open_timeout_prop, int(round(self._open_timeout_s * 1000)))
            if read_timeout_prop is not None:
                capture.set(read_timeout_prop, int(round(self._read_timeout_s * 1000)))
        except Exception:  # noqa: BLE001 - 旧版 OpenCV 不支持超时属性时忽略
            _LOGGER.debug("设置 OpenCV 超时属性失败", exc_info=True)
        return capture

    def _sanitize_error(self, exc: BaseException) -> str:
        return _sanitize_exception(exc, self._url, self._redacted_url)


class UsbFrameSource(LiveCaptureSource):
    """USB 摄像头帧源（本地 ``cv2.VideoCapture(index)``）。"""

    def __init__(
        self,
        index: int = 0,
        *,
        width: int = 1280,
        height: int = 720,
        fps: float = 15.0,
        reconnect: ReconnectBackoff | None = None,
        capture_factory: Callable[[], Any] | None = None,
        clock: Any = None,
        sleep: Callable[[float], None] = time.sleep,
        logger: logging.Logger | None = None,
        max_reconnect_attempts: int | None = None,
    ) -> None:
        if index < 0:
            raise ValueError("USB 摄像头 index 不能为负数")
        if width <= 0 or height <= 0:
            raise ValueError("USB 摄像头 width/height 必须大于 0")
        if fps < 0:
            raise ValueError("USB 摄像头 fps 不能为负数")
        self._index = int(index)
        self._width = int(width)
        self._height = int(height)
        self._fps = float(fps)
        factory = capture_factory if capture_factory is not None else self._default_factory
        super().__init__(
            label=f"usb:{self._index}",
            reconnect=reconnect,
            clock=clock,
            sleep=sleep,
            capture_factory=factory,
            logger=logger if logger is not None else _LOGGER,
            max_reconnect_attempts=max_reconnect_attempts,
        )

    @property
    def index(self) -> int:
        return self._index

    def _default_factory(self) -> Any:
        capture = cv2.VideoCapture(self._index)
        try:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
            if self._fps > 0:
                capture.set(cv2.CAP_PROP_FPS, self._fps)
        except Exception:  # noqa: BLE001 - 设置失败不阻止打开
            _LOGGER.debug("设置 USB 摄像头参数失败", exc_info=True)
        return capture


def create_frame_source(
    camera: CameraConfig,
    *,
    clock: Any = None,
    logger: logging.Logger | None = None,
    capture_factory: Any = None,
    sleep: Callable[[float], None] = time.sleep,
) -> FrameSource:
    """按 ``camera.source_type`` 创建帧源（file / rtsp / usb）。"""
    reconnect = ReconnectBackoff(
        camera.reconnect.min_delay_s,
        camera.reconnect.max_delay_s,
    )
    if camera.source_type == "file":
        return FileFrameSource(
            camera.file.path,
            fps=camera.file.fps,
            loop=camera.file.loop,
            realtime=camera.file.realtime,
            clock=clock,
            sleep=sleep,
            capture_factory=capture_factory,
            logger=logger,
        )
    if camera.source_type == "rtsp":
        return RtspFrameSource(
            camera.rtsp.url,
            transport=camera.rtsp.transport,
            open_timeout_s=camera.rtsp.open_timeout_s,
            read_timeout_s=camera.rtsp.read_timeout_s,
            reconnect=reconnect,
            capture_factory=capture_factory,
            clock=clock,
            sleep=sleep,
            logger=logger,
        )
    if camera.source_type == "usb":
        return UsbFrameSource(
            camera.usb.index,
            width=camera.usb.width,
            height=camera.usb.height,
            fps=camera.usb.fps,
            reconnect=reconnect,
            capture_factory=capture_factory,
            clock=clock,
            sleep=sleep,
            logger=logger,
        )
    raise FrameSourceError(f"不支持的摄像头来源类型：{camera.source_type!r}")


__all__ = [
    "RtspFrameSource",
    "UsbFrameSource",
    "apply_ffmpeg_capture_options",
    "build_ffmpeg_capture_options",
    "create_frame_source",
]
