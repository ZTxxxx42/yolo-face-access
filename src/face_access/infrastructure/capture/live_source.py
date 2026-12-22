"""实时帧源基类：连接/读取失败后的状态机与指数退避重连（DESIGN 5.7）。

状态机：``connecting → streaming → reconnecting(backoff)``；关闭时为 ``closed``。
- 首次连接失败或流中断后按 :class:`ReconnectBackoff` 退避重连；
- 退避等待可被 ``close()`` 中断（真实 ``time.sleep`` 按 200ms 切片检查）；
- 每次成功（重）连后 ``frame_id`` 从 0 重新计数，便于 M4 重置跟踪器；
- 日志只使用脱敏后的来源标签，绝不输出完整 RTSP 凭据。
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from face_access.application.ports import Frame
from face_access.infrastructure.capture.backoff import ReconnectBackoff
from face_access.infrastructure.capture.errors import FrameSourceError
from face_access.infrastructure.logging_setup import log_event, redact_text

_LOGGER = logging.getLogger("face_access.capture")
_SLEEP_SLICE_SECONDS = 0.2


class _SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)


class LiveCaptureSource:
    """实时采集源基类（RTSP / USB 共用）。子类只需提供 ``_capture_factory``。"""

    def __init__(
        self,
        *,
        label: str,
        reconnect: ReconnectBackoff | None = None,
        clock: Any = None,
        sleep: Callable[[float], None] = time.sleep,
        capture_factory: Callable[[], Any] | None = None,
        logger: logging.Logger | None = None,
        max_reconnect_attempts: int | None = None,
    ) -> None:
        if max_reconnect_attempts is not None and max_reconnect_attempts < 0:
            raise ValueError("max_reconnect_attempts 不能为负数")
        self._label = label
        self._backoff = reconnect if reconnect is not None else ReconnectBackoff()
        self._clock = clock if clock is not None else _SystemClock()
        self._sleep = sleep
        self._capture_factory = capture_factory
        self._logger = logger if logger is not None else _LOGGER
        self._max_reconnect_attempts = max_reconnect_attempts
        self._opened = False
        self._capture: Any = None
        self._state = "idle"
        self._frame_id = 0
        self._reconnect_count = 0
        self._open_attempts = 0

    # ------------------------------------------------------------------ 属性
    @property
    def label(self) -> str:
        return self._label

    @property
    def state(self) -> str:
        return self._state

    @property
    def opened(self) -> bool:
        return self._opened

    @property
    def frame_id(self) -> int:
        return self._frame_id

    @property
    def reconnect_count(self) -> int:
        return self._reconnect_count

    @property
    def max_reconnect_attempts(self) -> int | None:
        return self._max_reconnect_attempts

    # ------------------------------------------------------------------ 生命周期
    def open(self) -> None:
        if self._opened:
            return
        self._opened = True
        self._frame_id = 0
        self._backoff.reset()
        self._set_state("connecting")

    def close(self) -> None:
        if not self._opened and self._capture is None:
            return
        self._opened = False
        self._release_capture()
        self._set_state("closed")

    # ------------------------------------------------------------------ 读取
    def read(self) -> Frame | None:
        if not self._opened:
            raise FrameSourceError("帧源尚未打开，请先调用 open()")
        if not self._ensure_connected():
            return None
        capture = self._capture
        if capture is None:
            return None
        ok, image = self._grab(capture)
        if not ok or image is None:
            if not self._opened:
                return None
            was_streaming = self._state == "streaming"
            log_event(
                self._logger,
                logging.WARNING,
                "camera_read_failed",
                "采集帧读取失败，准备重连",
                camera=self._label,
                frame_id=self._frame_id,
            )
            self._release_capture()
            if was_streaming:
                self._reconnect_count += 1
            if not self._ensure_connected():
                return None
            capture = self._capture
            if capture is None:
                return None
            ok, image = self._grab(capture)
            if not ok or image is None:
                # 重连后立即又失败：释放句柄，下次 read 继续重连。
                self._release_capture()
                return None
        if self._state != "streaming":
            self._set_state("streaming")
        frame = Frame(image=image, captured_at=self._clock.now(), frame_id=self._frame_id)
        self._frame_id += 1
        return frame

    # ------------------------------------------------------------------ 内部实现
    def _set_state(self, new_state: str) -> None:
        previous = self._state
        self._state = new_state
        if previous == new_state:
            return
        log_event(
            self._logger,
            logging.INFO,
            "camera_state_changed",
            f"采集状态变化：{previous} → {new_state}",
            camera=self._label,
            previous_state=previous,
            state=new_state,
            frame_id=self._frame_id,
        )

    def _release_capture(self) -> None:
        capture = self._capture
        self._capture = None
        if capture is None:
            return
        release = getattr(capture, "release", None)
        if callable(release):
            try:
                release()
            except Exception:  # noqa: BLE001 - 释放异常不影响状态机
                self._logger.debug("释放采集句柄异常", exc_info=True)

    def _sleep_interruptible(self, delay: float) -> None:
        if delay <= 0:
            return
        if self._sleep is time.sleep:
            deadline = time.monotonic() + delay
            while self._opened:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(_SLEEP_SLICE_SECONDS, remaining))
            return
        # 注入的 sleep（测试替身）直接调用一次，便于断言退避序列。
        self._sleep(delay)

    def _try_open_capture(self) -> tuple[bool, str]:
        if self._capture_factory is None:
            return False, "未配置采集句柄工厂"
        capture: Any = None
        try:
            capture = self._capture_factory()
            if capture is None:
                return False, "采集句柄工厂返回 None"
            is_opened = getattr(capture, "isOpened", None)
            opened_ok = bool(is_opened()) if callable(is_opened) else True
            if not opened_ok:
                release = getattr(capture, "release", None)
                if callable(release):
                    with contextlib.suppress(Exception):
                        release()
                return False, "采集句柄 isOpened() 为 False"
        except Exception as exc:  # noqa: BLE001 - 连接失败进入重连流程
            return False, self._sanitize_error(exc)
        self._capture = capture
        self._frame_id = 0
        return True, ""

    def _sanitize_error(self, exc: BaseException) -> str:
        """子类可覆写以替换对原始 URL 的引用，默认仅做通用脱敏。"""
        return redact_text(str(exc))

    def _ensure_connected(self) -> bool:
        if self._capture is not None:
            return True
        failures = 0
        while self._opened:
            ok, error = self._try_open_capture()
            if ok:
                self._backoff.reset()
                self._set_state("streaming")
                return True
            failures += 1
            self._open_attempts += 1
            if (
                self._max_reconnect_attempts is not None
                and failures > self._max_reconnect_attempts
            ):
                log_event(
                    self._logger,
                    logging.ERROR,
                    "camera_connect_gave_up",
                    "采集连接重试达到上限，返回空帧",
                    camera=self._label,
                    attempts=failures,
                    error=error,
                )
                return False
            delay = self._backoff.next_delay()
            self._set_state("reconnecting")
            log_event(
                self._logger,
                logging.WARNING,
                "camera_reconnect_scheduled",
                "采集连接失败，安排重连",
                camera=self._label,
                attempt=failures,
                delay_s=round(delay, 3),
                error=error,
            )
            self._sleep_interruptible(delay)
            if not self._opened:
                return False
        return False

    @staticmethod
    def _grab(capture: Any) -> tuple[bool, Any]:
        try:
            result = capture.read()
        except Exception:  # noqa: BLE001 - 读取异常按缺帧处理
            return False, None
        if not isinstance(result, tuple) or len(result) < 2:
            return False, None
        ok, image = result[0], result[1]
        if not ok or image is None:
            return False, None
        return True, image


__all__ = ["LiveCaptureSource"]
