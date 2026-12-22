"""线程安全的最新帧/预览图交换区（采集线程写，流水线/Web 读取，只保留最新）。"""

from __future__ import annotations

import threading
from datetime import UTC, datetime

from face_access.application.ports import Frame


class FrameHub:
    """仅保留最新原始帧与最新标注预览 JPEG，支持按序号等待新数据。"""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: Frame | None = None
        self._raw_seq = -1
        self._annotated: tuple[int, bytes, datetime] | None = None
        self._preview_seq = -1
        self._closed = False

    @property
    def raw_seq(self) -> int:
        with self._cond:
            return self._raw_seq

    @property
    def preview_seq(self) -> int:
        with self._cond:
            return self._preview_seq

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    def publish(self, frame: Frame) -> int:
        """发布最新原始帧并唤醒等待者，返回新序号（从 0 递增）。"""
        with self._cond:
            self._raw_seq += 1
            self._frame = frame
            seq = self._raw_seq
            self._cond.notify_all()
            return seq

    def latest(self) -> tuple[int, Frame] | None:
        with self._cond:
            if self._frame is None:
                return None
            return self._raw_seq, self._frame

    def wait_for_frame(
        self,
        after_seq: int = -1,
        timeout: float | None = None,
    ) -> tuple[int, Frame] | None:
        """等待序号大于 ``after_seq`` 的新帧；超时或关闭且无更新返回 ``None``。"""
        with self._cond:
            ready = self._cond.wait_for(
                lambda: self._closed
                or (self._frame is not None and self._raw_seq > after_seq),
                timeout,
            )
            if not ready:
                return None
            if self._frame is not None and self._raw_seq > after_seq:
                return self._raw_seq, self._frame
            return None

    def publish_annotated(self, jpeg: bytes, captured_at: datetime | None = None) -> int:
        """发布最新标注预览 JPEG（不保留历史），返回新序号。"""
        if not isinstance(jpeg, (bytes, bytearray)):
            raise TypeError("预览图必须是 JPEG 字节")
        timestamp = captured_at if captured_at is not None else datetime.now(UTC)
        with self._cond:
            self._preview_seq += 1
            self._annotated = (self._preview_seq, bytes(jpeg), timestamp)
            seq = self._preview_seq
            self._cond.notify_all()
            return seq

    def latest_annotated(self) -> tuple[int, bytes, datetime] | None:
        with self._cond:
            if self._annotated is None:
                return None
            return self._annotated

    def wait_for_annotated(
        self,
        after_seq: int = -1,
        timeout: float | None = None,
    ) -> tuple[int, bytes, datetime] | None:
        """等待序号大于 ``after_seq`` 的新预览图；超时或关闭且无更新返回 ``None``。"""
        with self._cond:
            ready = self._cond.wait_for(
                lambda: self._closed
                or (self._annotated is not None and self._preview_seq > after_seq),
                timeout,
            )
            if not ready:
                return None
            if self._annotated is not None and self._preview_seq > after_seq:
                return self._annotated
            return None

    def clear(self) -> None:
        """清空当前缓存（供重连等场景），序号保持单调递增不回退。"""
        with self._cond:
            self._frame = None
            self._annotated = None
            self._cond.notify_all()

    def close(self) -> None:
        """标记关闭并唤醒所有等待者；之后新 publish 的数据仍可被读取。"""
        with self._cond:
            self._closed = True
            self._cond.notify_all()


__all__ = ["FrameHub"]
