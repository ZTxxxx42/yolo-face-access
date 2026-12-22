"""帧采集基础设施异常。"""

from __future__ import annotations


class FrameSourceError(Exception):
    """帧源打开失败、未打开即读取、解码失败等错误。"""


class CaptureError(FrameSourceError):
    """采集连接/读取错误的基类（保留给需要的调用方细分）。"""


__all__ = [
    "CaptureError",
    "FrameSourceError",
]
