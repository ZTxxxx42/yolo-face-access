"""帧采集基础设施：文件视频/图片序列、RTSP/USB 实时源与最新帧交换区。"""

from __future__ import annotations

from face_access.infrastructure.capture.backoff import ReconnectBackoff
from face_access.infrastructure.capture.errors import CaptureError, FrameSourceError
from face_access.infrastructure.capture.file_source import FileFrameSource
from face_access.infrastructure.capture.frame_hub import FrameHub
from face_access.infrastructure.capture.live_source import LiveCaptureSource
from face_access.infrastructure.capture.rtsp_source import (
    RtspFrameSource,
    UsbFrameSource,
    apply_ffmpeg_capture_options,
    build_ffmpeg_capture_options,
    create_frame_source,
)

__all__ = [
    "CaptureError",
    "FileFrameSource",
    "FrameHub",
    "FrameSourceError",
    "LiveCaptureSource",
    "ReconnectBackoff",
    "RtspFrameSource",
    "UsbFrameSource",
    "apply_ffmpeg_capture_options",
    "build_ffmpeg_capture_options",
    "create_frame_source",
]
