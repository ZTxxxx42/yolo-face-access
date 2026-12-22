"""文件帧源（DESIGN 5.7）：视频文件、单张图片、图片序列目录。

- 视频文件按 ``fps`` 实时节奏出帧（``fps<=0`` 或 ``realtime=False`` 时全速）；
- ``loop=True`` 时 EOF 回到开头并**重置 frame_id 为 0**，供 M4 据此重置跟踪器；
- ``loop=False`` 时 EOF 后 ``read()`` 返回 ``None``；
- 单张图片：按帧重复输出（``loop=False`` 仅输出一帧），不做实时限速；
- 目录图片序列：按文件名排序逐张输出，同样支持 loop 与实时节奏。
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from face_access.application.ports import Frame
from face_access.infrastructure.capture.errors import FrameSourceError
from face_access.infrastructure.logging_setup import log_event, redact_text

_LOGGER = logging.getLogger("face_access.capture")
_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


class _SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)


def _read_image_file(path: Path) -> np.ndarray | None:
    """读取并解码图片文件；失败返回 None。

    先由 Python 读字节再 ``cv2.imdecode``，绕开 OpenCV 在 Windows 上
    ``cv2.imread`` 不支持非 ASCII 路径的限制（例如中文目录）。
    """
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if not data:
        return None
    buffer = np.frombuffer(data, dtype=np.uint8)
    try:
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except cv2.error:
        return None
    if image is None or image.size == 0:
        return None
    return image


class FileFrameSource:
    """本地视频/单图/图片序列帧源，实现 ``FrameSource`` 协议。"""

    def __init__(
        self,
        path: str | Path,
        *,
        fps: float = 15.0,
        loop: bool = True,
        realtime: bool = True,
        clock: Any = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        capture_factory: Callable[[Path], Any] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._path = Path(path)
        self._fps = float(fps)
        self._loop = bool(loop)
        self._realtime = bool(realtime)
        self._clock = clock if clock is not None else _SystemClock()
        self._monotonic = monotonic
        self._sleep = sleep
        self._capture_factory = capture_factory
        self._logger = logger if logger is not None else _LOGGER
        self._opened = False
        self._kind: str | None = None
        self._capture: Any = None
        self._frame_id = 0
        self._next_deadline: float | None = None
        self._images: list[Path] = []
        self._image_index = 0
        self._single_image: np.ndarray | None = None
        self._eof = False

    # ------------------------------------------------------------------ 属性
    @property
    def path(self) -> Path:
        return self._path

    @property
    def opened(self) -> bool:
        return self._opened

    @property
    def kind(self) -> str | None:
        return self._kind

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_id(self) -> int:
        return self._frame_id

    @property
    def at_eof(self) -> bool:
        return self._eof

    # ------------------------------------------------------------------ 生命周期
    def open(self) -> None:
        if self._opened:
            return
        if not self._path.exists():
            raise FrameSourceError(f"帧源路径不存在：{self._path}")
        self._eof = False
        self._frame_id = 0
        self._next_deadline = None
        self._capture = None
        self._single_image = None
        if self._path.is_dir():
            images = sorted(
                (
                    item
                    for item in self._path.iterdir()
                    if item.is_file() and item.suffix.lower() in _IMAGE_EXTENSIONS
                ),
                key=lambda item: item.name,
            )
            if not images:
                raise FrameSourceError(f"图片序列目录中没有支持的图片文件：{self._path}")
            self._images = images
            self._image_index = 0
            self._kind = "images"
            self._opened = True
            return
        if self._path.suffix.lower() in _IMAGE_EXTENSIONS:
            self._kind = "single_image"
            self._opened = True
            return
        self._open_video_capture()
        self._kind = "video"
        self._opened = True
        log_event(
            self._logger,
            logging.INFO,
            "file_source_opened",
            "文件视频帧源已打开",
            source=self._path.name,
            fps=self._fps,
            loop=self._loop,
            realtime=self._realtime,
        )

    def _open_video_capture(self) -> None:
        if self._capture_factory is not None:
            capture = self._capture_factory(self._path)
        else:
            capture = cv2.VideoCapture(str(self._path))
        is_opened = getattr(capture, "isOpened", None)
        if callable(is_opened) and not bool(is_opened()):
            release = getattr(capture, "release", None)
            if callable(release):
                with contextlib.suppress(Exception):
                    release()
            raise FrameSourceError(f"无法打开视频文件：{self._path}")
        self._capture = capture

    def _release_capture(self) -> None:
        capture = self._capture
        self._capture = None
        if capture is None:
            return
        release = getattr(capture, "release", None)
        if callable(release):
            try:
                release()
            except Exception:  # noqa: BLE001
                self._logger.debug("释放视频句柄异常", exc_info=True)

    def close(self) -> None:
        self._release_capture()
        self._opened = False
        self._eof = False
        self._next_deadline = None
        self._images = []
        self._image_index = 0
        self._single_image = None
        self._kind = None

    # ------------------------------------------------------------------ 读取
    def _pace(self) -> None:
        if not self._realtime or self._fps <= 0:
            return
        now = self._monotonic()
        if self._next_deadline is not None:
            wait = self._next_deadline - now
            if wait > 0:
                self._sleep(wait)
                now = self._monotonic()
        self._next_deadline = now + 1.0 / self._fps

    def read(self) -> Frame | None:
        if not self._opened:
            raise FrameSourceError("帧源尚未打开，请先调用 open()")
        if self._kind == "video":
            image = self._read_video_frame()
        elif self._kind == "images":
            image = self._read_image_sequence_frame()
        elif self._kind == "single_image":
            image = self._read_single_image_frame()
        else:
            raise FrameSourceError("帧源状态异常：未知来源类型")
        if image is None:
            return None
        frame = Frame(image=image, captured_at=self._clock.now(), frame_id=self._frame_id)
        self._frame_id += 1
        return frame

    def _read_video_frame(self) -> np.ndarray | None:
        self._pace()
        if self._eof or self._capture is None:
            return None
        ok, image = self._capture.read()
        if ok and image is not None:
            return image
        if not self._loop:
            self._eof = True
            self._release_capture()
            return None
        # EOF 回到开头，frame_id 归零以便 M4 重置跟踪器。
        self._frame_id = 0
        self._reset_video_position()
        if self._capture is None:
            return None
        ok, image = self._capture.read()
        if not ok or image is None:
            log_event(
                self._logger,
                logging.WARNING,
                "file_source_loop_failed",
                "视频循环回到开头后仍无法读取帧，视为结束",
                source=self._path.name,
            )
            self._eof = True
            self._release_capture()
            return None
        return image

    def _reset_video_position(self) -> None:
        capture = self._capture
        if capture is not None:
            seek = getattr(capture, "set", None)
            if callable(seek):
                try:
                    if bool(seek(cv2.CAP_PROP_POS_FRAMES, 0)):
                        return
                except Exception:  # noqa: BLE001 - seek 失败则退化为重新打开
                    self._logger.debug("视频 seek 回开头失败，尝试重新打开", exc_info=True)
        self._release_capture()
        try:
            self._open_video_capture()
        except FrameSourceError as exc:
            log_event(
                self._logger,
                logging.WARNING,
                "file_source_reopen_failed",
                "视频重新打开失败",
                source=self._path.name,
                error=redact_text(str(exc)),
            )
            self._eof = True

    def _read_single_image_frame(self) -> np.ndarray | None:
        if self._eof:
            return None
        if self._single_image is None:
            image = _read_image_file(self._path)
            if image is None:
                raise FrameSourceError(f"无法解码图片文件：{self._path}")
            self._single_image = image
        if not self._loop:
            self._eof = True
        return self._single_image

    def _read_image_sequence_frame(self) -> np.ndarray | None:
        if not self._images:
            return None
        if self._image_index >= len(self._images):
            if not self._loop:
                self._eof = True
                return None
            self._image_index = 0
            self._frame_id = 0
        self._pace()
        image_path = self._images[self._image_index]
        image = _read_image_file(image_path)
        if image is None:
            raise FrameSourceError(f"无法解码图片序列帧：{image_path}")
        self._image_index += 1
        return image


__all__ = ["FileFrameSource"]
