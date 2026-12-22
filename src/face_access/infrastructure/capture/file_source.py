"""文件帧源（DESIGN 5.7）：视频文件、单张图片、图片序列目录。

- 视频文件按 ``fps`` 实时节奏出帧（``fps<=0`` 或 ``realtime=False`` 时全速）；
- ``loop=True`` 时 EOF 回到开头并**重置 frame_id 为 0**，供 M4 据此重置跟踪器；
- ``loop=False`` 时 EOF 后 ``read()`` 返回 ``None``；
- 单张图片：按帧重复输出（``loop=False`` 仅输出一帧），不做实时限速；
- 目录图片序列：按文件名排序逐张输出，同样支持 loop 与实时节奏。
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import shutil
import sys
import tempfile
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
_ASCII_TMP_DIR_NAME = "face-access-tmp"


class _SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)


def _is_windows() -> bool:
    return sys.platform == "win32"


def _capture_is_opened(capture: Any) -> bool:
    is_opened = getattr(capture, "isOpened", None)
    return not callable(is_opened) or bool(is_opened())


def _release_quietly(capture: Any) -> None:
    release = getattr(capture, "release", None)
    if callable(release):
        with contextlib.suppress(Exception):
            release()


def _windows_short_path(path: Path) -> Path | None:
    """Windows 下获取 8.3 短路径；非 Windows、失败或短路径仍含非 ASCII 时返回 None。"""
    if not _is_windows():
        return None
    try:
        get_short_path = ctypes.windll.kernel32.GetShortPathNameW
        get_short_path.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
        get_short_path.restype = ctypes.c_uint32
        buffer = ctypes.create_unicode_buffer(32768)
        written = get_short_path(str(path), buffer, len(buffer))
        if written == 0 or written >= len(buffer):
            return None
        short = Path(buffer.value)
    except Exception:  # noqa: BLE001 - 短路径仅作尽力而为的优化
        return None
    if short == path or not str(short).isascii():
        return None
    return short


def _ascii_temp_candidates() -> list[Path]:
    """按可靠性排序的候选 ASCII 临时根目录（不新增配置项）。"""
    candidates: list[Path] = []
    if _is_windows():
        program_data = os.environ.get("PROGRAMDATA", "").strip()
        if program_data:
            candidates.append(Path(program_data) / _ASCII_TMP_DIR_NAME)
        public_dir = os.environ.get("PUBLIC", "").strip()
        if public_dir:
            candidates.append(Path(public_dir) / _ASCII_TMP_DIR_NAME)
        system_drive = os.environ.get("SYSTEMDRIVE", "C:").strip() or "C:"
        candidates.append(Path(f"{system_drive}\\{_ASCII_TMP_DIR_NAME}"))
    temp_root = Path(tempfile.gettempdir())
    if str(temp_root).isascii():
        candidates.append(temp_root / _ASCII_TMP_DIR_NAME)
    if not _is_windows():
        candidates.append(Path("/tmp") / _ASCII_TMP_DIR_NAME)
        candidates.append(Path("/var/tmp") / _ASCII_TMP_DIR_NAME)
    return candidates


def _ascii_temp_root(explicit_root: Path | None = None) -> Path | None:
    """返回可写且路径全为 ASCII 的临时根目录；找不到时返回 None。"""
    candidates = [explicit_root] if explicit_root is not None else _ascii_temp_candidates()
    for candidate in candidates:
        if candidate is None or not str(candidate).isascii():
            continue
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            fd, probe = tempfile.mkstemp(prefix=".probe-", dir=str(candidate))
            os.close(fd)
            Path(probe).unlink(missing_ok=True)
        except OSError:
            continue
        if candidate.is_dir():
            return candidate
    return None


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
        ascii_tmp_root: str | Path | None = None,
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
        self._ascii_tmp_root = Path(ascii_tmp_root) if ascii_tmp_root is not None else None
        self._opened = False
        self._kind: str | None = None
        self._capture: Any = None
        self._temp_dir: Path | None = None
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
            if not _capture_is_opened(capture):
                _release_quietly(capture)
                raise FrameSourceError(f"无法打开视频文件：{self._path}")
            self._capture = capture
            return

        capture = self._try_open_video(self._path)
        if capture is not None:
            self._capture = capture
            return
        if not (_is_windows() or not str(self._path).isascii()):
            raise FrameSourceError(self._video_open_error_message())

        capture, redirect_detail = self._open_via_ascii_redirect()
        if capture is not None:
            self._capture = capture
            return
        self._cleanup_ascii_temp()
        raise FrameSourceError(self._video_open_error_message(redirect_detail))

    def _try_open_video(self, path: Path) -> Any | None:
        try:
            capture = cv2.VideoCapture(str(path))
        except Exception:  # noqa: BLE001 - OpenCV 后端可能抛出异常
            self._logger.debug("打开视频文件异常：%s", path, exc_info=True)
            return None
        if _capture_is_opened(capture):
            return capture
        _release_quietly(capture)
        return None

    def _open_via_ascii_redirect(self) -> tuple[Any | None, str | None]:
        """直接打开失败后的 ASCII 路径重定向：先 8.3 短路径，再复制临时副本。"""
        short_path = _windows_short_path(self._path)
        if short_path is not None:
            capture = self._try_open_video(short_path)
            if capture is not None:
                log_event(
                    self._logger,
                    logging.INFO,
                    "file_source_video_redirected",
                    "视频路径含非 ASCII 字符，已改用 Windows 短路径打开",
                    source=self._path.name,
                    mode="short_path",
                )
                return capture, None
        try:
            ascii_path = self._copy_video_to_ascii_temp()
        except FrameSourceError as exc:
            return None, str(exc)
        capture = self._try_open_video(ascii_path)
        if capture is not None:
            log_event(
                self._logger,
                logging.INFO,
                "file_source_video_redirected",
                "视频路径含非 ASCII 字符，已复制到 ASCII 临时目录打开",
                source=self._path.name,
                mode="temp_copy",
            )
            return capture, None
        self._cleanup_ascii_temp()
        return None, "已尝试 8.3 短路径与复制到 ASCII 临时目录，仍无法打开"

    def _copy_video_to_ascii_temp(self) -> Path:
        root = _ascii_temp_root(self._ascii_tmp_root)
        if root is None:
            raise FrameSourceError(
                "未找到可写的 ASCII 临时目录（已尝试 ProgramData/系统盘/tempfile 目录）"
            )
        temp_dir = Path(tempfile.mkdtemp(prefix="face-access-", dir=str(root)))
        suffix = self._path.suffix if self._path.suffix.isascii() else ""
        target = temp_dir / f"video{suffix}"
        try:
            shutil.copyfile(self._path, target)
        except OSError as exc:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise FrameSourceError(f"复制视频到 ASCII 临时目录失败：{exc}") from exc
        self._temp_dir = temp_dir
        return target

    def _cleanup_ascii_temp(self) -> None:
        temp_dir = self._temp_dir
        self._temp_dir = None
        if temp_dir is not None:
            with contextlib.suppress(OSError):
                shutil.rmtree(temp_dir, ignore_errors=True)

    def _video_open_error_message(self, detail: str | None = None) -> str:
        reason = "OpenCV 无法打开该视频路径"
        if detail:
            reason = f"{reason}（{detail}）"
        return (
            f"无法打开视频文件：{self._path}（原因：{reason}；"
            "建议：确认文件格式受支持；Windows 下可尝试将视频移至仅含 ASCII 字符的路径，"
            "或改用 RTSP 视频源）"
        )

    def _release_capture(self) -> None:
        capture = self._capture
        self._capture = None
        if capture is not None:
            release = getattr(capture, "release", None)
            if callable(release):
                try:
                    release()
                except Exception:  # noqa: BLE001
                    self._logger.debug("释放视频句柄异常", exc_info=True)
        self._cleanup_ascii_temp()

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
