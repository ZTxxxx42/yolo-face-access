"""采集基础设施单测：文件/RTSP/USB 帧源、帧中枢、活体与执行器工厂。"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from _helpers import DEFAULT_NOW, FakeClock, make_image

from face_access.application.ports import AccessEventRecord, Frame, LivenessResult
from face_access.infrastructure.capture import (
    FileFrameSource,
    FrameHub,
    FrameSourceError,
    LiveCaptureSource,
    ReconnectBackoff,
    RtspFrameSource,
    UsbFrameSource,
    apply_ffmpeg_capture_options,
    build_ffmpeg_capture_options,
    create_frame_source,
)
from face_access.infrastructure.capture import file_source as file_source_module
from face_access.infrastructure.capture import rtsp_source as rtsp_module
from face_access.infrastructure.config import ActuatorConfig, CameraConfig, LivenessConfig
from face_access.infrastructure.vision import (
    NoopAccessActuator,
    NoopLivenessChecker,
    VisionError,
    create_actuator,
    create_liveness_checker,
)

RAW_RTSP_URL = "rtsp://admin:secret@192.168.1.10:554/stream"
REDACTED_RTSP_URL = "rtsp://192.168.1.10:554/stream"
FFMPEG_ENV_VAR = "OPENCV_FFMPEG_CAPTURE_OPTIONS"


def find_logs(caplog: pytest.LogCaptureFixture, event: str) -> list[Any]:
    return [rec for rec in caplog.records if getattr(rec, "event", None) == event]


def write_image(path: Path, image: np.ndarray) -> Path:
    """用 ``cv2.imencode`` + ``Path.write_bytes`` 写图（兼容 Windows 中文路径）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    assert ok
    path.write_bytes(encoded.tobytes())
    return path


def solid_image(value: int, *, width: int = 32, height: int = 24) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


def make_frame(frame_id: int, *, captured_at: datetime = DEFAULT_NOW) -> Frame:
    return Frame(image=make_image(8, 6, seed=frame_id), captured_at=captured_at, frame_id=frame_id)


def make_event_record(**overrides: Any) -> AccessEventRecord:
    values: dict[str, Any] = {
        "id": "evt-1",
        "occurred_at": DEFAULT_NOW,
        "person_id": "p1",
        "person_no_snapshot": "E001",
        "person_name_snapshot": "Alice",
        "decision": "allowed",
        "decision_reason": "matched",
        "similarity": 0.9,
        "threshold_snapshot": 0.45,
        "face_count": 1,
        "track_id": 3,
        "landmarks": None,
        "snapshot_path": "snapshots/evt-1.jpg",
        "snapshot_status": "stored",
        "created_at": DEFAULT_NOW,
    }
    values.update(overrides)
    return AccessEventRecord(**values)


def assert_no_secret(caplog: pytest.LogCaptureFixture) -> None:
    """任何日志的消息与常见字段都不得出现 RTSP 凭据。"""
    for rec in caplog.records:
        assert "secret" not in rec.getMessage()
        for key in ("camera", "error", "source", "url"):
            value = getattr(rec, key, None)
            if value is not None:
                assert "secret" not in str(value)


class FakeVideoCapture:
    """模拟 ``cv2.VideoCapture``：按帧列表返回，支持 EOF 后 seek 回开头。"""

    def __init__(
        self,
        frames: list[np.ndarray] | None = None,
        *,
        is_open: bool = True,
        seek_ok: bool = True,
        read_error: BaseException | None = None,
    ) -> None:
        self.frames = list(frames or [])
        self.index = 0
        self.is_open = is_open
        self.seek_ok = seek_ok
        self.read_error = read_error
        self.read_calls = 0
        self.set_calls: list[tuple[int, Any]] = []
        self.released = 0

    def isOpened(self) -> bool:  # noqa: N802 - 模拟 OpenCV 接口
        return self.is_open

    def read(self) -> tuple[bool, np.ndarray | None]:
        self.read_calls += 1
        if self.read_error is not None:
            raise self.read_error
        if self.index >= len(self.frames):
            return False, None
        image = self.frames[self.index]
        self.index += 1
        return True, image

    def set(self, prop: int, value: Any) -> bool:
        self.set_calls.append((prop, value))
        if prop == cv2.CAP_PROP_POS_FRAMES and value == 0:
            if not self.seek_ok:
                return False
            self.index = 0
            return True
        return True

    def release(self) -> None:
        self.released += 1


class OnceThenFailCapture:
    """只成功返回第一帧，之后即使 seek 回开头也一直失败的采集句柄。"""

    def __init__(self, first: np.ndarray) -> None:
        self.first = first
        self.read_calls = 0
        self.released = 0

    def isOpened(self) -> bool:  # noqa: N802 - 模拟 OpenCV 接口
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        self.read_calls += 1
        if self.read_calls == 1:
            return True, self.first
        return False, None

    def set(self, prop: int, value: Any) -> bool:
        return True

    def release(self) -> None:
        self.released += 1


# ---------------------------------------------------------------------------
# ReconnectBackoff
# ---------------------------------------------------------------------------
class TestReconnectBackoff:
    def test_defaults(self) -> None:
        backoff = ReconnectBackoff()
        assert backoff.min_delay_s == 1.0
        assert backoff.max_delay_s == 30.0
        assert backoff.jitter == pytest.approx(0.2)
        assert backoff.current_delay_s == 1.0

    @pytest.mark.parametrize(
        ("min_delay", "max_delay", "jitter", "expected"),
        [
            (0.0, 30.0, 0.2, "min_delay_s 必须大于 0"),
            (-1.0, 30.0, 0.2, "min_delay_s 必须大于 0"),
            (5.0, 1.0, 0.2, "max_delay_s 不能小于 min_delay_s"),
            (1.0, 30.0, -0.1, "jitter 必须在 0..1 之间"),
            (1.0, 30.0, 1.5, "jitter 必须在 0..1 之间"),
        ],
    )
    def test_invalid_params(
        self, min_delay: float, max_delay: float, jitter: float, expected: str
    ) -> None:
        with pytest.raises(ValueError) as exc_info:
            ReconnectBackoff(min_delay, max_delay, jitter=jitter)
        assert expected in str(exc_info.value)

    def test_exponential_growth_and_cap(self) -> None:
        backoff = ReconnectBackoff(1.0, 30.0, jitter=0.2, random_fn=lambda: 0.5)
        delays = [backoff.next_delay() for _ in range(7)]
        assert delays == pytest.approx([1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0])
        assert backoff.current_delay_s == 30.0

    def test_jitter_bounds(self) -> None:
        low = ReconnectBackoff(1.0, 10.0, jitter=0.25, random_fn=lambda: 0.0)
        mid = ReconnectBackoff(1.0, 10.0, jitter=0.25, random_fn=lambda: 0.5)
        high = ReconnectBackoff(1.0, 10.0, jitter=0.25, random_fn=lambda: 1.0)
        assert low.next_delay() == pytest.approx(0.75)
        assert mid.next_delay() == pytest.approx(1.0)
        assert high.next_delay() == pytest.approx(1.25)

    def test_zero_jitter_has_no_fluctuation(self) -> None:
        backoff = ReconnectBackoff(2.0, 8.0, jitter=0.0, random_fn=lambda: 1.0)
        assert backoff.next_delay() == pytest.approx(2.0)
        assert backoff.next_delay() == pytest.approx(4.0)

    def test_reset_restores_initial_delay(self) -> None:
        backoff = ReconnectBackoff(1.0, 30.0, jitter=0.0)
        assert backoff.next_delay() == pytest.approx(1.0)
        assert backoff.next_delay() == pytest.approx(2.0)
        assert backoff.current_delay_s == 4.0
        backoff.reset()
        assert backoff.current_delay_s == 1.0
        assert backoff.next_delay() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# FileFrameSource：单张图片 / 图片序列 / 视频
# ---------------------------------------------------------------------------
class TestFileFrameSourceSingleImage:
    @pytest.fixture
    def image_path(self, tmp_path: Path) -> Path:
        return write_image(tmp_path / "face.png", make_image(64, 48, seed=3))

    def test_open_and_repeat_with_loop(self, image_path: Path) -> None:
        clock = FakeClock()
        source = FileFrameSource(image_path, loop=True, realtime=False, clock=clock)
        assert source.kind is None
        assert source.opened is False
        source.open()
        assert source.opened is True
        assert source.kind == "single_image"
        assert source.path == image_path
        assert source.fps == 15.0

        first = source.read()
        assert first is not None
        assert first.frame_id == 0
        assert first.captured_at == DEFAULT_NOW
        assert first.image.shape == (48, 64, 3)
        assert np.array_equal(first.image, make_image(64, 48, seed=3))

        clock.advance(1.5)
        second = source.read()
        assert second is not None
        assert second.frame_id == 1
        assert second.captured_at == clock.now()
        assert source.frame_id == 2

        source.open()
        assert source.frame_id == 2
        source.close()
        assert source.opened is False
        assert source.kind is None
        assert source.at_eof is False
        with pytest.raises(FrameSourceError, match="请先调用 open"):
            source.read()

    def test_single_image_without_loop(self, image_path: Path) -> None:
        source = FileFrameSource(image_path, loop=False, realtime=False)
        source.open()
        first = source.read()
        assert first is not None
        assert first.frame_id == 0
        assert source.at_eof is True
        assert source.read() is None
        assert source.read() is None
        assert source.frame_id == 1

    def test_missing_path(self, tmp_path: Path) -> None:
        source = FileFrameSource(tmp_path / "missing.png")
        with pytest.raises(FrameSourceError, match="帧源路径不存在"):
            source.open()
        assert source.opened is False

    def test_undecodable_image(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.png"
        bad.write_bytes(b"not-an-image")
        source = FileFrameSource(bad)
        source.open()
        with pytest.raises(FrameSourceError, match="无法解码图片文件"):
            source.read()

    def test_empty_image_file(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty.png"
        empty.write_bytes(b"")
        source = FileFrameSource(empty)
        source.open()
        with pytest.raises(FrameSourceError, match="无法解码图片文件"):
            source.read()

    def test_read_before_open(self, image_path: Path) -> None:
        source = FileFrameSource(image_path)
        with pytest.raises(FrameSourceError, match="帧源尚未打开"):
            source.read()


class TestFileFrameSourceImageSequence:
    @pytest.fixture
    def sequence_dir(self, tmp_path: Path) -> Path:
        seq = tmp_path / "frames"
        write_image(seq / "a.png", solid_image(10))
        write_image(seq / "b.PNG", solid_image(20))
        (seq / "notes.txt").write_text("忽略非图片文件", encoding="utf-8")
        (seq / "subdir.png").mkdir()
        return seq

    def test_sorted_sequence_and_loop(self, sequence_dir: Path) -> None:
        clock = FakeClock()
        source = FileFrameSource(sequence_dir, loop=True, realtime=False, clock=clock)
        source.open()
        assert source.kind == "images"
        assert source.opened is True

        first = source.read()
        second = source.read()
        assert first is not None and second is not None
        assert int(first.image[0, 0, 0]) == 10
        assert int(second.image[0, 0, 0]) == 20
        assert (first.frame_id, second.frame_id) == (0, 1)
        assert first.captured_at == clock.now()

        wrapped = source.read()
        assert wrapped is not None
        assert wrapped.frame_id == 0
        assert int(wrapped.image[0, 0, 0]) == 10
        after = source.read()
        assert after is not None
        assert after.frame_id == 1
        assert int(after.image[0, 0, 0]) == 20

    def test_sequence_without_loop(self, sequence_dir: Path) -> None:
        source = FileFrameSource(sequence_dir, loop=False, realtime=False)
        source.open()
        assert source.read() is not None
        assert source.read() is not None
        assert source.at_eof is False
        assert source.read() is None
        assert source.at_eof is True
        assert source.read() is None
        assert source.frame_id == 2

    def test_empty_directory(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()
        (empty / "readme.txt").write_text("无图片", encoding="utf-8")
        source = FileFrameSource(empty)
        with pytest.raises(FrameSourceError, match="没有支持的图片文件"):
            source.open()
        assert source.opened is False

    def test_undecodable_frame_in_sequence(self, tmp_path: Path) -> None:
        seq = tmp_path / "seq"
        seq.mkdir()
        (seq / "a.png").write_bytes(b"broken")
        write_image(seq / "b.png", solid_image(30))
        source = FileFrameSource(seq, realtime=False)
        source.open()
        with pytest.raises(FrameSourceError, match="无法解码图片序列帧"):
            source.read()

    def test_close_clears_state_and_allows_reopen(self, sequence_dir: Path) -> None:
        source = FileFrameSource(sequence_dir, loop=True, realtime=False)
        source.open()
        assert source.read() is not None
        source.close()
        assert source.opened is False
        assert source.kind is None
        assert source.at_eof is False
        source.open()
        assert source.kind == "images"
        reopened = source.read()
        assert reopened is not None
        assert reopened.frame_id == 0
        assert int(reopened.image[0, 0, 0]) == 10


class TestFileFrameSourceVideo:
    @pytest.fixture
    def video_path(self, tmp_path: Path) -> Path:
        path = tmp_path / "clip.mp4"
        path.write_bytes(b"")
        return path

    def test_open_logs_and_reads_with_loop(
        self, video_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        clock = FakeClock()
        img1 = make_image(32, 24, seed=1)
        img2 = make_image(32, 24, seed=2)
        cap = FakeVideoCapture([img1, img2])
        factory_paths: list[Path] = []
        logger = logging.getLogger("test.capture.video")

        def factory(path: Path) -> FakeVideoCapture:
            factory_paths.append(path)
            return cap

        source = FileFrameSource(
            video_path,
            fps=10.0,
            loop=True,
            realtime=False,
            clock=clock,
            capture_factory=factory,
            logger=logger,
        )
        source.open()
        assert source.kind == "video"
        assert factory_paths == [video_path]

        opened = find_logs(caplog, "file_source_opened")
        assert len(opened) == 1
        assert opened[0].name == "test.capture.video"
        assert opened[0].source == "clip.mp4"
        assert opened[0].fps == 10.0
        assert opened[0].loop is True
        assert opened[0].realtime is False

        first = source.read()
        second = source.read()
        assert first is not None and second is not None
        assert (first.frame_id, second.frame_id) == (0, 1)
        assert np.array_equal(first.image, img1)
        assert np.array_equal(second.image, img2)
        assert first.captured_at == DEFAULT_NOW
        assert clock.advance(0.2) == source.read().captured_at

        assert (cv2.CAP_PROP_POS_FRAMES, 0) in cap.set_calls
        assert find_logs(caplog, "file_source_loop_failed") == []

    def test_video_without_loop_reaches_eof(self, video_path: Path) -> None:
        img1 = make_image(32, 24, seed=1)
        img2 = make_image(32, 24, seed=2)
        cap = FakeVideoCapture([img1, img2])
        source = FileFrameSource(
            video_path,
            loop=False,
            realtime=False,
            capture_factory=lambda _path: cap,
        )
        source.open()
        assert source.read() is not None
        assert source.read() is not None
        assert source.at_eof is False
        assert source.read() is None
        assert source.at_eof is True
        assert cap.released == 1
        assert cap.read_calls == 3
        assert source.read() is None
        assert cap.read_calls == 3

    def test_seek_failure_reopens_capture(self, video_path: Path) -> None:
        img1 = make_image(32, 24, seed=1)
        img2 = make_image(32, 24, seed=2)
        first_cap = FakeVideoCapture([img1], seek_ok=False)
        second_cap = FakeVideoCapture([img1, img2])
        caps = [first_cap, second_cap]
        factory_paths: list[Path] = []

        def factory(path: Path) -> FakeVideoCapture:
            factory_paths.append(path)
            return caps.pop(0)

        source = FileFrameSource(
            video_path, loop=True, realtime=False, capture_factory=factory
        )
        source.open()
        assert source.read().frame_id == 0
        reopened = source.read()
        assert reopened is not None
        assert reopened.frame_id == 0
        assert np.array_equal(reopened.image, img1)
        following = source.read()
        assert following is not None
        assert following.frame_id == 1
        assert np.array_equal(following.image, img2)

        assert factory_paths == [video_path, video_path]
        assert first_cap.released == 1
        assert first_cap.set_calls == [(cv2.CAP_PROP_POS_FRAMES, 0)]
        assert second_cap.set_calls == []

    def test_reopen_failure_warns_and_ends(
        self, video_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        img1 = make_image(32, 24, seed=1)
        cap = FakeVideoCapture([img1], seek_ok=False)
        calls = 0

        def factory(_path: Path) -> FakeVideoCapture:
            nonlocal calls
            calls += 1
            if calls == 1:
                return cap
            raise FrameSourceError("重新打开失败")

        source = FileFrameSource(
            video_path, loop=True, realtime=False, capture_factory=factory
        )
        source.open()
        assert source.read() is not None
        assert source.read() is None
        assert source.at_eof is True
        assert cap.released == 1
        warnings = find_logs(caplog, "file_source_reopen_failed")
        assert len(warnings) == 1
        assert warnings[0].levelno == logging.WARNING
        assert warnings[0].source == "clip.mp4"
        assert "重新打开失败" in warnings[0].error

    def test_reopen_returning_unopened_capture_warns(
        self, video_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        img1 = make_image(32, 24, seed=1)
        first_cap = FakeVideoCapture([img1], seek_ok=False)
        bad_cap = FakeVideoCapture(is_open=False)
        caps = [first_cap, bad_cap]

        source = FileFrameSource(
            video_path,
            loop=True,
            realtime=False,
            capture_factory=lambda _path: caps.pop(0),
        )
        source.open()
        assert source.read() is not None
        assert source.read() is None
        assert source.at_eof is True
        assert first_cap.released == 1
        assert bad_cap.released == 1
        warnings = find_logs(caplog, "file_source_reopen_failed")
        assert len(warnings) == 1
        assert "无法打开视频文件" in warnings[0].error

    def test_loop_reread_failure_warns_and_ends(
        self, video_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        img1 = make_image(32, 24, seed=1)
        cap = OnceThenFailCapture(img1)
        source = FileFrameSource(
            video_path, loop=True, realtime=False, capture_factory=lambda _path: cap
        )
        source.open()
        first = source.read()
        assert first is not None
        assert first.frame_id == 0
        assert source.read() is None
        assert source.at_eof is True
        assert cap.released == 1
        warnings = find_logs(caplog, "file_source_loop_failed")
        assert len(warnings) == 1
        assert warnings[0].source == "clip.mp4"

    def test_open_failure_releases_and_raises(self, video_path: Path) -> None:
        cap = FakeVideoCapture(is_open=False)
        source = FileFrameSource(
            video_path, realtime=False, capture_factory=lambda _path: cap
        )
        with pytest.raises(FrameSourceError, match="无法打开视频文件"):
            source.open()
        assert cap.released == 1
        assert source.opened is False
        assert source.kind is None

    def test_pacing_waits_between_frames(self, video_path: Path) -> None:
        frames = [make_image(16, 12, seed=i) for i in range(3)]
        cap = FakeVideoCapture(frames)
        ticks = iter([0.0, 0.0, 0.1, 0.15, 0.2])
        sleeps: list[float] = []
        source = FileFrameSource(
            video_path,
            fps=10.0,
            realtime=True,
            monotonic=lambda: next(ticks),
            sleep=sleeps.append,
            capture_factory=lambda _path: cap,
        )
        source.open()
        for _ in range(3):
            assert source.read() is not None
        assert sleeps == pytest.approx([0.1, 0.05])

    def test_no_pacing_when_not_realtime(self, video_path: Path) -> None:
        cap = FakeVideoCapture([make_image(16, 12, seed=0)])

        def forbidden() -> float:
            raise AssertionError("realtime=False 不应读取单调时钟")

        def forbidden_sleep(_delay: float) -> None:
            raise AssertionError("realtime=False 不应 sleep")

        source = FileFrameSource(
            video_path,
            fps=10.0,
            realtime=False,
            monotonic=forbidden,
            sleep=forbidden_sleep,
            capture_factory=lambda _path: cap,
        )
        source.open()
        assert source.read() is not None

    def test_no_pacing_when_fps_non_positive(self, video_path: Path) -> None:
        cap = FakeVideoCapture([make_image(16, 12, seed=0)])

        def forbidden() -> float:
            raise AssertionError("fps<=0 不应读取单调时钟")

        source = FileFrameSource(
            video_path,
            fps=0.0,
            realtime=True,
            monotonic=forbidden,
            sleep=lambda _delay: (_ for _ in ()).throw(AssertionError("不应 sleep")),
            capture_factory=lambda _path: cap,
        )
        source.open()
        assert source.read() is not None

    def test_close_resets_and_reopen_resets_frame_id(self, video_path: Path) -> None:
        img1 = make_image(16, 12, seed=0)
        caps = [FakeVideoCapture([img1, img1]), FakeVideoCapture([img1])]
        factory_paths: list[Path] = []

        def factory(path: Path) -> FakeVideoCapture:
            factory_paths.append(path)
            return caps.pop(0)

        source = FileFrameSource(
            video_path, loop=True, realtime=False, capture_factory=factory
        )
        source.open()
        assert source.read() is not None
        assert source.read() is not None
        assert source.frame_id == 2
        source.close()
        assert source.opened is False
        assert source.kind is None
        assert source.frame_id == 2

        source.open()
        reopened = source.read()
        assert reopened is not None
        assert reopened.frame_id == 0
        assert len(factory_paths) == 2

    def test_close_ignores_release_exception(
        self, video_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)

        class BrokenReleaseCapture(FakeVideoCapture):
            def release(self) -> None:
                raise RuntimeError("释放句柄失败")

        cap = BrokenReleaseCapture()
        source = FileFrameSource(
            video_path, realtime=False, capture_factory=lambda _path: cap
        )
        source.open()
        source.close()
        assert source.opened is False
        assert source.kind is None


# ---------------------------------------------------------------------------
# FileFrameSource：Windows 非 ASCII 视频路径重定向
# ---------------------------------------------------------------------------
def _create_ascii_tmp_root() -> Path:
    """在测试环境可用的 ASCII 基目录下创建临时目录（兼容 Windows 中文用户名）。"""
    bases = [
        Path(tempfile.gettempdir()),
        Path(os.environ.get("PROGRAMDATA", "")),
        Path(os.environ.get("PUBLIC", "")),
        Path("/tmp"),
    ]
    for base in bases:
        if not str(base).strip() or not str(base).isascii() or not base.is_dir():
            continue
        try:
            return Path(tempfile.mkdtemp(prefix="face-access-test-", dir=str(base)))
        except OSError:
            continue
    raise RuntimeError("测试环境没有可用的 ASCII 临时目录")


@pytest.fixture
def ascii_tmp_root() -> Iterator[Path]:
    root = _create_ascii_tmp_root()
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _make_chinese_video_path(tmp_path: Path, content: bytes = b"fake-video") -> Path:
    directory = tmp_path / "中文目录"
    directory.mkdir(parents=True, exist_ok=True)
    video = directory / "测试视频.mp4"
    video.write_bytes(content)
    return video


class TestFileFrameSourceVideoAsciiRedirect:
    def test_direct_open_in_chinese_path_succeeds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        video = _make_chinese_video_path(tmp_path)
        image = make_image(16, 12, seed=1)
        cap = FakeVideoCapture([image])
        calls: list[str] = []

        def fake_capture(source: str) -> FakeVideoCapture:
            calls.append(source)
            return cap

        monkeypatch.setattr(file_source_module.cv2, "VideoCapture", fake_capture)
        source = FileFrameSource(video, loop=False, realtime=False)
        source.open()
        assert calls == [str(video)]
        frame = source.read()
        assert frame is not None
        assert np.array_equal(frame.image, image)
        source.close()

    def test_fallback_copies_to_ascii_temp_and_cleans_up(
        self,
        tmp_path: Path,
        ascii_tmp_root: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.INFO)
        video = _make_chinese_video_path(tmp_path, b"fake-video-bytes")
        image = make_image(16, 12, seed=2)
        calls: list[str] = []
        copied_content: list[bytes] = []
        success_path: list[Path] = []

        def fake_capture(source: str) -> FakeVideoCapture:
            calls.append(source)
            if not source.isascii():
                return FakeVideoCapture(is_open=False)
            path = Path(source)
            copied_content.append(path.read_bytes())
            success_path.append(path)
            return FakeVideoCapture([image])

        monkeypatch.setattr(file_source_module, "_windows_short_path", lambda _path: None)
        monkeypatch.setattr(file_source_module.cv2, "VideoCapture", fake_capture)
        source = FileFrameSource(
            video, loop=False, realtime=False, ascii_tmp_root=ascii_tmp_root
        )
        source.open()
        assert len(calls) == 2
        assert calls[0] == str(video)
        assert calls[1].isascii()
        assert copied_content == [b"fake-video-bytes"]
        assert success_path[0].is_relative_to(ascii_tmp_root)
        assert success_path[0].exists()
        assert video.exists()

        redirected = find_logs(caplog, "file_source_video_redirected")
        assert len(redirected) == 1
        assert redirected[0].mode == "temp_copy"
        assert redirected[0].source == video.name

        frame = source.read()
        assert frame is not None
        assert np.array_equal(frame.image, image)
        temp_dir = success_path[0].parent
        source.close()
        assert not temp_dir.exists()
        assert video.exists()
        assert list(ascii_tmp_root.iterdir()) == []

    def test_short_path_redirect_success(
        self,
        tmp_path: Path,
        ascii_tmp_root: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.INFO)
        video = _make_chinese_video_path(tmp_path)
        short_path = ascii_tmp_root / "SHORT~1.MP4"
        image = make_image(16, 12, seed=3)
        calls: list[str] = []

        def fake_capture(source: str) -> FakeVideoCapture:
            calls.append(source)
            if source == str(short_path):
                return FakeVideoCapture([image])
            return FakeVideoCapture(is_open=False)

        monkeypatch.setattr(file_source_module, "_is_windows", lambda: True)
        monkeypatch.setattr(
            file_source_module, "_windows_short_path", lambda _path: short_path
        )
        monkeypatch.setattr(file_source_module.cv2, "VideoCapture", fake_capture)
        source = FileFrameSource(video, loop=False, realtime=False)
        source.open()
        assert calls == [str(video), str(short_path)]
        assert source.read() is not None
        redirected = find_logs(caplog, "file_source_video_redirected")
        assert len(redirected) == 1
        assert redirected[0].mode == "short_path"
        source.close()
        assert list(ascii_tmp_root.iterdir()) == []

    def test_all_strategies_fail_raises_clear_error_and_cleans_temp(
        self,
        tmp_path: Path,
        ascii_tmp_root: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        video = _make_chinese_video_path(tmp_path)
        calls: list[str] = []

        def fake_capture(source: str) -> FakeVideoCapture:
            calls.append(source)
            return FakeVideoCapture(is_open=False)

        monkeypatch.setattr(file_source_module, "_windows_short_path", lambda _path: None)
        monkeypatch.setattr(file_source_module.cv2, "VideoCapture", fake_capture)
        source = FileFrameSource(
            video, loop=False, realtime=False, ascii_tmp_root=ascii_tmp_root
        )
        with pytest.raises(FrameSourceError) as exc_info:
            source.open()
        message = str(exc_info.value)
        assert "无法打开视频文件" in message
        assert str(video) in message
        assert "ASCII" in message
        assert "RTSP" in message
        assert len(calls) == 2
        assert source.opened is False
        assert source.kind is None
        assert list(ascii_tmp_root.iterdir()) == []
        assert video.exists()

    def test_no_ascii_temp_root_raises_clear_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        video = _make_chinese_video_path(tmp_path)
        non_ascii_root = tmp_path / "中文临时目录"

        def fake_capture(_source: str) -> FakeVideoCapture:
            return FakeVideoCapture(is_open=False)

        monkeypatch.setattr(file_source_module, "_windows_short_path", lambda _path: None)
        monkeypatch.setattr(file_source_module.cv2, "VideoCapture", fake_capture)
        source = FileFrameSource(
            video, loop=False, realtime=False, ascii_tmp_root=non_ascii_root
        )
        with pytest.raises(FrameSourceError) as exc_info:
            source.open()
        message = str(exc_info.value)
        assert "无法打开视频文件" in message
        assert str(video) in message
        assert "ASCII 临时目录" in message
        assert "RTSP" in message
        assert not non_ascii_root.exists()

    def test_ascii_path_failure_on_non_windows_does_not_copy(
        self, ascii_tmp_root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        video = ascii_tmp_root / "clip.mp4"
        video.write_bytes(b"fake-video")
        calls: list[str] = []

        def fake_capture(source: str) -> FakeVideoCapture:
            calls.append(source)
            return FakeVideoCapture(is_open=False)

        monkeypatch.setattr(file_source_module, "_is_windows", lambda: False)
        monkeypatch.setattr(file_source_module.cv2, "VideoCapture", fake_capture)
        source = FileFrameSource(video, loop=False, realtime=False)
        with pytest.raises(FrameSourceError, match="无法打开视频文件"):
            source.open()
        assert calls == [str(video)]

    def test_open_real_video_in_chinese_path(
        self, tmp_path: Path, ascii_tmp_root: Path
    ) -> None:
        ascii_video = ascii_tmp_root / "source.mp4"
        writer = cv2.VideoWriter(
            str(ascii_video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (32, 24)
        )
        if not writer.isOpened():
            pytest.skip("当前 OpenCV 构建没有可用的 mp4v 编码器")
        try:
            for value in (10, 20, 30):
                writer.write(solid_image(value, width=32, height=24))
        finally:
            writer.release()

        video = _make_chinese_video_path(tmp_path, ascii_video.read_bytes())
        source = FileFrameSource(
            video, loop=False, realtime=False, ascii_tmp_root=ascii_tmp_root
        )
        source.open()
        try:
            frame = source.read()
            assert frame is not None
            assert frame.image.shape == (24, 32, 3)
        finally:
            source.close()
        assert video.exists()


# ---------------------------------------------------------------------------
# FrameHub
# ---------------------------------------------------------------------------
class TestFrameHub:
    def test_initial_state(self) -> None:
        hub = FrameHub()
        assert hub.raw_seq == -1
        assert hub.preview_seq == -1
        assert hub.closed is False
        assert hub.latest() is None
        assert hub.latest_annotated() is None

    def test_publish_and_latest(self) -> None:
        hub = FrameHub()
        f0 = make_frame(0)
        f1 = make_frame(1)
        assert hub.publish(f0) == 0
        assert hub.raw_seq == 0
        assert hub.latest() == (0, f0)
        assert hub.publish(f1) == 1
        assert hub.raw_seq == 1
        assert hub.latest() == (1, f1)

    def test_wait_for_frame_immediate_and_timeout(self) -> None:
        hub = FrameHub()
        f0 = make_frame(0)
        hub.publish(f0)
        assert hub.wait_for_frame(after_seq=-1, timeout=0.05) == (0, f0)
        assert hub.wait_for_frame(after_seq=0, timeout=0.01) is None
        assert hub.wait_for_frame(after_seq=-1, timeout=0.01) == (0, f0)

    def test_wait_for_frame_wakes_on_new_frame(self) -> None:
        hub = FrameHub()
        hub.publish(make_frame(0))
        f1 = make_frame(1)
        results: list[Any] = []

        def waiter() -> None:
            results.append(hub.wait_for_frame(after_seq=0, timeout=2.0))

        thread = threading.Thread(target=waiter, daemon=True)
        thread.start()
        hub.publish(f1)
        thread.join(timeout=3.0)
        assert not thread.is_alive()
        assert results == [(1, f1)]

    def test_wait_for_frame_wakes_on_close(self) -> None:
        hub = FrameHub()
        hub.publish(make_frame(0))
        results: list[Any] = []

        def waiter() -> None:
            results.append(hub.wait_for_frame(after_seq=0, timeout=2.0))

        thread = threading.Thread(target=waiter, daemon=True)
        thread.start()
        hub.close()
        thread.join(timeout=3.0)
        assert not thread.is_alive()
        assert results == [None]
        assert hub.closed is True

    def test_publish_after_close_is_still_readable(self) -> None:
        hub = FrameHub()
        hub.publish(make_frame(0))
        hub.close()
        f1 = make_frame(1)
        assert hub.publish(f1) == 1
        assert hub.latest() == (1, f1)
        assert hub.wait_for_frame(after_seq=0, timeout=0.05) == (1, f1)
        assert hub.wait_for_frame(after_seq=1, timeout=0.05) is None

    def test_publish_annotated_defaults_and_copies_bytes(self) -> None:
        hub = FrameHub()
        before = datetime.now(UTC)
        source = bytearray(b"\xff\xd8preview")
        seq = hub.publish_annotated(source)  # type: ignore[arg-type]
        after = datetime.now(UTC)
        source[0] = ord("z")

        assert seq == 0
        assert hub.preview_seq == 0
        latest = hub.latest_annotated()
        assert latest is not None
        stored_seq, jpeg, captured_at = latest
        assert stored_seq == 0
        assert jpeg == b"\xff\xd8preview"
        assert isinstance(jpeg, bytes)
        assert captured_at.tzinfo is not None
        assert before <= captured_at <= after

    def test_publish_annotated_explicit_timestamp(self) -> None:
        hub = FrameHub()
        stamp = datetime(2026, 2, 1, 8, 0, 0, tzinfo=UTC)
        assert hub.publish_annotated(b"\xff\xd8a", captured_at=stamp) == 0
        assert hub.publish_annotated(b"\xff\xd8b", stamp) == 1
        assert hub.latest_annotated() == (1, b"\xff\xd8b", stamp)

    @pytest.mark.parametrize("bad", ["文本", None, 123, ["a"], memoryview(b"abc")])
    def test_publish_annotated_rejects_non_bytes(self, bad: Any) -> None:
        hub = FrameHub()
        with pytest.raises(TypeError, match="预览图必须是 JPEG 字节"):
            hub.publish_annotated(bad)

    def test_wait_for_annotated_immediate_timeout_and_wake(self) -> None:
        hub = FrameHub()
        assert hub.wait_for_annotated(after_seq=-1, timeout=0.01) is None
        stamp = DEFAULT_NOW
        hub.publish_annotated(b"jpeg-0", captured_at=stamp)
        assert hub.wait_for_annotated(after_seq=-1, timeout=0.05) == (0, b"jpeg-0", stamp)
        assert hub.wait_for_annotated(after_seq=0, timeout=0.01) is None

        results: list[Any] = []

        def waiter() -> None:
            results.append(hub.wait_for_annotated(after_seq=0, timeout=2.0))

        thread = threading.Thread(target=waiter, daemon=True)
        thread.start()
        hub.publish_annotated(b"jpeg-1", captured_at=stamp)
        thread.join(timeout=3.0)
        assert not thread.is_alive()
        assert results == [(1, b"jpeg-1", stamp)]

    def test_wait_for_annotated_wakes_on_close(self) -> None:
        hub = FrameHub()
        hub.publish_annotated(b"jpeg-0")
        results: list[Any] = []

        def waiter() -> None:
            results.append(hub.wait_for_annotated(after_seq=0, timeout=2.0))

        thread = threading.Thread(target=waiter, daemon=True)
        thread.start()
        hub.close()
        thread.join(timeout=3.0)
        assert not thread.is_alive()
        assert results == [None]
        hub.publish_annotated(b"jpeg-1")
        assert hub.latest_annotated() is not None
        assert hub.latest_annotated()[1] == b"jpeg-1"

    def test_clear_empties_without_rewinding_sequence(self) -> None:
        hub = FrameHub()
        hub.publish(make_frame(0))
        hub.publish_annotated(b"jpeg-0")
        hub.clear()
        assert hub.latest() is None
        assert hub.latest_annotated() is None
        assert hub.raw_seq == 0
        assert hub.preview_seq == 0
        assert hub.wait_for_frame(after_seq=-1, timeout=0.01) is None
        assert hub.publish(make_frame(1)) == 1
        assert hub.publish_annotated(b"jpeg-1") == 1
        assert hub.latest()[0] == 1
        assert hub.latest_annotated()[0] == 1


# ---------------------------------------------------------------------------
# FFmpeg 选项与 RTSP/USB 帧源
# ---------------------------------------------------------------------------
class TestFfmpegCaptureOptions:
    def test_build_defaults(self) -> None:
        assert build_ffmpeg_capture_options() == "rtsp_transport;tcp|stimeout;5000000"

    @pytest.mark.parametrize(
        ("transport", "timeout_s", "timeout_key", "expected"),
        [
            ("udp", 2.5, "timeout", "rtsp_transport;udp|timeout;2500000"),
            ("tcp", 1.0, "stimeout", "rtsp_transport;tcp|stimeout;1000000"),
            ("udp", 0.0005, "stimeout", "rtsp_transport;udp|stimeout;500"),
        ],
    )
    def test_build_variants(
        self, transport: str, timeout_s: float, timeout_key: str, expected: str
    ) -> None:
        value = build_ffmpeg_capture_options(transport, timeout_s, timeout_key=timeout_key)
        assert value == expected

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"transport": "http"}, "不支持的 RTSP 传输协议"),
            ({"open_timeout_s": 0.0}, "open_timeout_s 必须大于 0"),
            ({"open_timeout_s": -1.0}, "open_timeout_s 必须大于 0"),
            ({"timeout_key": "rw_timeout"}, "不支持的 FFmpeg 超时选项键"),
        ],
    )
    def test_build_rejects_invalid(self, kwargs: dict[str, Any], expected: str) -> None:
        with pytest.raises(ValueError, match=expected):
            build_ffmpeg_capture_options(**kwargs)

    def test_apply_sets_given_environ(self) -> None:
        environ: dict[str, str] = {}
        value = apply_ffmpeg_capture_options(
            "udp", 3.0, timeout_key="timeout", environ=environ
        )
        assert value == "rtsp_transport;udp|timeout;3000000"
        assert environ == {FFMPEG_ENV_VAR: value}

    def test_apply_writes_os_environ_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(FFMPEG_ENV_VAR, "旧值")
        value = apply_ffmpeg_capture_options()
        assert os.environ[FFMPEG_ENV_VAR] == value == "rtsp_transport;tcp|stimeout;5000000"


class TestLiveCaptureSourceBase:
    def test_negative_max_reconnect_attempts(self) -> None:
        with pytest.raises(ValueError, match="max_reconnect_attempts 不能为负数"):
            LiveCaptureSource(label="cam", max_reconnect_attempts=-1)

    def test_open_close_and_read_before_open(self) -> None:
        source = LiveCaptureSource(label="cam")
        assert source.state == "idle"
        assert source.label == "cam"
        assert source.opened is False
        with pytest.raises(FrameSourceError, match="帧源尚未打开"):
            source.read()
        source.close()
        assert source.state == "idle"

    def test_missing_capture_factory_gives_up(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        source = LiveCaptureSource(label="cam", max_reconnect_attempts=0)
        source.open()
        assert source.read() is None
        # max_reconnect_attempts=0 时首次失败即放弃，不会进入 reconnecting 状态。
        assert source.state == "connecting"
        gave_up = find_logs(caplog, "camera_connect_gave_up")
        assert len(gave_up) == 1
        assert gave_up[0].levelno == logging.ERROR
        assert gave_up[0].attempts == 1
        assert gave_up[0].error == "未配置采集句柄工厂"
        assert find_logs(caplog, "camera_reconnect_scheduled") == []

    def test_factory_returning_none(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level(logging.INFO)
        source = LiveCaptureSource(
            label="cam", capture_factory=lambda: None, max_reconnect_attempts=0
        )
        source.open()
        assert source.read() is None
        gave_up = find_logs(caplog, "camera_connect_gave_up")
        assert len(gave_up) == 1
        assert gave_up[0].error == "采集句柄工厂返回 None"

    def test_factory_returning_unopened_capture_releases(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        cap = FakeVideoCapture(is_open=False)
        source = LiveCaptureSource(
            label="cam", capture_factory=lambda: cap, max_reconnect_attempts=0
        )
        source.open()
        assert source.read() is None
        assert cap.released == 1
        gave_up = find_logs(caplog, "camera_connect_gave_up")
        assert len(gave_up) == 1
        assert gave_up[0].error == "采集句柄 isOpened() 为 False"

    def test_factory_exception_is_sanitized(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level(logging.INFO)

        def broken_factory() -> Any:
            raise RuntimeError(f"连接失败 {RAW_RTSP_URL}")

        source = LiveCaptureSource(
            label=REDACTED_RTSP_URL,
            capture_factory=broken_factory,
            max_reconnect_attempts=0,
        )
        source.open()
        assert source.read() is None
        gave_up = find_logs(caplog, "camera_connect_gave_up")
        assert len(gave_up) == 1
        assert "secret" not in gave_up[0].error
        assert REDACTED_RTSP_URL in gave_up[0].error
        assert_no_secret(caplog)


class TestRtspFrameSource:
    @pytest.mark.parametrize(
        ("bad_url", "expected"),
        [
            ("", "RTSP 源未配置 URL"),
            ("   ", "RTSP 源未配置 URL"),
            (None, "RTSP 源未配置 URL"),
            (123, "RTSP 源未配置 URL"),
            ("http://192.168.1.10/stream", "RTSP URL 必须以 rtsp:// 或 rtsps:// 开头"),
        ],
    )
    def test_invalid_url(self, bad_url: Any, expected: str) -> None:
        with pytest.raises(FrameSourceError, match=expected):
            RtspFrameSource(bad_url)

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"transport": "http"}, "不支持的 RTSP 传输协议"),
            ({"open_timeout_s": 0.0}, "open_timeout_s 与 read_timeout_s 必须大于 0"),
            ({"read_timeout_s": -0.5}, "open_timeout_s 与 read_timeout_s 必须大于 0"),
            ({"timeout_key": "rw_timeout"}, "不支持的 FFmpeg 超时选项键"),
        ],
    )
    def test_invalid_params(self, kwargs: dict[str, Any], expected: str) -> None:
        with pytest.raises(ValueError, match=expected):
            RtspFrameSource(RAW_RTSP_URL, **kwargs)

    def test_properties_and_redaction(self) -> None:
        source = RtspFrameSource(
            f"  {RAW_RTSP_URL}  ", transport="udp", capture_factory=lambda: None
        )
        assert source.redacted_url == REDACTED_RTSP_URL
        assert source.label == REDACTED_RTSP_URL
        assert source.transport == "udp"
        assert source.state == "idle"
        assert source.opened is False
        assert source.frame_id == 0
        assert source.reconnect_count == 0
        assert source.max_reconnect_attempts is None

        plain = RtspFrameSource(
            "rtsps://camera.local/live", capture_factory=lambda: None
        )
        assert plain.redacted_url == "rtsps://camera.local/live"
        assert plain.label == "rtsps://camera.local/live"

    def test_open_close_state_machine_logs(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level(logging.INFO)
        source = RtspFrameSource(RAW_RTSP_URL, capture_factory=lambda: None)
        source.open()
        assert source.opened is True
        assert source.state == "connecting"
        source.open()
        assert source.state == "connecting"
        source.close()
        assert source.opened is False
        assert source.state == "closed"
        with pytest.raises(FrameSourceError, match="帧源尚未打开"):
            source.read()

        changes = find_logs(caplog, "camera_state_changed")
        assert [(c.previous_state, c.state) for c in changes] == [
            ("idle", "connecting"),
            ("connecting", "closed"),
        ]
        assert all(c.camera == REDACTED_RTSP_URL for c in changes)
        assert_no_secret(caplog)

    def test_reconnect_backoff_and_sanitized_logs(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        delays: list[float] = []

        def failing_factory() -> Any:
            raise RuntimeError(f"无法连接 {RAW_RTSP_URL}")

        source = RtspFrameSource(
            RAW_RTSP_URL,
            reconnect=ReconnectBackoff(1.0, 4.0, jitter=0.0),
            capture_factory=failing_factory,
            sleep=delays.append,
            max_reconnect_attempts=2,
            apply_ffmpeg_options=False,
        )
        source.open()
        assert source.read() is None
        assert delays == pytest.approx([1.0, 2.0])
        assert source.reconnect_count == 0
        assert source.opened is True
        assert source.state == "reconnecting"

        scheduled = find_logs(caplog, "camera_reconnect_scheduled")
        assert len(scheduled) == 2
        assert [s.attempt for s in scheduled] == [1, 2]
        assert [s.delay_s for s in scheduled] == pytest.approx([1.0, 2.0])
        for item in scheduled:
            assert item.camera == REDACTED_RTSP_URL
            assert REDACTED_RTSP_URL in item.error
            assert item.name == "face_access.capture"

        gave_up = find_logs(caplog, "camera_connect_gave_up")
        assert len(gave_up) == 1
        assert gave_up[0].levelno == logging.ERROR
        assert gave_up[0].attempts == 3
        assert gave_up[0].camera == REDACTED_RTSP_URL
        assert REDACTED_RTSP_URL in gave_up[0].error
        assert_no_secret(caplog)

        changes = find_logs(caplog, "camera_state_changed")
        assert [(c.previous_state, c.state) for c in changes] == [
            ("idle", "connecting"),
            ("connecting", "reconnecting"),
        ]

    def test_close_interrupts_reconnect_sleep(self) -> None:
        delays: list[float] = []

        def failing_factory() -> Any:
            raise RuntimeError("连接失败")

        source = RtspFrameSource(
            RAW_RTSP_URL,
            reconnect=ReconnectBackoff(1.0, 8.0, jitter=0.0),
            capture_factory=failing_factory,
            sleep=lambda delay: (delays.append(delay), source.close()),
            apply_ffmpeg_options=False,
        )
        source.open()
        assert source.read() is None
        assert delays == pytest.approx([1.0])
        assert source.opened is False
        assert source.state == "closed"

    def test_stream_failure_reconnects_and_resets_frame_id(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        img1 = make_image(32, 24, seed=1)
        img2 = make_image(32, 24, seed=2)
        cap1 = FakeVideoCapture([img1])
        cap2 = FakeVideoCapture([img1, img2])
        caps = [cap1, cap2]
        sleeps: list[float] = []
        calls = 0

        def factory() -> FakeVideoCapture:
            nonlocal calls
            calls += 1
            return caps.pop(0)

        source = RtspFrameSource(
            RAW_RTSP_URL,
            reconnect=ReconnectBackoff(1.0, 4.0, jitter=0.0),
            capture_factory=factory,
            sleep=sleeps.append,
            apply_ffmpeg_options=False,
        )
        source.open()
        first = source.read()
        assert first is not None
        assert first.frame_id == 0
        assert source.state == "streaming"

        second = source.read()
        assert second is not None
        assert second.frame_id == 0
        assert np.array_equal(second.image, img1)
        assert source.reconnect_count == 1
        assert source.state == "streaming"
        assert cap1.released == 1
        assert sleeps == []
        assert calls == 2

        third = source.read()
        assert third is not None
        assert third.frame_id == 1
        assert np.array_equal(third.image, img2)

        read_failed = find_logs(caplog, "camera_read_failed")
        assert len(read_failed) == 1
        assert read_failed[0].levelno == logging.WARNING
        assert read_failed[0].camera == REDACTED_RTSP_URL
        assert read_failed[0].frame_id == 1
        changes = find_logs(caplog, "camera_state_changed")
        # 重连首次即成功：状态未离开 streaming，因此不会出现 reconnecting 切换。
        assert [(c.previous_state, c.state) for c in changes] == [
            ("idle", "connecting"),
            ("connecting", "streaming"),
        ]
        assert_no_secret(caplog)

    def test_reconnect_then_immediate_read_failure_releases_capture(self) -> None:
        img1 = make_image(32, 24, seed=1)
        cap1 = FakeVideoCapture([img1])
        cap2 = FakeVideoCapture([])
        cap3 = FakeVideoCapture([img1])
        caps = [cap1, cap2, cap3]

        source = RtspFrameSource(
            RAW_RTSP_URL,
            reconnect=ReconnectBackoff(1.0, 4.0, jitter=0.0),
            capture_factory=lambda: caps.pop(0),
            sleep=lambda _delay: None,
            apply_ffmpeg_options=False,
        )
        source.open()
        assert source.read() is not None
        assert source.read() is None
        assert cap1.released == 1
        assert cap2.released == 1
        assert source.reconnect_count == 1

        recovered = source.read()
        assert recovered is not None
        assert recovered.frame_id == 0
        assert len(caps) == 0

    def test_read_exception_counts_as_missing_frame(self) -> None:
        img1 = make_image(32, 24, seed=1)
        broken = FakeVideoCapture(read_error=RuntimeError("驱动异常"))
        healthy = FakeVideoCapture([img1])
        caps = [broken, healthy]
        source = RtspFrameSource(
            RAW_RTSP_URL,
            reconnect=ReconnectBackoff(1.0, 4.0, jitter=0.0),
            capture_factory=lambda: caps.pop(0),
            sleep=lambda _delay: None,
            apply_ffmpeg_options=False,
        )
        source.open()
        frame = source.read()
        assert frame is not None
        assert frame.frame_id == 0
        assert np.array_equal(frame.image, img1)
        assert broken.released == 1

    def test_default_factory_applies_ffmpeg_options_and_timeouts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        img1 = make_image(32, 24, seed=1)
        created = FakeVideoCapture([img1])
        video_calls: list[tuple[str, Any]] = []
        applied: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        def fake_video_capture(url: str, api: Any = None) -> FakeVideoCapture:
            video_calls.append((url, api))
            return created

        def fake_apply(*args: Any, **kwargs: Any) -> str:
            applied.append((args, kwargs))
            return "rtsp_transport;tcp|stimeout;1500000"

        monkeypatch.setattr(rtsp_module.cv2, "VideoCapture", fake_video_capture)
        monkeypatch.setattr(rtsp_module, "apply_ffmpeg_capture_options", fake_apply)

        source = RtspFrameSource(
            RAW_RTSP_URL, open_timeout_s=1.5, read_timeout_s=2.5
        )
        source.open()
        frame = source.read()
        assert frame is not None
        assert frame.frame_id == 0
        assert video_calls == [(RAW_RTSP_URL, cv2.CAP_FFMPEG)]
        assert applied == [(("tcp", 1.5), {"timeout_key": "stimeout"})]
        assert (cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 1500) in created.set_calls
        assert (cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2500) in created.set_calls


class TestUsbFrameSource:
    def test_properties(self) -> None:
        source = UsbFrameSource(0, capture_factory=lambda: None)
        assert source.label == "usb:0"
        assert source.index == 0
        assert source.state == "idle"

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"index": -1}, "USB 摄像头 index 不能为负数"),
            ({"width": 0}, "USB 摄像头 width/height 必须大于 0"),
            ({"height": -10}, "USB 摄像头 width/height 必须大于 0"),
            ({"fps": -0.1}, "USB 摄像头 fps 不能为负数"),
        ],
    )
    def test_validation(self, kwargs: dict[str, Any], expected: str) -> None:
        with pytest.raises(ValueError, match=expected):
            UsbFrameSource(**kwargs)

    def test_reads_with_injected_factory(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level(logging.INFO)
        img1 = make_image(32, 24, seed=1)
        cap = FakeVideoCapture([img1])
        source = UsbFrameSource(0, capture_factory=lambda: cap, sleep=lambda _d: None)
        source.open()
        frame = source.read()
        assert frame is not None
        assert frame.frame_id == 0
        assert frame.captured_at.tzinfo == UTC
        assert np.array_equal(frame.image, img1)
        changes = find_logs(caplog, "camera_state_changed")
        assert all(c.camera == "usb:0" for c in changes)

    def test_default_factory_sets_properties(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        img1 = make_image(32, 24, seed=1)
        created = FakeVideoCapture([img1])
        calls: list[Any] = []

        def fake_video_capture(index: Any) -> FakeVideoCapture:
            calls.append(index)
            return created

        monkeypatch.setattr(rtsp_module.cv2, "VideoCapture", fake_video_capture)
        source = UsbFrameSource(2, width=640, height=480, fps=10.0)
        source.open()
        frame = source.read()
        assert frame is not None
        assert calls == [2]
        assert (cv2.CAP_PROP_FRAME_WIDTH, 640) in created.set_calls
        assert (cv2.CAP_PROP_FRAME_HEIGHT, 480) in created.set_calls
        assert (cv2.CAP_PROP_FPS, 10.0) in created.set_calls

    def test_default_factory_skips_fps_when_zero(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        created = FakeVideoCapture([make_image(8, 6, seed=0)])
        monkeypatch.setattr(rtsp_module.cv2, "VideoCapture", lambda _index: created)
        source = UsbFrameSource(0, fps=0.0)
        try:
            source.open()
        finally:
            source.close()
        assert all(prop != cv2.CAP_PROP_FPS for prop, _value in created.set_calls)


class TestCreateFrameSource:
    def test_file_source(self, tmp_path: Path) -> None:
        image_path = write_image(tmp_path / "a.png", solid_image(7))
        clock = FakeClock()
        camera = CameraConfig(
            source_type="file",
            file={"path": str(image_path), "loop": False, "realtime": False, "fps": 5.0},
        )
        source = create_frame_source(camera, clock=clock)
        assert isinstance(source, FileFrameSource)
        assert source.path == image_path
        assert source.fps == 5.0
        source.open()
        assert source.kind == "single_image"
        first = source.read()
        assert first is not None
        assert first.frame_id == 0
        assert first.captured_at == DEFAULT_NOW
        assert source.read() is None

    def test_rtsp_source_uses_config_and_backoff(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        delays: list[float] = []

        def failing_factory() -> Any:
            raise RuntimeError(f"连接失败 {RAW_RTSP_URL}")

        camera = CameraConfig(
            source_type="rtsp",
            rtsp={"url": RAW_RTSP_URL, "transport": "udp", "open_timeout_s": 2.0},
            reconnect={"min_delay_s": 2.0, "max_delay_s": 8.0},
        )

        holder: dict[str, RtspFrameSource] = {}

        def capturing_sleep(delay: float) -> None:
            delays.append(delay)
            holder["source"].close()

        source = create_frame_source(
            camera,
            capture_factory=failing_factory,
            sleep=capturing_sleep,
        )
        assert isinstance(source, RtspFrameSource)
        holder["source"] = source
        assert source.redacted_url == REDACTED_RTSP_URL
        assert source.label == REDACTED_RTSP_URL
        assert source.transport == "udp"
        source.open()
        assert source.read() is None
        assert len(delays) == 1
        assert 1.6 <= delays[0] <= 2.4
        assert source.state == "closed"
        assert_no_secret(caplog)

    def test_usb_source(self) -> None:
        camera = CameraConfig(
            source_type="usb",
            usb={"index": 1, "width": 640, "height": 480, "fps": 10.0},
        )
        source = create_frame_source(camera)
        assert isinstance(source, UsbFrameSource)
        assert source.index == 1
        assert source.label == "usb:1"

    def test_unsupported_source_type(self) -> None:
        camera = SimpleNamespace(
            source_type="bad",
            reconnect=SimpleNamespace(min_delay_s=1.0, max_delay_s=2.0),
        )
        with pytest.raises(FrameSourceError, match="不支持的摄像头来源类型"):
            create_frame_source(camera)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 活体检查器与门禁执行器工厂
# ---------------------------------------------------------------------------
class TestLivenessFactory:
    def test_noop_checker_default(self) -> None:
        checker = NoopLivenessChecker()
        assert checker.enabled is False
        result = checker.check(object())
        assert result == LivenessResult(passed=True, skipped=True, score=None, reason="disabled")

    def test_noop_checker_enabled_raises(self) -> None:
        with pytest.raises(VisionError, match="第一版不支持启用活体检测"):
            NoopLivenessChecker(enabled=True)

    def test_factory_defaults(self) -> None:
        checker = create_liveness_checker()
        assert isinstance(checker, NoopLivenessChecker)
        assert checker.enabled is False
        from_config = create_liveness_checker(LivenessConfig())
        assert isinstance(from_config, NoopLivenessChecker)
        assert from_config.enabled is False

    def test_factory_from_config(self) -> None:
        config = SimpleNamespace(enabled=False, provider="noop")
        checker = create_liveness_checker(config)
        assert checker.enabled is False
        assert checker.check(None).skipped is True

    def test_factory_enabled_raises(self) -> None:
        with pytest.raises(VisionError, match="第一版不支持启用活体检测"):
            create_liveness_checker(SimpleNamespace(enabled=True, provider="noop"))
        with pytest.raises(VisionError, match="第一版不支持启用活体检测"):
            create_liveness_checker(enabled=True)

    def test_factory_unsupported_provider_raises(self) -> None:
        with pytest.raises(VisionError, match="不支持的活体检测提供方"):
            create_liveness_checker(SimpleNamespace(enabled=False, provider="silent"))
        with pytest.raises(VisionError, match="不支持的活体检测提供方"):
            create_liveness_checker(provider="deep")

    def test_factory_kwargs_override_config(self) -> None:
        checker = create_liveness_checker(
            SimpleNamespace(enabled=True, provider="noop"), enabled=False
        )
        assert checker.enabled is False
        with pytest.raises(VisionError, match="不支持的活体检测提供方"):
            create_liveness_checker(
                SimpleNamespace(enabled=False, provider="noop"), provider="deep"
            )


class TestActuatorFactory:
    def test_noop_actuator_logs_with_default_logger(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        actuator = NoopAccessActuator()
        assert actuator.actuator_type == "noop"
        actuator.trigger(make_event_record())

        logs = find_logs(caplog, "actuator_invoked")
        assert len(logs) == 1
        record = logs[0]
        assert record.name == "face_access.actuator"
        assert record.levelno == logging.INFO
        assert record.actuator_type == "noop"
        assert record.event_id == "evt-1"
        assert record.person_id == "p1"
        assert record.decision == "allowed"

    def test_noop_actuator_custom_logger(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level(logging.INFO)
        logger = logging.getLogger("test.actuator.custom")
        actuator = NoopAccessActuator(logger=logger)
        actuator.trigger(
            make_event_record(
                id="evt-2",
                person_id=None,
                person_no_snapshot=None,
                person_name_snapshot=None,
                decision="denied",
                decision_reason="stranger",
            )
        )
        logs = find_logs(caplog, "actuator_invoked")
        assert len(logs) == 1
        assert logs[0].name == "test.actuator.custom"
        assert logs[0].event_id == "evt-2"
        assert logs[0].person_id is None
        assert logs[0].decision == "denied"

    def test_noop_actuator_rejects_unknown_type(self) -> None:
        with pytest.raises(VisionError, match="不支持的门禁执行器类型"):
            NoopAccessActuator(actuator_type="relay")

    def test_create_actuator_defaults(self) -> None:
        actuator = create_actuator()
        assert isinstance(actuator, NoopAccessActuator)
        from_config = create_actuator(ActuatorConfig())
        assert isinstance(from_config, NoopAccessActuator)
        assert from_config.actuator_type == "noop"

    def test_create_actuator_from_config_and_kwargs(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        logger = logging.getLogger("test.actuator.factory")
        actuator = create_actuator(SimpleNamespace(type="noop"), logger=logger)
        actuator.trigger(make_event_record())
        logs = find_logs(caplog, "actuator_invoked")
        assert len(logs) == 1
        assert logs[0].name == "test.actuator.factory"

    def test_create_actuator_rejects_unknown_type(self) -> None:
        with pytest.raises(VisionError, match="不支持的门禁执行器类型"):
            create_actuator(actuator_type="relay")
        with pytest.raises(VisionError, match="不支持的门禁执行器类型"):
            create_actuator(SimpleNamespace(type="gpio"))
        with pytest.raises(VisionError, match="不支持的门禁执行器类型"):
            create_actuator(SimpleNamespace(type="noop"), actuator_type="relay")
