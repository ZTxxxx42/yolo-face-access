"""标注模块单元测试：框颜色语义、文字降级、freetype 回退、缩放与 JPEG 编码。"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import cv2
import numpy as np
import pytest

from face_access.inference import annotate as annotate_module
from face_access.inference.annotate import (
    COLOR_ALLOWED,
    COLOR_DENIED,
    COLOR_LABEL_BG_ALLOWED,
    COLOR_LABEL_BG_DENIED,
    COLOR_LABEL_BG_UNKNOWN,
    COLOR_TEXT,
    COLOR_UNKNOWN,
    BoxAnnotation,
    ascii_label,
    render_annotated_image,
    render_preview_jpeg,
    render_snapshot_jpeg,
)

Color = tuple[int, int, int]


def contains_color(image: np.ndarray, color: Color) -> bool:
    return bool(np.any(np.all(image == np.array(color, dtype=np.uint8), axis=-1)))


def decode_jpeg(data: bytes) -> np.ndarray:
    assert isinstance(data, bytes)
    assert data[:2] == b"\xff\xd8"
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    return decoded


def green_mask(image: np.ndarray) -> np.ndarray:
    # BGR：绿色框 G 通道高、R/B 低
    return (image[..., 1] > 120) & (image[..., 2] < 80) & (image[..., 0] < 80)


def make_scene(width: int = 640, height: int = 480) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def font_fallback_logs(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "annotation_font_fallback"
    ]


class FakeFreeType:
    """模拟 ``cv2.freetype`` 句柄。"""

    def __init__(self, *, fail_load: bool = False) -> None:
        self.fail_load = fail_load
        self.loaded: list[tuple[str, int]] = []
        self.put_calls: list[tuple[Any, ...]] = []

    def loadFont(self, font_path: str, scale: int) -> None:
        self.loaded.append((font_path, scale))
        if self.fail_load:
            raise RuntimeError("字体文件不可用")

    def getTextSize(
        self, text: str, scale: int, thickness: int
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        return (60, 16), (0, 0)

    def putText(
        self,
        canvas: Any,
        text: str,
        origin: Any,
        scale: int,
        color: Color,
        thickness: int,
        line_type: int,
        bottom_left_origin: bool,
    ) -> None:
        self.put_calls.append(
            (text, scale, color, thickness, line_type, bottom_left_origin)
        )


class FakeFreeTypeModule:
    def __init__(self, handle: FakeFreeType) -> None:
        self.handle = handle
        self.created = 0

    def createFreeType2(self) -> FakeFreeType:
        self.created += 1
        return self.handle


class BrokenFreeTypeModule:
    def createFreeType2(self) -> Any:
        raise RuntimeError("当前 OpenCV 不支持 freetype")


# --------------------------------------------------------------------------- 标签与 BoxAnnotation


class TestAsciiLabel:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("", ""),
            ("Alice | allowed", "Alice | allowed"),
            ("张三", "??"),
            ("E001 | 已拒绝", "E001 | ???"),
            ("café", "caf?"),
        ],
    )
    def test_replaces_non_ascii(self, raw: str, expected: str) -> None:
        assert ascii_label(raw) == expected

    def test_result_is_ascii(self) -> None:
        encoded = ascii_label("张三 | 工号-1").encode("ascii")
        assert encoded == b"?? | ??-1"


class TestBoxAnnotation:
    def test_defaults(self) -> None:
        annotation = BoxAnnotation(bbox=(1.0, 2.0, 3.0, 4.0))
        assert annotation.label == ""
        assert annotation.allowed is None
        assert annotation.highlight is False
        assert annotation.track_id is None

    def test_frozen(self) -> None:
        annotation = BoxAnnotation(bbox=(1.0, 2.0, 3.0, 4.0))
        with pytest.raises(dataclasses.FrozenInstanceError):
            annotation.label = "x"  # type: ignore[misc]

    def test_public_exports(self) -> None:
        assert annotate_module.__all__ == [
            "BoxAnnotation",
            "ascii_label",
            "render_annotated_image",
            "render_preview_jpeg",
            "render_snapshot_jpeg",
        ]


# --------------------------------------------------------------------------- render_annotated_image


class TestRenderAnnotatedImage:
    @pytest.mark.parametrize(
        ("bad_image", "match"),
        [
            (None, "numpy.ndarray"),
            ([1, 2, 3], "numpy.ndarray"),
            (np.zeros((10, 10), dtype=np.uint8), "BGR uint8"),
            (np.zeros((10, 10, 3), dtype=np.float32), "BGR uint8"),
            (np.zeros((10, 10, 4), dtype=np.uint8), "BGR uint8"),
            (np.zeros((0, 10, 3), dtype=np.uint8), "为空"),
        ],
        ids=["none", "list", "2d", "float32", "4ch", "empty"],
    )
    def test_rejects_invalid_image(self, bad_image: Any, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            render_annotated_image(bad_image, [])

    @pytest.mark.parametrize(
        ("allowed", "expected_color"),
        [
            (True, COLOR_ALLOWED),
            (False, COLOR_DENIED),
            (None, COLOR_UNKNOWN),
        ],
        ids=["allowed", "denied", "unknown"],
    )
    def test_box_color_follows_allowed(
        self, allowed: bool | None, expected_color: Color
    ) -> None:
        image = make_scene(320, 240)
        original = image.copy()
        output = render_annotated_image(
            image,
            [BoxAnnotation(bbox=(40.0, 60.0, 240.0, 200.0), allowed=allowed)],
        )
        assert output is not image
        assert np.array_equal(image, original)
        assert contains_color(output, expected_color)
        for other in {COLOR_ALLOWED, COLOR_DENIED, COLOR_UNKNOWN} - {expected_color}:
            assert not contains_color(output, other)

    def test_empty_annotations_returns_copy(self) -> None:
        image = make_scene(64, 48)
        output = render_annotated_image(image, [])
        assert output is not image
        assert np.array_equal(output, image)

    def test_accepts_generator_annotations(self) -> None:
        image = make_scene(320, 240)
        annotations = (
            BoxAnnotation(bbox=(20.0, 20.0, 120.0, 120.0), allowed=True) for _ in range(2)
        )
        output = render_annotated_image(image, annotations)
        assert contains_color(output, COLOR_ALLOWED)

    @pytest.mark.parametrize(
        ("normal_allowed", "highlight_allowed"),
        [(True, False), (False, True)],
    )
    def test_highlight_drawn_on_top(
        self, normal_allowed: bool, highlight_allowed: bool
    ) -> None:
        image = make_scene(320, 240)
        bbox = (40.0, 60.0, 240.0, 200.0)
        normal = BoxAnnotation(bbox=bbox, allowed=normal_allowed, highlight=False)
        highlighted = BoxAnnotation(bbox=bbox, allowed=highlight_allowed, highlight=True)
        normal_color = COLOR_ALLOWED if normal_allowed else COLOR_DENIED
        highlight_color = COLOR_ALLOWED if highlight_allowed else COLOR_DENIED

        for items in ([normal, highlighted], [highlighted, normal]):
            output = render_annotated_image(image, items)
            assert contains_color(output, highlight_color)
            assert not contains_color(output, normal_color)

    @pytest.mark.parametrize(
        ("allowed", "bg_color"),
        [
            (True, COLOR_LABEL_BG_ALLOWED),
            (False, COLOR_LABEL_BG_DENIED),
            (None, COLOR_LABEL_BG_UNKNOWN),
        ],
        ids=["allowed", "denied", "unknown"],
    )
    def test_label_background_color(self, allowed: bool | None, bg_color: Color) -> None:
        image = make_scene(320, 240)
        output = render_annotated_image(
            image,
            [
                BoxAnnotation(
                    bbox=(40.0, 100.0, 240.0, 200.0),
                    label="Alice | allowed",
                    allowed=allowed,
                )
            ],
        )
        assert contains_color(output, bg_color)
        assert contains_color(output, COLOR_TEXT)

    def test_empty_label_draws_no_background(self) -> None:
        image = make_scene(320, 240)
        output = render_annotated_image(
            image,
            [BoxAnnotation(bbox=(40.0, 100.0, 240.0, 200.0), label="", allowed=True)],
        )
        assert not contains_color(output, COLOR_LABEL_BG_ALLOWED)
        assert not contains_color(output, COLOR_TEXT)

    def test_label_near_top_edge_and_clipped_bbox(self) -> None:
        image = make_scene(320, 240)
        annotations = [
            BoxAnnotation(bbox=(0.0, 0.0, 100.0, 80.0), label="Top", allowed=True),
            BoxAnnotation(bbox=(-50.0, -40.0, 400.0, 300.0), label="Big", allowed=False),
            BoxAnnotation(bbox=(250.0, 180.0, 320.0, 240.0), label="Right", allowed=None),
        ]
        output = render_annotated_image(image, annotations)
        assert output.shape == image.shape
        assert contains_color(output, COLOR_ALLOWED)
        assert contains_color(output, COLOR_DENIED)
        assert contains_color(output, COLOR_UNKNOWN)
        assert contains_color(output, COLOR_TEXT)

    def test_non_ascii_label_does_not_raise(self) -> None:
        image = make_scene(320, 240)
        output = render_annotated_image(
            image,
            [BoxAnnotation(bbox=(20.0, 40.0, 200.0, 160.0), label="张三 | 已允许", allowed=True)],
        )
        assert output.shape == image.shape


# --------------------------------------------------------------------------- freetype 回退


class TestFreetypeFallback:
    def test_missing_freetype_warns_once_and_falls_back(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        monkeypatch.setattr(annotate_module, "_freetype_warned", False)
        monkeypatch.delattr(cv2, "freetype", raising=False)
        image = make_scene(320, 240)
        annotations = [
            BoxAnnotation(bbox=(20.0, 40.0, 200.0, 160.0), label="Alice", allowed=True)
        ]
        first = render_annotated_image(
            image, annotations, font_path="fonts/noto.ttf", logger=None
        )
        second = render_annotated_image(
            image, annotations, font_path="fonts/noto.ttf", logger=None
        )
        assert first.shape == image.shape
        assert second.shape == image.shape
        assert contains_color(first, COLOR_LABEL_BG_ALLOWED)
        logs = font_fallback_logs(caplog)
        assert len(logs) == 1
        assert logs[0].levelno == logging.WARNING
        assert logs[0].name == "face_access.inference.annotate"
        assert logs[0].font_path == "fonts/noto.ttf"

    def test_without_font_path_never_warns(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        monkeypatch.setattr(annotate_module, "_freetype_warned", False)
        monkeypatch.delattr(cv2, "freetype", raising=False)
        image = make_scene(320, 240)
        render_annotated_image(
            image,
            [BoxAnnotation(bbox=(20.0, 40.0, 200.0, 160.0), label="Alice")],
        )
        assert font_fallback_logs(caplog) == []
        assert annotate_module._freetype_warned is False

    def test_freetype_unavailable_is_treated_as_missing(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        monkeypatch.setattr(annotate_module, "_freetype_warned", False)
        monkeypatch.setattr(cv2, "freetype", BrokenFreeTypeModule(), raising=False)
        image = make_scene(320, 240)
        output = render_annotated_image(
            image,
            [BoxAnnotation(bbox=(20.0, 40.0, 200.0, 160.0), label="Alice")],
            font_path="fonts/noto.ttf",
        )
        assert output.shape == image.shape
        logs = font_fallback_logs(caplog)
        assert len(logs) == 1
        assert logs[0].font_path == "fonts/noto.ttf"

    def test_freetype_draws_original_text_without_warning(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        monkeypatch.setattr(annotate_module, "_freetype_warned", False)
        handle = FakeFreeType()
        module = FakeFreeTypeModule(handle)
        monkeypatch.setattr(cv2, "freetype", module, raising=False)
        logger = logging.getLogger("test.annotate")
        image = make_scene(320, 240)
        render_annotated_image(
            image,
            [BoxAnnotation(bbox=(20.0, 40.0, 200.0, 160.0), label="张三", allowed=True)],
            font_path="fonts/noto.ttf",
            logger=logger,
        )
        assert module.created == 1
        assert handle.loaded == [("fonts/noto.ttf", 18)]
        assert handle.put_calls == [
            ("张三", 18, COLOR_TEXT, -1, cv2.LINE_AA, True)
        ]
        assert font_fallback_logs(caplog) == []
        assert annotate_module._freetype_warned is False

    def test_freetype_load_failure_warns_once_and_falls_back(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        monkeypatch.setattr(annotate_module, "_freetype_warned", False)
        handle = FakeFreeType(fail_load=True)
        module = FakeFreeTypeModule(handle)
        monkeypatch.setattr(cv2, "freetype", module, raising=False)
        logger = logging.getLogger("test.annotate")
        image = make_scene(320, 240)
        annotations = [
            BoxAnnotation(bbox=(20.0, 40.0, 200.0, 160.0), label="张三", allowed=True)
        ]
        first = render_annotated_image(
            image, annotations, font_path="fonts/noto.ttf", logger=logger
        )
        second = render_annotated_image(
            image, annotations, font_path="fonts/noto.ttf", logger=logger
        )
        assert first.shape == image.shape
        assert second.shape == image.shape
        assert handle.put_calls == []
        logs = font_fallback_logs(caplog)
        assert len(logs) == 1
        assert logs[0].levelno == logging.WARNING
        assert logs[0].name == "test.annotate"
        assert logs[0].font_path == "fonts/noto.ttf"
        assert module.created == 2


# --------------------------------------------------------------------------- JPEG 渲染


class TestRenderJpeg:
    @pytest.mark.parametrize("renderer", [render_snapshot_jpeg, render_preview_jpeg])
    def test_returns_decodable_jpeg(self, renderer: Any) -> None:
        image = make_scene(640, 480)
        data = renderer(
            image,
            [BoxAnnotation(bbox=(100.0, 100.0, 300.0, 300.0), label="Alice", allowed=True)],
        )
        decoded = decode_jpeg(data)
        assert decoded.shape == (480, 640, 3)
        assert np.any(green_mask(decoded))

    @pytest.mark.parametrize("renderer", [render_snapshot_jpeg, render_preview_jpeg])
    @pytest.mark.parametrize("bad", [0, -1, True, 1.5, "320", None])
    def test_rejects_invalid_max_width(self, renderer: Any, bad: Any) -> None:
        image = make_scene(64, 48)
        with pytest.raises(ValueError, match="max_width_px"):
            renderer(image, [], max_width_px=bad)

    @pytest.mark.parametrize("renderer", [render_snapshot_jpeg, render_preview_jpeg])
    @pytest.mark.parametrize(
        ("bad_image", "match"),
        [
            (None, "numpy.ndarray"),
            (np.zeros((10, 10), dtype=np.uint8), "BGR uint8"),
            (np.zeros((10, 10, 3), dtype=np.float32), "BGR uint8"),
            (np.zeros((0, 10, 3), dtype=np.uint8), "为空"),
        ],
        ids=["none", "2d", "float32", "empty"],
    )
    def test_rejects_invalid_image(self, renderer: Any, bad_image: Any, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            renderer(bad_image, [])

    @pytest.mark.parametrize("renderer", [render_snapshot_jpeg, render_preview_jpeg])
    def test_does_not_upscale_small_image(self, renderer: Any) -> None:
        image = make_scene(320, 240)
        decoded = decode_jpeg(renderer(image, [], max_width_px=1280))
        assert decoded.shape == (240, 320, 3)

    def test_snapshot_scales_annotations_with_image(self) -> None:
        image = make_scene(640, 480)
        data = render_snapshot_jpeg(
            image,
            [BoxAnnotation(bbox=(100.0, 100.0, 300.0, 300.0), allowed=True)],
            max_width_px=320,
        )
        decoded = decode_jpeg(data)
        assert decoded.shape == (240, 320, 3)
        mask = green_mask(decoded)
        rows = np.where(mask.any(axis=1))[0]
        cols = np.where(mask.any(axis=0))[0]
        assert rows.size > 0
        assert cols.size > 0
        # 原 bbox (100,100)-(300,300) 随图像缩放 0.5 倍为 (50,50)-(150,150)
        assert 44 <= int(rows.min()) <= 56
        assert 44 <= int(cols.min()) <= 56
        assert 144 <= int(rows.max()) <= 156
        assert 144 <= int(cols.max()) <= 156

    def test_preview_scales_height_by_aspect_ratio(self) -> None:
        image = make_scene(1000, 500)
        decoded = decode_jpeg(render_preview_jpeg(image, [], max_width_px=500))
        assert decoded.shape == (250, 500, 3)

    def test_accepts_generator_annotations(self) -> None:
        image = make_scene(640, 480)
        annotations = (
            BoxAnnotation(bbox=(100.0, 100.0, 300.0, 300.0), allowed=True) for _ in range(2)
        )
        decoded = decode_jpeg(render_snapshot_jpeg(image, annotations, max_width_px=320))
        assert decoded.shape == (240, 320, 3)
        assert np.any(green_mask(decoded))

    def test_font_path_warns_and_renders_in_jpeg(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        monkeypatch.setattr(annotate_module, "_freetype_warned", False)
        monkeypatch.delattr(cv2, "freetype", raising=False)
        image = make_scene(640, 480)
        data = render_snapshot_jpeg(
            image,
            [BoxAnnotation(bbox=(100.0, 100.0, 300.0, 300.0), label="张三", allowed=False)],
            font_path="fonts/noto.ttf",
        )
        decoded = decode_jpeg(data)
        assert decoded.shape == (480, 640, 3)
        logs = font_fallback_logs(caplog)
        assert len(logs) == 1
        assert logs[0].font_path == "fonts/noto.ttf"
