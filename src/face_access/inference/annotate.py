"""抓拍图与实时预览的框/文字标注（中文降级 ASCII）。

- 框颜色语义：``allowed=True`` 绿色（允许通行）、``allowed=False`` 红色（拒绝）、
  ``allowed=None`` 橙黄色（未识别/低质量/无决策）；
- 文本仅使用 ASCII：调用方传入的标签若含非 ASCII 字符，统一替换为 ``?``
  （人员姓名含中文时由流水线回退为工号/ID，本模块再做兜底）；
- 环境提供 ``cv2.freetype`` 与可用字体文件时绘制 UTF-8 原文；当前 OpenCV 构建
  通常不含 ``freetype``，此时告警一次并回退到 ``cv2.putText``；
- 抓拍/预览编码前先按 ``max_width_px`` 等比缩小图像并同步缩放框坐标，
  保证文字在缩略图上清晰可读且不浪费编码带宽。
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from face_access.infrastructure.logging_setup import log_event
from face_access.infrastructure.media.image_codec import encode_jpeg, resize_max_width

_LOGGER = logging.getLogger("face_access.inference.annotate")

# BGR 颜色
COLOR_ALLOWED = (0, 180, 0)
COLOR_DENIED = (0, 0, 220)
COLOR_UNKNOWN = (0, 200, 255)
COLOR_TEXT = (255, 255, 255)
COLOR_LABEL_BG_ALLOWED = (0, 120, 0)
COLOR_LABEL_BG_DENIED = (0, 0, 150)
COLOR_LABEL_BG_UNKNOWN = (0, 130, 180)

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.55
_FONT_THICKNESS = 1
_FREETYPE_SCALE = 18

_freetype_lock = threading.Lock()
_freetype_warned = False


@dataclass(frozen=True, slots=True)
class BoxAnnotation:
    """一条待绘制的标注。"""

    bbox: tuple[float, float, float, float]
    label: str = ""
    allowed: bool | None = None
    highlight: bool = False
    track_id: int | None = None


def _validate_image(image: object) -> NDArray[np.uint8]:
    if not isinstance(image, np.ndarray):
        raise ValueError("待标注图像必须是 numpy.ndarray")
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"待标注图像必须是 BGR uint8 (H, W, 3)，收到 dtype={image.dtype} shape={image.shape}"
        )
    if image.size == 0:
        raise ValueError("待标注图像为空")
    return image


def ascii_label(label: str) -> str:
    """把任意标签转为 ASCII（不可编码字符替换为 ``?``）。"""
    if not label:
        return ""
    return label.encode("ascii", errors="replace").decode("ascii")


def _box_color(annotation: BoxAnnotation) -> tuple[int, int, int]:
    if annotation.allowed is True:
        return COLOR_ALLOWED
    if annotation.allowed is False:
        return COLOR_DENIED
    return COLOR_UNKNOWN


def _box_bg_color(annotation: BoxAnnotation) -> tuple[int, int, int]:
    if annotation.allowed is True:
        return COLOR_LABEL_BG_ALLOWED
    if annotation.allowed is False:
        return COLOR_LABEL_BG_DENIED
    return COLOR_LABEL_BG_UNKNOWN


def _warn_freetype_once(logger: logging.Logger, font_path: str) -> None:
    global _freetype_warned
    with _freetype_lock:
        if _freetype_warned:
            return
        _freetype_warned = True
    log_event(
        logger,
        logging.WARNING,
        "annotation_font_fallback",
        "当前 OpenCV 不支持 freetype 或字体不可用，标注文字回退为 ASCII 内置字体",
        font_path=font_path,
    )


def _try_freetype() -> object | None:
    module = getattr(cv2, "freetype", None)
    if module is None:
        return None
    create = getattr(module, "createFreeType2", None)
    if create is None:
        return None
    try:
        return create()
    except Exception:  # noqa: BLE001 - 环境差异防御
        return None


def _draw_text(
    canvas: NDArray[np.uint8],
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    *,
    font_path: str | None,
    logger: logging.Logger,
) -> tuple[int, int]:
    """绘制文字并返回文字尺寸 ``(width, height)``。"""
    if font_path:
        freetype = _try_freetype()
        if freetype is not None:
            try:
                font = freetype
                font.loadFont(font_path, _FREETYPE_SCALE)  # type: ignore[attr-defined]
                (width, height), _ = font.getTextSize(text, _FREETYPE_SCALE, -1)  # type: ignore[attr-defined]
                font.putText(  # type: ignore[attr-defined]
                    canvas,
                    text,
                    origin,
                    _FREETYPE_SCALE,
                    color,
                    -1,
                    cv2.LINE_AA,
                    True,
                )
                return int(width), int(height)
            except Exception:  # noqa: BLE001 - 字体文件不可用时回退
                _warn_freetype_once(logger, font_path)
        else:
            _warn_freetype_once(logger, font_path)
    safe_text = ascii_label(text)
    (width, height), baseline = cv2.getTextSize(safe_text, _FONT, _FONT_SCALE, _FONT_THICKNESS)
    cv2.putText(
        canvas,
        safe_text,
        origin,
        _FONT,
        _FONT_SCALE,
        color,
        _FONT_THICKNESS,
        cv2.LINE_AA,
    )
    return int(width), int(height + baseline)


def render_annotated_image(
    image_bgr: NDArray[np.uint8],
    annotations: Iterable[BoxAnnotation],
    *,
    font_path: str | None = None,
    logger: logging.Logger | None = None,
) -> NDArray[np.uint8]:
    """在图像副本上绘制所有框与标签，返回新的 BGR uint8 图像。"""
    image = _validate_image(image_bgr)
    active_logger = logger if logger is not None else _LOGGER
    canvas = image.copy()
    height, width = canvas.shape[:2]
    items = list(annotations)
    # 先画未高亮的框，再画高亮框，保证重要目标在最上层
    ordered = sorted(items, key=lambda item: 1 if item.highlight else 0)
    for annotation in ordered:
        x1, y1, x2, y2 = annotation.bbox
        p1 = (max(0, int(round(x1))), max(0, int(round(y1))))
        p2 = (min(width - 1, int(round(x2))), min(height - 1, int(round(y2))))
        color = _box_color(annotation)
        thickness = 3 if annotation.highlight else 2
        cv2.rectangle(canvas, p1, p2, color, thickness, cv2.LINE_AA)
        label = annotation.label
        if not label:
            continue
        text_size = cv2.getTextSize(ascii_label(label), _FONT, _FONT_SCALE, _FONT_THICKNESS)[0]
        text_w, text_h = int(text_size[0]), int(text_size[1])
        extra_h = max(0, 4)
        # 标签放在框上方；上方空间不足时放到框内顶部
        top = p1[1] - text_h - extra_h - 4
        if top < 0:
            top = min(max(0, p1[1]), max(0, height - text_h - extra_h - 2))
        left = min(p1[0], max(0, width - text_w - 6))
        text_origin = (left + 3, top + text_h + 2)
        cv2.rectangle(
            canvas,
            (left, top),
            (min(width - 1, left + text_w + 6), min(height - 1, top + text_h + extra_h)),
            _box_bg_color(annotation),
            cv2.FILLED,
        )
        _draw_text(
            canvas,
            label,
            text_origin,
            COLOR_TEXT,
            font_path=font_path,
            logger=active_logger,
        )
    return canvas


def _scale_annotations(
    annotations: Iterable[BoxAnnotation],
    scale: float,
) -> list[BoxAnnotation]:
    if scale == 1.0:
        return list(annotations)
    scaled: list[BoxAnnotation] = []
    for item in annotations:
        x1, y1, x2, y2 = item.bbox
        scaled.append(
            BoxAnnotation(
                bbox=(x1 * scale, y1 * scale, x2 * scale, y2 * scale),
                label=item.label,
                allowed=item.allowed,
                highlight=item.highlight,
                track_id=item.track_id,
            )
        )
    return scaled


def _render_resized_jpeg(
    image_bgr: NDArray[np.uint8],
    annotations: Iterable[BoxAnnotation],
    *,
    max_width_px: int,
    jpeg_quality: int,
    font_path: str | None,
    logger: logging.Logger | None,
) -> bytes:
    image = _validate_image(image_bgr)
    if isinstance(max_width_px, bool) or not isinstance(max_width_px, int) or max_width_px <= 0:
        raise ValueError(f"max_width_px 必须为正整数，收到 {max_width_px!r}")
    items = list(annotations)
    height, width = image.shape[:2]
    resized = resize_max_width(image, max_width_px)
    scale = resized.shape[1] / width if width > 0 else 1.0
    if resized is not image:
        items = _scale_annotations(items, scale)
    annotated = render_annotated_image(
        resized, items, font_path=font_path, logger=logger
    )
    return encode_jpeg(annotated, quality=jpeg_quality)


def render_snapshot_jpeg(
    image_bgr: NDArray[np.uint8],
    annotations: Iterable[BoxAnnotation],
    *,
    max_width_px: int = 1280,
    jpeg_quality: int = 85,
    font_path: str | None = None,
    logger: logging.Logger | None = None,
) -> bytes:
    """渲染抓拍图 JPEG：按最大宽度等比缩小后标注并编码。"""
    return _render_resized_jpeg(
        image_bgr,
        annotations,
        max_width_px=max_width_px,
        jpeg_quality=jpeg_quality,
        font_path=font_path,
        logger=logger,
    )


def render_preview_jpeg(
    image_bgr: NDArray[np.uint8],
    annotations: Iterable[BoxAnnotation],
    *,
    max_width_px: int = 1280,
    jpeg_quality: int = 80,
    font_path: str | None = None,
    logger: logging.Logger | None = None,
) -> bytes:
    """渲染实时预览帧 JPEG（较低质量，供 ``FrameHub`` 发布）。"""
    return _render_resized_jpeg(
        image_bgr,
        annotations,
        max_width_px=max_width_px,
        jpeg_quality=jpeg_quality,
        font_path=font_path,
        logger=logger,
    )


__all__ = [
    "BoxAnnotation",
    "ascii_label",
    "render_annotated_image",
    "render_preview_jpeg",
    "render_snapshot_jpeg",
]
