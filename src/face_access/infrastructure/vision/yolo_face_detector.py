"""YOLO 人脸检测器（DESIGN 8.2）。

实现要点与假设：
- 预处理：等比 letterbox 到 ``input_size×input_size``（灰底 114），BGR→RGB，
  ``/255``，HWC→CHW，batch=1；记录缩放比例与左/上填充用于坐标反映射。
- 输出解码：兼容 ``1×N×C`` 与 ``1×C×N``（自动转置），通道数由 manifest 布局
  决定。支持两种布局：
  - ``yolov8-face-kpt20``（20 通道）：``cx,cy,w,h,cls`` + 5×(x,y,conf)；
  - ``yolov5-face-kpt16``（16 通道）：``cx,cy,w,h,obj,cls`` + 5×(x,y)。
  假设模型输出的类别分/目标分已经是 sigmoid 后的概率（[0,1]），不再重复
  做 sigmoid。
- 分数阈值过滤后按分数降序做贪心 NMS（IoU > 阈值抑制），最多保留
  ``max_detections`` 个；边界框反映射回原图像素并裁剪到图像范围，关键点
  反映射但不裁剪。
- 关键点顺序按 manifest 的 ``keypoint_order`` 重排为 ArcFace 规范顺序
  （左眼、右眼、鼻尖、左嘴角、右嘴角，图像视角）。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from face_access.application.ports import FaceDetection
from face_access.infrastructure.vision.constants import (
    CANONICAL_KEYPOINT_ORDER,
    DETECTOR_LAYOUT_CHANNELS,
    DETECTOR_LAYOUT_HAS_OBJECTNESS,
    LETTERBOX_PAD_VALUE,
)
from face_access.infrastructure.vision.errors import ModelInferenceError
from face_access.infrastructure.vision.onnx_session import OnnxModel

# 每个布局中类别分所在通道索引、关键点起始通道与每个关键点占用通道数。
_CLASS_INDEX = {"yolov8-face-kpt20": 4, "yolov5-face-kpt16": 5}
_KEYPOINT_START = {"yolov8-face-kpt20": 5, "yolov5-face-kpt16": 6}
_KEYPOINT_STRIDE = {"yolov8-face-kpt20": 3, "yolov5-face-kpt16": 2}
_KEYPOINT_COUNT = 5
_NUM_BOX_CHANNELS = 4


@dataclass(frozen=True, slots=True)
class LetterboxInfo:
    """letterbox 变换参数，用于把模型输入坐标反映射回原图。"""

    scale_x: float
    scale_y: float
    pad_left: int
    pad_top: int
    orig_width: int
    orig_height: int
    input_size: int

    def map_point(self, x: float, y: float) -> tuple[float, float]:
        """反映射单个点（不裁剪；用于关键点）。"""
        return (
            (float(x) - self.pad_left) / self.scale_x,
            (float(y) - self.pad_top) / self.scale_y,
        )

    def map_box(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
    ) -> tuple[float, float, float, float]:
        """反映射边界框并裁剪到原图范围。"""
        ox1, oy1 = self.map_point(x1, y1)
        ox2, oy2 = self.map_point(x2, y2)
        left = min(max(ox1, 0.0), float(self.orig_width))
        right = min(max(ox2, 0.0), float(self.orig_width))
        top = min(max(oy1, 0.0), float(self.orig_height))
        bottom = min(max(oy2, 0.0), float(self.orig_height))
        return left, top, right, bottom


def _validate_image(image: Any, *, context: str) -> tuple[int, int]:
    if not isinstance(image, np.ndarray):
        raise ModelInferenceError(f"{context}：输入图像必须是 numpy ndarray")
    if image.dtype != np.uint8:
        raise ModelInferenceError(f"{context}：输入图像 dtype 必须为 uint8（实际 {image.dtype}）")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ModelInferenceError(
            f"{context}：输入图像必须为 H×W×3 三通道 BGR（实际形状 {image.shape}）"
        )
    height, width = int(image.shape[0]), int(image.shape[1])
    if height <= 0 or width <= 0:
        raise ModelInferenceError(f"{context}：输入图像尺寸不能为 0（实际 {width}×{height}）")
    return height, width


def letterbox(
    image: np.ndarray,
    input_size: int,
    pad_value: int = LETTERBOX_PAD_VALUE,
) -> tuple[np.ndarray, LetterboxInfo]:
    """等比缩放并居中 padding 到 ``input_size×input_size``（灰底 114）。"""
    if input_size <= 0:
        raise ValueError("input_size 必须为正整数")
    if not 0 <= pad_value <= 255:
        raise ValueError("pad_value 必须在 0..255 之间")
    height, width = _validate_image(image, context="letterbox")
    scale = min(input_size / width, input_size / height)
    new_w = max(1, min(input_size, int(round(width * scale))))
    new_h = max(1, min(input_size, int(round(height * scale))))
    if (new_w, new_h) == (width, height):
        resized = image
    else:
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((input_size, input_size, 3), pad_value, dtype=np.uint8)
    pad_left = (input_size - new_w) // 2
    pad_top = (input_size - new_h) // 2
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized
    info = LetterboxInfo(
        scale_x=new_w / width,
        scale_y=new_h / height,
        pad_left=pad_left,
        pad_top=pad_top,
        orig_width=width,
        orig_height=height,
        input_size=input_size,
    )
    return canvas, info


def preprocess_detector(
    image: np.ndarray,
    input_size: int,
    *,
    pad_value: int = LETTERBOX_PAD_VALUE,
    color: str = "RGB",
) -> tuple[np.ndarray, LetterboxInfo]:
    """检测器预处理，返回 ``(float32 (1,3,S,S), LetterboxInfo)``。"""
    if color != "RGB":
        raise ValueError(f"不支持的检测器输入颜色约定：{color!r}（仅支持 RGB）")
    canvas, info = letterbox(image, input_size, pad_value)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))
    blob = np.ascontiguousarray(tensor[np.newaxis, ...], dtype=np.float32)
    return blob, info


def nms_indices(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """贪心 NMS，返回保留框索引（按分数降序，int64）。"""
    boxes_arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    count = boxes_arr.shape[0]
    if count == 0 or scores_arr.shape[0] != count:
        return np.zeros((0,), dtype=np.int64)
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold 必须在 0..1 之间")
    x1 = boxes_arr[:, 0]
    y1 = boxes_arr[:, 1]
    x2 = boxes_arr[:, 2]
    y2 = boxes_arr[:, 3]
    areas = np.maximum(x2 - x1, 0.0) * np.maximum(y2 - y1, 0.0)
    order = np.argsort(-scores_arr, kind="stable")
    keep: list[int] = []
    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[current], x1[rest])
        yy1 = np.maximum(y1[current], y1[rest])
        xx2 = np.minimum(x2[current], x2[rest])
        yy2 = np.minimum(y2[current], y2[rest])
        inter = np.maximum(xx2 - xx1, 0.0) * np.maximum(yy2 - yy1, 0.0)
        union = areas[current] + areas[rest] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            iou_vals = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou_vals <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def parse_output(raw: Any, layout: str) -> np.ndarray:
    """把原始输出统一为 ``(N, C)`` float32 数组，兼容 ``1×N×C`` 与 ``1×C×N``。"""
    channels = DETECTOR_LAYOUT_CHANNELS.get(layout)
    if channels is None:
        raise ModelInferenceError(f"不支持的检测输出布局：{layout!r}")
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ModelInferenceError(f"检测输出 batch 维必须为 1（实际形状 {arr.shape}）")
        arr = arr[0]
    if arr.ndim != 2:
        raise ModelInferenceError(f"检测输出形状非法：期望 2 或 3 维，实际 {arr.shape}")
    if arr.shape[0] == channels:
        arr = arr.T
    elif arr.shape[1] != channels:
        raise ModelInferenceError(
            f"检测输出通道数与布局 {layout} 不一致：期望 {channels}，实际形状 {arr.shape}"
        )
    return np.ascontiguousarray(arr, dtype=np.float32)


def _validate_keypoint_order(keypoint_order: Sequence[str]) -> tuple[str, ...]:
    order = tuple(keypoint_order)
    if len(order) != _KEYPOINT_COUNT or set(order) != set(CANONICAL_KEYPOINT_ORDER):
        raise ModelInferenceError(
            f"关键点顺序非法：需要 {list(CANONICAL_KEYPOINT_ORDER)} 的排列，实际 {list(order)}"
        )
    return order


def decode_detections(
    raw: Any,
    info: LetterboxInfo,
    *,
    conf_threshold: float,
    nms_iou: float,
    max_detections: int,
    layout: str,
    keypoint_order: Sequence[str] = CANONICAL_KEYPOINT_ORDER,
    source: str = "yolo",
) -> list[FaceDetection]:
    """解码检测输出为原图坐标系下的 :class:`FaceDetection` 列表。"""
    if str(layout) not in DETECTOR_LAYOUT_CHANNELS:
        raise ModelInferenceError(f"不支持的检测输出布局：{layout!r}")
    if max_detections < 0:
        raise ValueError("max_detections 不能为负数")
    order = _validate_keypoint_order(keypoint_order)
    raw_index_by_name = {name: idx for idx, name in enumerate(order)}
    canonical_indices = [raw_index_by_name[name] for name in CANONICAL_KEYPOINT_ORDER]

    rows = parse_output(raw, str(layout))
    if rows.shape[0] == 0 or max_detections == 0:
        return []
    has_objectness = DETECTOR_LAYOUT_HAS_OBJECTNESS[str(layout)]
    class_index = _CLASS_INDEX[str(layout)]
    keypoint_start = _KEYPOINT_START[str(layout)]
    keypoint_stride = _KEYPOINT_STRIDE[str(layout)]

    boxes_input = rows[:, 0:4].astype(np.float64)
    class_scores = rows[:, class_index].astype(np.float64)
    if has_objectness:
        objectness = rows[:, 4].astype(np.float64)
        scores = objectness * class_scores
    else:
        scores = class_scores

    finite_box = np.all(np.isfinite(boxes_input), axis=1)
    finite_score = np.isfinite(scores)
    bw = boxes_input[:, 2]
    bh = boxes_input[:, 3]
    valid = finite_box & finite_score & (bw > 0.0) & (bh > 0.0) & (scores >= conf_threshold)
    if not np.any(valid):
        return []

    valid_rows = rows[valid]
    valid_scores = scores[valid]
    valid_boxes_input = boxes_input[valid]

    half_w = valid_boxes_input[:, 2] / 2.0
    half_h = valid_boxes_input[:, 3] / 2.0
    in_x1 = valid_boxes_input[:, 0] - half_w
    in_y1 = valid_boxes_input[:, 1] - half_h
    in_x2 = valid_boxes_input[:, 0] + half_w
    in_y2 = valid_boxes_input[:, 1] + half_h
    orig_x1 = (in_x1 - info.pad_left) / info.scale_x
    orig_y1 = (in_y1 - info.pad_top) / info.scale_y
    orig_x2 = (in_x2 - info.pad_left) / info.scale_x
    orig_y2 = (in_y2 - info.pad_top) / info.scale_y
    max_x = float(info.orig_width)
    max_y = float(info.orig_height)
    clipped_x1 = np.clip(orig_x1, 0.0, max_x)
    clipped_y1 = np.clip(orig_y1, 0.0, max_y)
    clipped_x2 = np.clip(orig_x2, 0.0, max_x)
    clipped_y2 = np.clip(orig_y2, 0.0, max_y)
    keep_degenerate = (clipped_x2 > clipped_x1) & (clipped_y2 > clipped_y1)
    if not np.any(keep_degenerate):
        return []
    boxes = np.stack([clipped_x1, clipped_y1, clipped_x2, clipped_y2], axis=1)[keep_degenerate]
    scores_kept = valid_scores[keep_degenerate]
    rows_kept = valid_rows[keep_degenerate]

    kpt_channels = valid_rows.shape[1]
    kpt_end = keypoint_start + keypoint_stride * _KEYPOINT_COUNT
    if kpt_end > kpt_channels:
        raise ModelInferenceError(
            f"检测输出通道数不足以容纳关键点：布局 {layout} 需要至少 {kpt_end} 通道"
        )
    kpt_raw = rows_kept[:, keypoint_start:kpt_end]
    kpt_raw = kpt_raw.reshape(-1, _KEYPOINT_COUNT, keypoint_stride)[:, :, :2]
    kpt_raw = kpt_raw[:, canonical_indices, :].astype(np.float64)
    kpt_x = (kpt_raw[:, :, 0] - info.pad_left) / info.scale_x
    kpt_y = (kpt_raw[:, :, 1] - info.pad_top) / info.scale_y
    kpt_finite = np.all(np.isfinite(kpt_x), axis=1) & np.all(np.isfinite(kpt_y), axis=1)

    kept_indices = nms_indices(boxes, scores_kept, nms_iou)
    detections: list[FaceDetection] = []
    for index in kept_indices:
        idx = int(index)
        if len(detections) >= max_detections:
            break
        landmarks: tuple[tuple[float, float], ...] | None
        if bool(kpt_finite[idx]):
            landmarks = tuple(
                (float(kpt_x[idx, kpt]), float(kpt_y[idx, kpt]))
                for kpt in range(_KEYPOINT_COUNT)
            )
        else:
            landmarks = None
        x1, y1, x2, y2 = (float(value) for value in boxes[idx])
        detections.append(
            FaceDetection(
                bbox=(x1, y1, x2, y2),
                score=float(scores_kept[idx]),
                landmarks=landmarks,
                source=source,
            )
        )
    return detections


class YoloFaceDetector:
    """ONNX Runtime YOLO 人脸检测器，实现 ``FaceDetector`` 协议。"""

    def __init__(
        self,
        model: OnnxModel,
        *,
        input_size: int = 640,
        conf_threshold: float = 0.5,
        nms_iou: float = 0.45,
        max_detections: int = 20,
        layout: str = "yolov8-face-kpt20",
        keypoint_order: Sequence[str] = CANONICAL_KEYPOINT_ORDER,
        pad_value: int = LETTERBOX_PAD_VALUE,
        color: str = "RGB",
        source: str = "yolo",
        input_name: str | None = None,
        output_index: int = 0,
        logger: logging.Logger | None = None,
    ) -> None:
        if input_size <= 0:
            raise ValueError("input_size 必须为正整数")
        if not 0.0 <= conf_threshold <= 1.0:
            raise ValueError("conf_threshold 必须在 0..1 之间")
        if not 0.0 <= nms_iou <= 1.0:
            raise ValueError("nms_iou 必须在 0..1 之间")
        if max_detections < 1:
            raise ValueError("max_detections 必须为正整数")
        if str(layout) not in DETECTOR_LAYOUT_CHANNELS:
            raise ValueError(f"不支持的检测输出布局：{layout!r}")
        if color != "RGB":
            raise ValueError(f"不支持的检测器输入颜色约定：{color!r}")
        self._model = model
        self._input_size = int(input_size)
        self._conf_threshold = float(conf_threshold)
        self._nms_iou = float(nms_iou)
        self._max_detections = int(max_detections)
        self._layout = str(layout)
        self._keypoint_order = _validate_keypoint_order(keypoint_order)
        self._pad_value = int(pad_value)
        self._color = color
        self._source = source
        if input_name is not None:
            self._input_name: str | None = input_name
        elif model.input_names:
            self._input_name = model.input_names[0]
        else:
            self._input_name = None
        self._output_index = int(output_index)
        self._logger = logger

    @property
    def input_size(self) -> int:
        return self._input_size

    @property
    def providers(self) -> tuple[str, ...]:
        return self._model.providers

    @property
    def model(self) -> OnnxModel:
        return self._model

    def detect(self, image: Any) -> list[FaceDetection]:
        _validate_image(image, context="YOLO 人脸检测")
        if self._input_name is None:
            raise ModelInferenceError("检测会话缺少输入名，无法执行推理")
        blob, info = preprocess_detector(
            image,
            self._input_size,
            pad_value=self._pad_value,
            color=self._color,
        )
        outputs = self._model.run({self._input_name: blob})
        if self._output_index < 0 or self._output_index >= len(outputs):
            raise ModelInferenceError(
                f"检测模型输出数量不足：期望索引 {self._output_index}，实际 {len(outputs)} 个"
            )
        return decode_detections(
            outputs[self._output_index],
            info,
            conf_threshold=self._conf_threshold,
            nms_iou=self._nms_iou,
            max_detections=self._max_detections,
            layout=self._layout,
            keypoint_order=self._keypoint_order,
            source=self._source,
        )

    def warmup(self, *, repeats: int = 3) -> None:
        """零输入预热推理（DESIGN 9.4）。"""
        if repeats < 0:
            raise ValueError("repeats 不能为负数")
        if self._input_name is None:
            raise ModelInferenceError("检测会话缺少输入名，无法预热")
        blob = np.zeros((1, 3, self._input_size, self._input_size), dtype=np.float32)
        for _ in range(repeats):
            self._model.run({self._input_name: blob})


__all__ = [
    "LetterboxInfo",
    "YoloFaceDetector",
    "decode_detections",
    "letterbox",
    "nms_indices",
    "parse_output",
    "preprocess_detector",
]
