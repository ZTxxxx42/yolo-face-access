"""视觉推理共享常量（DESIGN 8.2 / 8.3 / 8.4）。

这些值是领域约定，不作为可调阈值暴露；可调阈值（conf/iou/质量门槛等）来自
``config.yaml``，模型规格来自 ``models/manifest.json``。
"""

from __future__ import annotations

#: ArcFace 标准对齐输出边长（像素）
ALIGNED_FACE_SIZE = 112

#: 五点关键点规范顺序：图像视角左眼、右眼、鼻尖、左嘴角、右嘴角
CANONICAL_KEYPOINT_ORDER: tuple[str, ...] = (
    "left_eye",
    "right_eye",
    "nose",
    "left_mouth",
    "right_mouth",
)

#: ArcFace 112×112 标准五点参考坐标（DESIGN 8.3 表）
ARCFACE_REFERENCE_LANDMARKS: tuple[tuple[float, float], ...] = (
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
)

#: 支持的检测输出通道布局 → 总通道数
#: - yolov8-face-kpt20: 4 框 + 1 类分 + 15 关键点（无 objectness）
#: - yolov5-face-kpt16: 4 框 + 1 objectness + 1 类分 + 10 关键点
DETECTOR_LAYOUT_CHANNELS: dict[str, int] = {
    "yolov8-face-kpt20": 20,
    "yolov5-face-kpt16": 16,
}

#: 含 objectness 的布局（分数 = objectness × 类别分数）
DETECTOR_LAYOUT_HAS_OBJECTNESS: dict[str, bool] = {
    "yolov8-face-kpt20": False,
    "yolov5-face-kpt16": True,
}

#: 支持的 ArcFace 输入归一化方式
SUPPORTED_NORMALIZATIONS: frozenset[str] = frozenset({"minus127.5_div127.5"})

#: 支持的预处理约定标识
SUPPORTED_PREPROCESS_REFS: frozenset[str] = frozenset({"arcface-112"})

#: 检测 letterbox 默认灰边填充值
LETTERBOX_PAD_VALUE = 114
