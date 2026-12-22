"""视觉推理基础设施异常（中文消息，启动期快速失败）。"""

from __future__ import annotations


class VisionError(Exception):
    """视觉推理基础设施异常基类。"""


class ModelLoadError(VisionError):
    """ONNX Runtime 会话创建失败（EP 全部不可用、模型文件无效等）。"""


class ModelManifestError(VisionError):
    """模型清单缺失、格式错误或文件校验失败。"""


class ModelInferenceError(VisionError):
    """模型推理或输出解码失败。"""


class EmbeddingError(VisionError):
    """特征提取失败（维度不符、非有限值、模长过小等）。"""


__all__ = [
    "EmbeddingError",
    "ModelInferenceError",
    "ModelLoadError",
    "ModelManifestError",
    "VisionError",
]
