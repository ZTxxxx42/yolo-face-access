"""ArcFace 特征提取器（DESIGN 8.3）。

- 输入：112×112×3 uint8 BGR 对齐脸（:func:`align_face` 输出）；
- 预处理：BGR→RGB，``(x - 127.5) / 127.5``，HWC→CHW，batch=1，float32；
- 推理：输出 ``(1, D)`` 展平为长度 ``D``（须等于 manifest 的 embedding_dim）；
- 后处理：一律做 L2 归一化，输出 ``(D,)`` float32 单位向量；模长过小或含
  NaN/Inf 抛 :class:`EmbeddingError`；
- 版本标识：``embedder_version = "{manifest.id}:{sha256前12位}"``，由加载器
  通过 ``version`` 传入。
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

from face_access.infrastructure.vision.constants import (
    ALIGNED_FACE_SIZE,
    SUPPORTED_NORMALIZATIONS,
)
from face_access.infrastructure.vision.errors import EmbeddingError
from face_access.infrastructure.vision.onnx_session import OnnxModel

_MIN_NORM = 1e-12


def preprocess_arcface(
    aligned_bgr: Any,
    input_size: int = ALIGNED_FACE_SIZE,
    *,
    color: str = "RGB",
    normalize: str = "minus127.5_div127.5",
) -> np.ndarray:
    """ArcFace 预处理，返回 ``(1, 3, input_size, input_size)`` float32。"""
    if input_size <= 0:
        raise ValueError("input_size 必须为正整数")
    if color != "RGB":
        raise ValueError(f"不支持的 embedder 输入颜色约定：{color!r}（仅支持 RGB）")
    if normalize not in SUPPORTED_NORMALIZATIONS:
        raise ValueError(
            f"不支持的归一化约定：{normalize!r}；支持：{sorted(SUPPORTED_NORMALIZATIONS)}"
        )
    if not isinstance(aligned_bgr, np.ndarray):
        raise ValueError("对齐脸必须为 numpy ndarray")
    if aligned_bgr.dtype != np.uint8:
        raise ValueError(f"对齐脸 dtype 必须为 uint8（实际 {aligned_bgr.dtype}）")
    expected_shape = (input_size, input_size, 3)
    if aligned_bgr.shape != expected_shape:
        raise ValueError(f"对齐脸形状必须为 {expected_shape}（实际 {aligned_bgr.shape}）")
    rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
    tensor = (rgb.astype(np.float32) - 127.5) / 127.5
    tensor = np.transpose(tensor, (2, 0, 1))
    return np.ascontiguousarray(tensor[np.newaxis, ...], dtype=np.float32)


def l2_normalize(vector: Any) -> np.ndarray:
    """对一维特征向量做 L2 归一化；非法/零向量抛 :class:`EmbeddingError`。"""
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise EmbeddingError(f"特征向量必须是一维非空数组（实际形状 {arr.shape}）")
    if not np.all(np.isfinite(arr)):
        raise EmbeddingError("特征向量包含 NaN 或 Inf，拒绝入库/比对")
    norm = float(np.linalg.norm(arr.astype(np.float64)))
    if not np.isfinite(norm) or norm < _MIN_NORM:
        raise EmbeddingError(f"特征向量模长过小（{norm:.3e}），无法归一化")
    return (arr / norm).astype(np.float32)


class ArcFaceEmbedder:
    """ONNX Runtime ArcFace 特征提取器，实现 ``FaceEmbedder`` 协议。"""

    def __init__(
        self,
        model: OnnxModel,
        *,
        version: str,
        dim: int,
        input_size: int = ALIGNED_FACE_SIZE,
        color: str = "RGB",
        normalize: str = "minus127.5_div127.5",
        l2_normalized: bool = False,
        input_name: str | None = None,
        output_index: int = 0,
        logger: logging.Logger | None = None,
    ) -> None:
        if not isinstance(version, str) or not version.strip():
            raise ValueError("embedder version 不能为空")
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError("embedder dim 必须为正整数")
        if input_size <= 0:
            raise ValueError("input_size 必须为正整数")
        if color != "RGB":
            raise ValueError(f"不支持的 embedder 输入颜色约定：{color!r}")
        if normalize not in SUPPORTED_NORMALIZATIONS:
            raise ValueError(f"不支持的归一化约定：{normalize!r}")
        self._model = model
        self._version = version.strip()
        self._dim = int(dim)
        self._input_size = int(input_size)
        self._color = color
        self._normalize = normalize
        self._l2_normalized = bool(l2_normalized)
        if input_name is not None:
            self._input_name: str | None = input_name
        elif model.input_names:
            self._input_name = model.input_names[0]
        else:
            self._input_name = None
        self._output_index = int(output_index)
        self._logger = logger

    @property
    def version(self) -> str:
        return self._version

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def input_size(self) -> int:
        return self._input_size

    @property
    def providers(self) -> tuple[str, ...]:
        return self._model.providers

    @property
    def l2_normalized(self) -> bool:
        return self._l2_normalized

    @property
    def model(self) -> OnnxModel:
        return self._model

    def embed(self, aligned: Any) -> np.ndarray:
        """提取 ``(dim,)`` float32 L2 归一化特征向量。"""
        if self._input_name is None:
            raise EmbeddingError("特征提取会话缺少输入名，无法执行推理")
        blob = preprocess_arcface(
            aligned,
            self._input_size,
            color=self._color,
            normalize=self._normalize,
        )
        outputs = self._model.run({self._input_name: blob})
        if self._output_index < 0 or self._output_index >= len(outputs):
            raise EmbeddingError(
                f"特征提取模型输出数量不足：期望索引 {self._output_index}，实际 {len(outputs)} 个"
            )
        raw = np.asarray(outputs[self._output_index])
        if raw.size != self._dim:
            raise EmbeddingError(
                f"特征输出维度与 manifest 不一致：期望 {self._dim}，实际形状 {raw.shape}"
            )
        flat = raw.reshape(-1).astype(np.float32, copy=False)
        if not np.all(np.isfinite(flat)):
            raise EmbeddingError("特征输出包含 NaN 或 Inf")
        # 无论模型是否已归一化，这里统一再做一次 L2 归一化作为防御。
        return l2_normalize(flat)

    def warmup(self, *, repeats: int = 3) -> None:
        """零输入预热推理（DESIGN 9.4）。"""
        if repeats < 0:
            raise ValueError("repeats 不能为负数")
        if self._input_name is None:
            raise EmbeddingError("特征提取会话缺少输入名，无法预热")
        blob = np.zeros((1, 3, self._input_size, self._input_size), dtype=np.float32)
        for _ in range(repeats):
            self._model.run({self._input_name: blob})


__all__ = [
    "ArcFaceEmbedder",
    "l2_normalize",
    "preprocess_arcface",
]
