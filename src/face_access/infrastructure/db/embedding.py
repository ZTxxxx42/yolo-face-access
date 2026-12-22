"""人脸特征向量 BLOB 编解码辅助（float32 小端，长度 = ``dim * 4`` 字节）。

DESIGN 4.2：``face_template.embedding`` 存 float32 小端 BLOB，L2 归一化，长度 = dim × 4。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

#: 特征向量 dtype（显式小端 float32）
EMBEDDING_DTYPE = np.dtype("<f4")


def validate_embedding_dim(dim: int) -> None:
    """校验维度为正整数。"""
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
        raise ValueError(f"embedding_dim 必须为正整数，实际为 {dim!r}")


def validate_embedding_bytes(data: bytes, dim: int) -> None:
    """校验字节串长度恰好等于 ``dim * 4``。"""
    validate_embedding_dim(dim)
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("embedding 必须是 bytes")
    expected = dim * 4
    if len(data) != expected:
        raise ValueError(
            f"embedding 字节长度不匹配：期望 {expected}（dim={dim} × 4），实际 {len(data)}"
        )


def encode_embedding(vector: ArrayLike, *, dim: int | None = None) -> bytes:
    """把一维特征向量编码为 float32 小端字节串。

    - ``vector`` 必须是一维序列或一维 NumPy 数组；
    - ``dim`` 为 None 时取向量长度；否则必须与向量长度一致；
    - 编码使用显式 ``<f4``（小端 float32），解码端用 :func:`decode_embedding`。
    """
    array = np.asarray(vector, dtype=np.float32)
    if array.ndim != 1:
        raise ValueError(f"特征向量必须是一维，实际维度 {array.ndim}")
    actual_dim = int(array.shape[0])
    if dim is not None:
        validate_embedding_dim(dim)
        if actual_dim != dim:
            raise ValueError(f"特征向量长度 {actual_dim} 与 embedding_dim={dim} 不一致")
    if actual_dim == 0:
        raise ValueError("特征向量不能为空")
    return array.astype(EMBEDDING_DTYPE, copy=False).tobytes()


def decode_embedding(data: bytes, dim: int) -> NDArray[np.float32]:
    """把 BLOB 解码为 ``float32`` 一维数组；长度与 ``dim * 4`` 不符抛 ``ValueError``。"""
    validate_embedding_bytes(data, dim)
    array = np.frombuffer(data, dtype=EMBEDDING_DTYPE)
    return array.astype(np.float32, copy=True)


__all__ = [
    "EMBEDDING_DTYPE",
    "decode_embedding",
    "encode_embedding",
    "validate_embedding_bytes",
    "validate_embedding_dim",
]
