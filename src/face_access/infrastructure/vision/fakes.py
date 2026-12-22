"""可参数化的假检测器/假特征提取器，用于单元测试与流水线集成测试。"""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from face_access.application.ports import FaceDetection


class FakeFaceDetector:
    """按批次返回预设检测结果；批次耗尽后返回 ``default``。

    ``batches`` 的每个元素是一批 ``FaceDetection``；若元素本身是异常实例
    （``BaseException``），调用 ``detect`` 时直接抛出，用于测试异常跳过逻辑。
    每次 ``detect`` 的入参图像记录到 ``calls``。
    """

    def __init__(
        self,
        batches: Iterable[Sequence[FaceDetection] | BaseException] = (),
        *,
        default: Sequence[FaceDetection] = (),
        source: str = "yolo",
    ) -> None:
        self._batches: deque[Sequence[FaceDetection] | BaseException] = deque(batches)
        self._default = list(default)
        self.source = source
        self.calls: list[Any] = []

    @property
    def remaining_batches(self) -> int:
        return len(self._batches)

    def detect(self, image: Any) -> list[FaceDetection]:
        self.calls.append(image)
        if self._batches:
            item = self._batches.popleft()
            if isinstance(item, BaseException):
                raise item
            return list(item)
        return list(self._default)


def _normalize_fake_vector(vector: Any, dim: int) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32)
    if arr.shape != (dim,):
        raise ValueError(f"假特征向量维度必须为 ({dim},)，实际 {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("假特征向量包含 NaN 或 Inf")
    norm = float(np.linalg.norm(arr.astype(np.float64)))
    if norm < 1e-12:
        raise ValueError("假特征向量模长不能为 0")
    return (arr / norm).astype(np.float32)


class FakeFaceEmbedder:
    """按顺序返回预设特征向量（自动 L2 归一化）。

    - ``vectors`` 中的元素可为长度 ``dim`` 的向量（自动归一化）或异常实例
      （调用 ``embed`` 时抛出）；
    - 队列耗尽后：若提供 ``default_vector`` 使用之；否则按对齐脸字节内容的
      sha256 确定性生成一个单位向量；
    - 每次 ``embed`` 的入参对齐脸记录到 ``calls``。
    """

    def __init__(
        self,
        vectors: Iterable[Sequence[float] | np.ndarray | BaseException] = (),
        *,
        dim: int = 512,
        version: str = "fake-embedder:000000000000",
        default_vector: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError("dim 必须为正整数")
        if not isinstance(version, str) or not version.strip():
            raise ValueError("version 不能为空")
        self._dim = dim
        self._version = version.strip()
        queue: deque[np.ndarray | BaseException] = deque()
        for item in vectors:
            if isinstance(item, BaseException):
                queue.append(item)
            else:
                queue.append(_normalize_fake_vector(item, dim))
        self._vectors = queue
        self._default = (
            None if default_vector is None else _normalize_fake_vector(default_vector, dim)
        )
        self.calls: list[Any] = []
        self._generated_cache: dict[bytes, np.ndarray] = {}

    @property
    def version(self) -> str:
        return self._version

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def remaining_vectors(self) -> int:
        return len(self._vectors)

    def _deterministic_vector(self, aligned: Any) -> np.ndarray:
        if isinstance(aligned, np.ndarray):
            seed = hashlib.sha256(aligned.tobytes()).digest()
        else:
            seed = hashlib.sha256(repr(aligned).encode("utf-8", errors="replace")).digest()
        cached = self._generated_cache.get(seed)
        if cached is not None:
            return cached.copy()
        repeats = (self._dim + 31) // 32
        raw = np.frombuffer(seed * repeats, dtype=np.uint8)[: self._dim].astype(np.float32)
        raw = raw - 127.5
        norm = float(np.linalg.norm(raw.astype(np.float64)))
        if norm < 1e-12:
            raw = np.ones((self._dim,), dtype=np.float32)
            norm = float(np.linalg.norm(raw.astype(np.float64)))
        vector = (raw / norm).astype(np.float32)
        self._generated_cache[seed] = vector
        return vector.copy()

    def embed(self, aligned: Any) -> np.ndarray:
        self.calls.append(aligned)
        if self._vectors:
            item = self._vectors.popleft()
            if isinstance(item, BaseException):
                raise item
            return item.copy()
        if self._default is not None:
            return self._default.copy()
        return self._deterministic_vector(aligned)


__all__ = [
    "FakeFaceDetector",
    "FakeFaceEmbedder",
]
