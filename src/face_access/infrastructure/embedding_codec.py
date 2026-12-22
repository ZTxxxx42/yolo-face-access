"""特征向量编码适配器（封装 ``infrastructure.db.embedding.encode_embedding``）。"""

from __future__ import annotations

from collections.abc import Sequence

from face_access.infrastructure.db.embedding import encode_embedding


class EmbeddingEncoderAdapter:
    """实现应用层 ``EmbeddingEncoder`` 端口（float32 小端 BLOB）。"""

    def encode(self, vector: Sequence[float], *, dim: int | None = None) -> bytes:
        return encode_embedding(vector, dim=dim)


__all__ = ["EmbeddingEncoderAdapter"]
