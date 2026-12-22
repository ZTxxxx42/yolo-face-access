"""应用服务依赖的外部能力端口（Protocol）。

这些端口由 ``infrastructure`` 层提供实现、在组装根（``web``）注入，应用层不依赖具体框架：

- :class:`PasswordHasher`：口令哈希/校验（Argon2id 实现位于 infrastructure）；
- :class:`InferenceClient`：推理服务内部 HTTP API 客户端；
- :class:`ImageValidator`：上传图片的格式/像素/解码校验；
- :class:`EmbeddingEncoder`：特征向量编码为 float32 小端字节串；
- :class:`SnapshotMaintenance`：抓拍图文件引用查询与路径清理（保留期任务使用）。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class PasswordHasher(Protocol):
    """口令哈希端口（实现：Argon2id）。"""

    def hash(self, password: str) -> str:
        """计算口令哈希（每次随机盐）。"""
        ...

    def verify(self, password_hash: str, password: str) -> bool:
        """校对口令与哈希是否匹配；哈希格式非法时返回 False 而不是抛异常。"""
        ...


@dataclass(frozen=True, slots=True)
class FaceExtraction:
    """推理服务 ``/internal/faces/extract`` 或 ``/internal/faces/capture`` 的解析结果。"""

    face_count: int
    reason: str | None = None
    det_score: float | None = None
    blur_score: float | None = None
    face_size_px: float | None = None
    face_ratio: float | None = None
    aligned_jpeg: bytes | None = None
    embedding: tuple[float, ...] | None = None
    embedding_dim: int | None = None
    embedder_version: str | None = None


@runtime_checkable
class InferenceClient(Protocol):
    """推理服务内部 API 客户端端口（实现：``infrastructure.inference_client``）。"""

    def health(self) -> dict[str, Any]:
        """``GET /internal/health``；不可达抛 ``InferenceUnavailableError``。"""
        ...

    def extract_face(
        self,
        image_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> FaceExtraction:
        """``POST /internal/faces/extract``（multipart ``file``）。

        不可达抛 ``InferenceUnavailableError``；图片被拒抛 ``InvalidImageError`` /
        ``PayloadTooLargeError``。
        """
        ...

    def capture_face(self) -> FaceExtraction:
        """``POST /internal/faces/capture``；无新鲜帧抛 ``CameraUnavailableError``。"""
        ...

    def reload_gallery(self) -> dict[str, Any]:
        """``POST /internal/gallery/reload``；失败抛 ``InferenceUnavailableError``。"""
        ...

    def get_preview_frame(self, *, annotated: bool = True) -> bytes:
        """``GET /internal/preview/frame``；无帧抛 ``CameraUnavailableError``。"""
        ...

    def open_preview_stream(self, *, annotated: bool = True) -> AsyncIterator[bytes]:
        """``GET /internal/preview.mjpg`` 的字节流异步迭代器。"""
        ...


@runtime_checkable
class ImageValidator(Protocol):
    """上传图片校验端口。

    按内容魔数识别格式（非 JPEG/PNG/WebP 抛 ``UnsupportedMediaTypeError``）、
    在解码前检查像素上限（超限抛 ``PayloadTooLargeError(code="image_too_large")``）、
    完整解码校验（失败抛 ``InvalidImageError``）。
    """

    def validate(self, data: bytes) -> None: ...


@runtime_checkable
class EmbeddingEncoder(Protocol):
    """特征向量编码端口（float32 小端）。"""

    def encode(self, vector: Sequence[float], *, dim: int | None = None) -> bytes: ...


@runtime_checkable
class SnapshotMaintenance(Protocol):
    """抓拍图引用的维护端口。"""

    def referenced_snapshot_paths(self) -> set[str]:
        """返回数据库中仍被引用的全部非空 ``snapshot_path`` 集合。"""
        ...

    def clear_snapshot_paths(self, event_ids: Sequence[str]) -> int:
        """把给定事件中 ``snapshot_status='expired'`` 的行的 ``snapshot_path`` 置 NULL。"""
        ...


__all__ = [
    "EmbeddingEncoder",
    "FaceExtraction",
    "ImageValidator",
    "InferenceClient",
    "PasswordHasher",
    "SnapshotMaintenance",
]
