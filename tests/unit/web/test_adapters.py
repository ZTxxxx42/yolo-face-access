"""Web 依赖的基础设施适配器单元测试（图片校验、特征编码、系统时钟）。"""

from __future__ import annotations

from datetime import UTC, datetime

import cv2
import numpy as np
import pytest

from face_access.application.services.errors import (
    InvalidImageError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)
from face_access.infrastructure.clock import SystemClock
from face_access.infrastructure.db.embedding import decode_embedding, encode_embedding
from face_access.infrastructure.embedding_codec import EmbeddingEncoderAdapter
from face_access.infrastructure.image_validation import ImageValidatorAdapter


def _encode_image(extension: str, width: int = 64, height: int = 48) -> bytes:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = (10, 20, 30)
    ok, buffer = cv2.imencode(extension, image)
    assert ok
    return bytes(buffer.tobytes())


@pytest.mark.parametrize("extension", [".jpg", ".png"])
def test_image_validator_accepts_decodable_image(extension: str) -> None:
    ImageValidatorAdapter().validate(_encode_image(extension))


def test_image_validator_rejects_empty_bytes() -> None:
    with pytest.raises(InvalidImageError) as exc_info:
        ImageValidatorAdapter().validate(b"")
    assert exc_info.value.message == "上传文件为空"
    assert exc_info.value.code == "invalid_image"


def test_image_validator_rejects_unknown_format() -> None:
    with pytest.raises(UnsupportedMediaTypeError) as exc_info:
        ImageValidatorAdapter().validate(b"plain text, not an image")
    assert exc_info.value.code == "unsupported_media_type"


def test_image_validator_enforces_max_pixels() -> None:
    data = _encode_image(".png", width=64, height=48)
    with pytest.raises(PayloadTooLargeError) as exc_info:
        ImageValidatorAdapter(max_pixels=100).validate(data)
    assert exc_info.value.code == "image_too_large"
    assert exc_info.value.details == {"max_pixels": 100}


def test_image_validator_rejects_corrupted_jpeg_magic() -> None:
    data = b"\xff\xd8\xff\xe0" + b"\x00" * 32
    with pytest.raises(InvalidImageError) as exc_info:
        ImageValidatorAdapter().validate(data)
    assert exc_info.value.message == "图片无法解码"


def test_embedding_encoder_encodes_little_endian_float32() -> None:
    adapter = EmbeddingEncoderAdapter()
    vector = [0.5, -1.0, 0.25]
    data = adapter.encode(vector)
    assert len(data) == 12
    decoded = decode_embedding(data, 3)
    assert decoded.tolist() == pytest.approx([0.5, -1.0, 0.25])
    assert data == encode_embedding(vector)
    assert len(adapter.encode(vector, dim=3)) == 12


def test_embedding_encoder_rejects_dim_mismatch() -> None:
    adapter = EmbeddingEncoderAdapter()
    with pytest.raises(ValueError):
        adapter.encode([0.1, 0.2], dim=3)


def test_system_clock_returns_aware_utc_now() -> None:
    before = datetime.now(UTC)
    now = SystemClock().now()
    after = datetime.now(UTC)
    assert now.tzinfo is UTC
    assert before <= now <= after
