"""特征向量 BLOB 编解码测试（DESIGN 4.2）。"""

from __future__ import annotations

import numpy as np
import pytest

from face_access.infrastructure.db.embedding import (
    EMBEDDING_DTYPE,
    decode_embedding,
    encode_embedding,
    validate_embedding_bytes,
    validate_embedding_dim,
)


def test_dtype_is_little_endian_float32() -> None:
    assert np.dtype("<f4") == EMBEDDING_DTYPE
    assert EMBEDDING_DTYPE.itemsize == 4


def test_encode_decode_round_trip() -> None:
    original = np.array([0.25, -0.5, 1.0, 0.125], dtype=np.float32)
    blob = encode_embedding(original)
    assert isinstance(blob, bytes)
    assert len(blob) == 4 * 4
    # 小端字节序验证：0.25f = 0x3e800000 -> 00 00 80 3e
    assert blob[:4] == b"\x00\x00\x80\x3e"
    decoded = decode_embedding(blob, 4)
    assert decoded.dtype == np.float32
    assert np.array_equal(decoded, original)


def test_encode_accepts_list_and_float64() -> None:
    blob = encode_embedding([1.0, 2.0, 3.0], dim=3)
    decoded = decode_embedding(blob, 3)
    assert np.allclose(decoded, np.array([1.0, 2.0, 3.0], dtype=np.float32))


def test_encode_validation() -> None:
    with pytest.raises(ValueError):
        encode_embedding([])
    with pytest.raises(ValueError):
        encode_embedding(np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        encode_embedding([1.0, 2.0], dim=3)
    with pytest.raises(ValueError):
        encode_embedding([1.0, 2.0], dim=0)
    with pytest.raises(ValueError):
        encode_embedding([1.0], dim=True)


def test_decode_validation() -> None:
    with pytest.raises(ValueError):
        decode_embedding(b"\x00" * 15, 4)
    with pytest.raises(ValueError):
        decode_embedding(b"\x00" * 16, 0)
    with pytest.raises(TypeError):
        decode_embedding("not-bytes", 4)  # type: ignore[arg-type]


def test_validate_embedding_helpers() -> None:
    validate_embedding_dim(512)
    validate_embedding_bytes(b"\x00" * 2048, 512)
    for bad_dim in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            validate_embedding_dim(bad_dim)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        validate_embedding_bytes(b"\x00" * 7, 2)


def test_decode_does_not_alias_input() -> None:
    blob = bytearray(encode_embedding([1.0, 2.0]))
    decoded = decode_embedding(blob, 2)
    blob[0:4] = b"\x00\x00\x00\x00"
    assert decoded[0] == pytest.approx(1.0)
