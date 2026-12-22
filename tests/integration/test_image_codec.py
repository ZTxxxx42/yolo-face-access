"""图片编解码测试（格式白名单、像素上限、JPEG 编码、缩放、拉普拉斯方差）。"""

from __future__ import annotations

import struct

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from face_access.infrastructure.media.image_codec import (
    DEFAULT_MAX_PIXELS,
    ImageCodecError,
    ImageDecodeError,
    ImageTooLargeError,
    UnsupportedImageFormatError,
    decode_image,
    detect_image_format,
    encode_jpeg,
    get_image_dimensions,
    laplacian_variance,
    resize_max_width,
)


def _color_image(width: int = 16, height: int = 12) -> NDArray[np.uint8]:
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def _encode_png(image: NDArray[np.uint8], channels: int = 3) -> bytes:
    ok, buf = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 0])
    assert ok
    return bytes(buf.tobytes())


def _encode_webp(image: NDArray[np.uint8], lossless: bool = True) -> bytes:
    params = [cv2.IMWRITE_WEBP_QUALITY, 101 if lossless else 80]
    ok, buf = cv2.imencode(".webp", image, params)
    if not ok:
        pytest.skip("当前 OpenCV 构建不支持 WebP 编码")
    return bytes(buf.tobytes())


# ---------------------------------------------------------------------------
# 格式识别
# ---------------------------------------------------------------------------
def test_detect_image_format() -> None:
    jpeg = encode_jpeg(_color_image())
    png = _encode_png(_color_image())
    webp = _encode_webp(_color_image())
    assert detect_image_format(jpeg) == "jpeg"
    assert detect_image_format(png) == "png"
    assert detect_image_format(webp) == "webp"
    assert detect_image_format(bytearray(png)) == "png"
    assert detect_image_format(memoryview(jpeg)) == "jpeg"
    assert detect_image_format(b"GIF89a" + b"\x00" * 20) is None
    assert detect_image_format(b"\xff\xd8") is None
    assert detect_image_format(b"RIFF1234WAVE") is None
    assert detect_image_format(b"") is None
    assert detect_image_format("not-bytes") is None  # type: ignore[arg-type]


def test_get_image_dimensions_from_real_images() -> None:
    image = _color_image(width=23, height=17)
    assert get_image_dimensions(encode_jpeg(image)) == (23, 17)
    assert get_image_dimensions(_encode_png(image)) == (23, 17)
    assert get_image_dimensions(_encode_webp(image)) == (23, 17)


def test_get_image_dimensions_requires_format() -> None:
    with pytest.raises(UnsupportedImageFormatError):
        get_image_dimensions(b"GIF89a")
    with pytest.raises(ImageDecodeError):
        get_image_dimensions(b"")
    with pytest.raises(ImageDecodeError):
        get_image_dimensions(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)
    with pytest.raises(ImageDecodeError):
        get_image_dimensions(b"\xff\xd8\xff\xe0\x00\x02")  # 无 SOF 即结束


# ---------------------------------------------------------------------------
# 解码 / 编码往返
# ---------------------------------------------------------------------------
def test_decode_jpeg_png_webp_round_trip() -> None:
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    image[:, :10] = (255, 0, 0)
    image[:, 10:] = (0, 128, 255)
    for encoded in (encode_jpeg(image, quality=95), _encode_png(image), _encode_webp(image)):
        decoded = decode_image(encoded)
        assert decoded.dtype == np.uint8
        assert decoded.shape == (10, 20, 3)
        # JPEG 有损，仅验证整体相近
        assert np.mean(np.abs(decoded.astype(int) - image.astype(int))) < 15


def test_decode_grayscale_flags_and_alpha() -> None:
    gray = np.full((8, 12), 200, dtype=np.uint8)
    decoded_gray = decode_image(_encode_png(gray), flags=cv2.IMREAD_GRAYSCALE)
    assert decoded_gray.shape == (8, 12)
    assert decoded_gray.dtype == np.uint8

    rgba = np.dstack(
        [np.full((8, 12), 10, np.uint8), np.full((8, 12), 20, np.uint8),
         np.full((8, 12), 30, np.uint8), np.full((8, 12), 128, np.uint8)]
    )
    decoded_rgba = decode_image(_encode_png(rgba))
    assert decoded_rgba.shape == (8, 12, 3)


def test_encode_jpeg_gray_and_channel_variants() -> None:
    gray = np.full((6, 6), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", gray)
    assert ok
    decoded_gray = decode_image(bytes(buf.tobytes()))
    assert decoded_gray.shape == (6, 6, 3)

    single = gray[:, :, np.newaxis]
    jpeg_single = encode_jpeg(single)
    assert detect_image_format(jpeg_single) == "jpeg"

    bgra = np.zeros((6, 6, 4), dtype=np.uint8)
    bgra[:, :, 3] = 255
    jpeg_bgra = encode_jpeg(bgra)
    assert detect_image_format(jpeg_bgra) == "jpeg"


def test_decode_errors() -> None:
    with pytest.raises(ImageDecodeError):
        decode_image(b"")
    with pytest.raises(UnsupportedImageFormatError):
        decode_image(b"GIF89a" + b"\x00" * 30)
    with pytest.raises(ImageDecodeError):
        decode_image(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    # 合法尺寸头但像素数据损坏
    png = bytearray(_encode_png(_color_image()))
    corrupt = bytes(png[:40]) + b"\x00" * max(0, len(png) - 40)
    with pytest.raises(ImageDecodeError):
        decode_image(corrupt)


# ---------------------------------------------------------------------------
# 解压炸弹防护：仅解析头即拒绝
# ---------------------------------------------------------------------------
def test_max_pixels_exact_boundary() -> None:
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    encoded = _encode_png(image)
    assert decode_image(encoded, max_pixels=100).shape == (10, 10, 3)
    with pytest.raises(ImageTooLargeError):
        decode_image(encoded, max_pixels=99)


def test_max_pixels_rejects_forged_png_header_without_pixel_data() -> None:
    # 仅 30 字节，声明 100000x100000，无任何压缩像素数据
    forged = (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + struct.pack(">II", 100_000, 100_000)
        + b"\x08\x02\x00\x00\x00"
        + b"\x00\x00\x00\x00"
    )
    with pytest.raises(ImageTooLargeError, match="10000000000"):
        decode_image(forged)


def test_max_pixels_rejects_forged_jpeg_sof_header() -> None:
    sof_payload = b"\x08" + struct.pack(">HH", 5000, 10000) + b"\x03" + b"\x01\x11\x00" * 3
    forged = (
        b"\xff\xd8"
        + b"\xff\xc0"
        + struct.pack(">H", len(sof_payload) + 2)
        + sof_payload
        + b"\xff\xd9"
    )
    assert get_image_dimensions(forged) == (10000, 5000)
    with pytest.raises(ImageTooLargeError):
        decode_image(forged)


def test_max_pixels_rejects_forged_webp_vp8x_header() -> None:
    forged = (
        b"RIFF"
        + struct.pack("<I", 22)
        + b"WEBP"
        + b"VP8X"
        + struct.pack("<I", 10)
        + b"\x00" * 4
        + (9999).to_bytes(3, "little")
        + (4999).to_bytes(3, "little")
    )
    assert get_image_dimensions(forged) == (10000, 5000)
    with pytest.raises(ImageTooLargeError):
        decode_image(forged)
    with pytest.raises(ImageTooLargeError):
        decode_image(forged, max_pixels=DEFAULT_MAX_PIXELS - 1)


def test_default_max_pixels_value() -> None:
    assert DEFAULT_MAX_PIXELS == 40_000_000


@pytest.mark.parametrize("bad", [0, -1, True, False, 1.5, "100"])
def test_decode_rejects_invalid_max_pixels(bad: object) -> None:
    with pytest.raises(ImageCodecError):
        decode_image(encode_jpeg(_color_image()), max_pixels=bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# encode_jpeg 参数校验
# ---------------------------------------------------------------------------
def test_encode_jpeg_validation() -> None:
    image = _color_image(4, 4)
    for bad_quality in (0, 101, -5, True, 80.0):
        with pytest.raises(ImageCodecError):
            encode_jpeg(image, quality=bad_quality)  # type: ignore[arg-type]
    with pytest.raises(ImageCodecError):
        encode_jpeg([[1, 2], [3, 4]])  # type: ignore[arg-type]
    with pytest.raises(ImageCodecError):
        encode_jpeg(np.zeros((0, 4, 3), dtype=np.uint8))
    with pytest.raises(ImageCodecError):
        encode_jpeg(np.zeros((4, 4, 3), dtype=np.float32))
    with pytest.raises(ImageCodecError):
        encode_jpeg(np.zeros((4,), dtype=np.uint8))
    with pytest.raises(ImageCodecError):
        encode_jpeg(np.zeros((4, 4, 3, 1), dtype=np.uint8))
    with pytest.raises(ImageCodecError):
        encode_jpeg(np.zeros((4, 4, 2), dtype=np.uint8))


# ---------------------------------------------------------------------------
# resize_max_width
# ---------------------------------------------------------------------------
def test_resize_max_width_noop_when_within_limit() -> None:
    image = _color_image(width=40, height=20)
    result = resize_max_width(image, 40)
    assert result is image
    assert resize_max_width(image, 100) is image


def test_resize_max_width_scales_proportionally() -> None:
    image = _color_image(width=400, height=200)
    resized = resize_max_width(image, 100)
    assert resized.shape == (50, 100, 3)
    assert resized.dtype == np.uint8

    tall = _color_image(width=400, height=100)
    assert resize_max_width(tall, 100).shape == (25, 100, 3)

    # 极端宽高比：高度至少为 1
    strip = _color_image(width=1000, height=1)
    out = resize_max_width(strip, 10)
    assert out.shape == (1, 10, 3)

    gray = np.zeros((40, 80), dtype=np.uint8)
    assert resize_max_width(gray, 40).shape == (20, 40)


def test_resize_max_width_validation() -> None:
    image = _color_image(10, 10)
    for bad in (0, -1, True, 10.0):
        with pytest.raises(ImageCodecError):
            resize_max_width(image, bad)  # type: ignore[arg-type]
    with pytest.raises(ImageCodecError):
        resize_max_width(np.zeros((0, 10, 3), dtype=np.uint8), 5)
    with pytest.raises(ImageCodecError):
        resize_max_width("not-image", 5)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# laplacian_variance
# ---------------------------------------------------------------------------
def test_laplacian_variance_flat_vs_textured_and_blur() -> None:
    flat = np.full((32, 32), 128, dtype=np.uint8)
    assert laplacian_variance(flat) == pytest.approx(0.0, abs=1e-6)

    rng = np.random.default_rng(7)
    texture = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    sharp_value = laplacian_variance(texture)
    assert sharp_value > 1000

    blurred = cv2.GaussianBlur(texture, (7, 7), 0)
    blurred_value = laplacian_variance(blurred)
    assert 0 < blurred_value < sharp_value


def test_laplacian_variance_accepts_bgr_bgra_and_single_channel() -> None:
    gray = np.zeros((16, 16), dtype=np.uint8)
    gray[::2, ::2] = 255
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    bgra = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA)
    single = gray[:, :, np.newaxis]
    assert laplacian_variance(bgr) > 0
    assert laplacian_variance(bgra) == pytest.approx(laplacian_variance(bgr), rel=1e-6)
    assert laplacian_variance(single) == pytest.approx(laplacian_variance(gray))


def test_laplacian_variance_edge_cases() -> None:
    assert laplacian_variance(np.zeros((0, 0), dtype=np.uint8)) == 0.0
    assert laplacian_variance(np.zeros((2, 2), dtype=np.uint8)) == 0.0
    assert laplacian_variance(np.zeros((2, 10), dtype=np.uint8)) == 0.0
    assert laplacian_variance("not-array") == 0.0  # type: ignore[arg-type]
    with pytest.raises(ImageCodecError):
        laplacian_variance(np.zeros((8, 8, 2), dtype=np.uint8))
    with pytest.raises(ImageCodecError):
        laplacian_variance(np.zeros((8, 8, 3, 1), dtype=np.uint8))
