"""图片编解码与质量辅助（JPEG/PNG/WebP 解码、JPEG 编码、缩放、拉普拉斯方差）。

安全要点（DESIGN 9.5 / 10.3）：
- 先按内容魔数识别格式（不信任扩展名/Content-Type），仅接受 JPEG / PNG / WebP；
- 在真正解码前**仅解析文件头**取得宽高并检查总像素数 ``max_pixels``（默认 4000 万），
  防止解压炸弹导致内存耗尽；头解析失败即拒绝；
- 解码失败统一抛 :class:`ImageDecodeError` 子类，调用方无需关心 OpenCV 细节。
"""

from __future__ import annotations

import struct
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

#: 解码后默认最大像素数（DESIGN 9.5 / 配置项 quality.max_upload_pixels）
DEFAULT_MAX_PIXELS = 40_000_000
#: 抓拍图默认 JPEG 质量与最大宽度（DESIGN 9.x 配置项）
DEFAULT_JPEG_QUALITY = 85
DEFAULT_SNAPSHOT_MAX_WIDTH = 1280

_JPEG_SOF_MARKERS = frozenset(
    {
        0xC0,
        0xC1,
        0xC2,
        0xC3,
        0xC5,
        0xC6,
        0xC7,
        0xC9,
        0xCA,
        0xCB,
        0xCD,
        0xCE,
        0xCF,
    }
)
_JPEG_STANDALONE_MARKERS = frozenset(
    {0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9}
)


class ImageCodecError(Exception):
    """图片编解码异常基类。"""


class ImageDecodeError(ImageCodecError):
    """图片无法解析或解码失败。"""


class UnsupportedImageFormatError(ImageDecodeError):
    """图片格式不在白名单（仅支持 JPEG / PNG / WebP）。"""


class ImageTooLargeError(ImageDecodeError):
    """图片解码后像素总数超过上限（防解压炸弹）。"""


def detect_image_format(data: bytes) -> str | None:
    """按内容魔数识别图片格式：返回 ``'jpeg'`` / ``'png'`` / ``'webp'`` 或 ``None``。"""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        return None
    raw = bytes(data[:12])
    if len(raw) >= 3 and raw[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if len(raw) >= 8 and raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "webp"
    return None


def _png_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 24 or data[12:16] != b"IHDR":
        raise ImageDecodeError("PNG 缺少 IHDR 头")
    width, height = struct.unpack(">II", data[16:24])
    return int(width), int(height)


def _jpeg_dimensions(data: bytes) -> tuple[int, int]:
    length = len(data)
    pos = 2
    while pos < length:
        # 找到下一个标记（跳过非 0xFF 的填充字节）
        if data[pos] != 0xFF:
            pos += 1
            continue
        while pos < length and data[pos] == 0xFF:
            pos += 1
        if pos >= length:
            break
        marker = data[pos]
        pos += 1
        if marker in _JPEG_STANDALONE_MARKERS:
            if marker == 0xD9:  # EOI
                break
            continue
        if marker == 0xDA:  # SOS：扫描数据在 SOF 之后，未遇到 SOF 说明无效
            break
        if pos + 2 > length:
            break
        (segment_length,) = struct.unpack(">H", data[pos : pos + 2])
        if segment_length < 2 or pos + segment_length > length:
            raise ImageDecodeError("JPEG 段长度非法")
        if marker in _JPEG_SOF_MARKERS:
            if segment_length < 7:
                raise ImageDecodeError("JPEG SOF 段过短")
            height, width = struct.unpack(">HH", data[pos + 3 : pos + 7])
            return int(width), int(height)
        pos += segment_length
    raise ImageDecodeError("JPEG 未找到 SOF 尺寸信息")


def _webp_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 24:
        raise ImageDecodeError("WebP 数据过短")
    chunk_fourcc = data[12:16]
    if chunk_fourcc == b"VP8X":
        if len(data) < 30:
            raise ImageDecodeError("WebP VP8X 数据过短")
        width = 1 + int.from_bytes(data[24:27], "little")
        height = 1 + int.from_bytes(data[27:30], "little")
        return width, height
    if chunk_fourcc == b"VP8 ":
        if len(data) < 30 or data[23:26] != b"\x9d\x01\x2a":
            raise ImageDecodeError("WebP VP8 帧头非法")
        width = struct.unpack("<H", data[26:28])[0] & 0x3FFF
        height = struct.unpack("<H", data[28:30])[0] & 0x3FFF
        if width == 0 or height == 0:
            raise ImageDecodeError("WebP VP8 尺寸非法")
        return int(width), int(height)
    if chunk_fourcc == b"VP8L":
        if len(data) < 25 or data[20] != 0x2F:
            raise ImageDecodeError("WebP VP8L 签名非法")
        bits = int.from_bytes(data[21:25], "little")
        width = (bits & 0x3FFF) + 1
        height = ((bits >> 14) & 0x3FFF) + 1
        return width, height
    raise ImageDecodeError(f"不支持的 WebP 块类型: {chunk_fourcc!r}")


def get_image_dimensions(data: bytes) -> tuple[int, int]:
    """在不解码像素的情况下解析图片宽高（用于解码前像素上限检查）。"""
    fmt = detect_image_format(data)
    if fmt is None:
        raise UnsupportedImageFormatError("不支持的图片格式（仅支持 JPEG/PNG/WebP）")
    if fmt == "png":
        width, height = _png_dimensions(data)
    elif fmt == "jpeg":
        width, height = _jpeg_dimensions(data)
    else:
        width, height = _webp_dimensions(data)
    if width <= 0 or height <= 0:
        raise ImageDecodeError("图片尺寸非法")
    return width, height


def decode_image(
    data: bytes,
    *,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    flags: int = cv2.IMREAD_COLOR,
) -> NDArray[np.uint8]:
    """把图片字节解码为 BGR/gray NumPy 数组。

    - 仅接受 JPEG / PNG / WebP（按魔数判断）；
    - 解码前解析头尺寸并检查 ``width * height <= max_pixels``，否则抛
      :class:`ImageTooLargeError`；
    - 解码失败抛 :class:`ImageDecodeError`。
    """
    if isinstance(max_pixels, bool) or not isinstance(max_pixels, int) or max_pixels <= 0:
        raise ImageCodecError(f"max_pixels 必须为正整数: {max_pixels!r}")
    if not isinstance(data, (bytes, bytearray, memoryview)) or len(data) == 0:
        raise ImageDecodeError("图片数据为空")
    raw = bytes(data)
    width, height = get_image_dimensions(raw)
    if width * height > max_pixels:
        raise ImageTooLargeError(
            f"图片像素数 {width}x{height}={width * height} 超过上限 {max_pixels}"
        )
    buffer = np.frombuffer(raw, dtype=np.uint8)
    decoded = cv2.imdecode(buffer, flags)
    if decoded is None or decoded.size == 0:
        raise ImageDecodeError("图片解码失败")
    if decoded.dtype != np.uint8:
        return cast(NDArray[np.uint8], decoded.astype(np.uint8))
    return cast(NDArray[np.uint8], decoded)


def encode_jpeg(
    image: NDArray[np.uint8],
    *,
    quality: int = DEFAULT_JPEG_QUALITY,
) -> bytes:
    """把 BGR / 灰度图编码为 JPEG 字节（``quality`` 1..100）。"""
    if isinstance(quality, bool) or not isinstance(quality, int) or not 1 <= quality <= 100:
        raise ImageCodecError(f"JPEG quality 必须在 1..100 之间: {quality!r}")
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ImageCodecError("待编码图片为空")
    if image.dtype != np.uint8:
        raise ImageCodecError(f"待编码图片 dtype 必须为 uint8，实际 {image.dtype}")
    if image.ndim not in (2, 3):
        raise ImageCodecError(f"待编码图片维度必须为 2 或 3，实际 {image.ndim}")
    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        raise ImageCodecError(f"不支持的通道数: {image.shape[2]}")
    encode_input: NDArray[Any] = image
    if encode_input.ndim == 3 and encode_input.shape[2] == 1:
        encode_input = encode_input[:, :, 0]
    ok, buffer = cv2.imencode(
        ".jpg", encode_input, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        raise ImageCodecError("JPEG 编码失败")
    return bytes(buffer.tobytes())


def resize_max_width(image: NDArray[np.uint8], max_width: int) -> NDArray[np.uint8]:
    """若图片宽度超过 ``max_width`` 则等比缩小（INTER_AREA），否则原样返回。"""
    if isinstance(max_width, bool) or not isinstance(max_width, int) or max_width <= 0:
        raise ImageCodecError(f"max_width 必须为正整数: {max_width!r}")
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ImageCodecError("图片为空")
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    new_height = max(1, int(round(height * (max_width / width))))
    resized = cv2.resize(image, (max_width, new_height), interpolation=cv2.INTER_AREA)
    return cast(NDArray[np.uint8], resized)


def laplacian_variance(image: NDArray[np.uint8]) -> float:
    """计算灰度图拉普拉斯方差（清晰度指标）；空图返回 0.0。"""
    if not isinstance(image, np.ndarray) or image.size == 0:
        return 0.0
    gray: NDArray[Any]
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 1:
        gray = image[:, :, 0]
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ImageCodecError(f"不支持的图片形状: {image.shape}")
    if gray.ndim != 2 or gray.size == 0:
        return 0.0
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        # 拉普拉斯核为 3x3，过小图像方差无意义
        return 0.0
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    value = float(laplacian.var())
    if not np.isfinite(value):
        return 0.0
    return value


__all__ = [
    "DEFAULT_JPEG_QUALITY",
    "DEFAULT_MAX_PIXELS",
    "DEFAULT_SNAPSHOT_MAX_WIDTH",
    "ImageCodecError",
    "ImageDecodeError",
    "ImageTooLargeError",
    "UnsupportedImageFormatError",
    "decode_image",
    "detect_image_format",
    "encode_jpeg",
    "get_image_dimensions",
    "laplacian_variance",
    "resize_max_width",
]
