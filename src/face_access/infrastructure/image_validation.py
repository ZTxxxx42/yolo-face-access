"""上传图片校验适配器（封装 ``infrastructure.media.image_codec``）。

- 按内容魔数识别格式：仅 JPEG / PNG / WebP，否则抛 ``UnsupportedMediaTypeError``（415）；
- 解码前按文件头检查像素总数（防解压炸弹）：超限抛 ``PayloadTooLargeError(image_too_large)``；
- 完整解码失败抛 ``InvalidImageError``（422 invalid_image）。
"""

from __future__ import annotations

from face_access.application.services.errors import (
    InvalidImageError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)
from face_access.infrastructure.media.image_codec import (
    DEFAULT_MAX_PIXELS,
    ImageDecodeError,
    ImageTooLargeError,
    UnsupportedImageFormatError,
    decode_image,
    detect_image_format,
)


class ImageValidatorAdapter:
    """实现应用层 ``ImageValidator`` 端口。"""

    def __init__(self, *, max_pixels: int = DEFAULT_MAX_PIXELS) -> None:
        self._max_pixels = max_pixels

    def validate(self, data: bytes) -> None:
        if not data:
            raise InvalidImageError("上传文件为空")
        if detect_image_format(data) is None:
            raise UnsupportedMediaTypeError()
        try:
            decode_image(data, max_pixels=self._max_pixels)
        except UnsupportedImageFormatError as exc:
            raise UnsupportedMediaTypeError() from exc
        except ImageTooLargeError as exc:
            raise PayloadTooLargeError(
                "图片像素总数超过上限，无法处理",
                code="image_too_large",
                details={"max_pixels": self._max_pixels},
            ) from exc
        except ImageDecodeError as exc:
            raise InvalidImageError("图片无法解码") from exc


__all__ = ["ImageValidatorAdapter"]
