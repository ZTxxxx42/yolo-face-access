"""极简 ``multipart/form-data`` 解析器（仅依赖标准库，供内部上传接口使用）。

运行环境未安装 ``python-multipart``，FastAPI 的 ``UploadFile``/``File`` 不可用，
且推理服务不能依赖 Web 层模块，因此内部 ``/internal/faces/extract`` 使用本模块
解析 multipart 请求体（语义与 Web 层解析器一致）。

支持：
- ``Content-Type: multipart/form-data; boundary=...``（boundary 可带引号）；
- 每部分按 ``Content-Disposition`` 提取 ``name`` 与 ``filename``（含 ``filename*=UTF-8''``）；
- ``Content-Type`` 提取媒体类型（去掉参数并小写）；
- 限制部分数量，防止构造恶意请求。
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import unquote

#: 单个 multipart 请求最多允许的部分数量
MAX_MULTIPART_PARTS = 32


class MultipartParseError(ValueError):
    """multipart 请求体格式错误。"""


@dataclass(frozen=True, slots=True)
class MultipartPart:
    name: str | None
    filename: str | None
    content_type: str | None
    data: bytes


@dataclass(frozen=True, slots=True)
class MultipartForm:
    parts: tuple[MultipartPart, ...]

    def get(self, name: str) -> MultipartPart | None:
        for part in self.parts:
            if part.name == name:
                return part
        return None

    def get_all(self, name: str) -> tuple[MultipartPart, ...]:
        return tuple(part for part in self.parts if part.name == name)


def _split_header_params(value: str) -> list[str]:
    """按 ``;`` 拆分头部参数（忽略引号内的分号）。"""
    tokens: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in value:
        if escaped:
            current.append(char)
            escaped = False
            continue
        if char == "\\" and in_quotes:
            current.append(char)
            escaped = True
            continue
        if char == '"':
            in_quotes = not in_quotes
            current.append(char)
            continue
        if char == ";" and not in_quotes:
            tokens.append("".join(current).strip())
            current = []
            continue
        current.append(char)
    tokens.append("".join(current).strip())
    return [token for token in tokens if token]


def _unquote_param(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        inner = text[1:-1]
        return inner.replace('\\"', '"').replace("\\\\", "\\")
    return text


def parse_content_type(header: str | None) -> tuple[str, dict[str, str]]:
    """解析 Content-Type 头 → (小写媒体类型, 小写参数名 → 值)。"""
    if not header:
        return "", {}
    tokens = _split_header_params(header)
    if not tokens:
        return "", {}
    media_type = tokens[0].strip().lower()
    params: dict[str, str] = {}
    for token in tokens[1:]:
        if "=" not in token:
            continue
        key, _, raw_value = token.partition("=")
        params[key.strip().lower()] = _unquote_param(raw_value)
    return media_type, params


def _decode_ext_filename(raw: str) -> str | None:
    """解析 RFC 5987 ``filename*=charset'lang'percent-encoded``。"""
    parts = raw.split("'", 2)
    if len(parts) != 3:
        return unquote(raw)
    charset = parts[0].strip() or "utf-8"
    encoded = parts[2]
    try:
        return unquote(encoded, encoding=charset, errors="replace")
    except LookupError:
        return unquote(encoded, encoding="utf-8", errors="replace")


def _parse_content_disposition(value: str | None) -> tuple[str | None, str | None]:
    if not value:
        return None, None
    tokens = _split_header_params(value)
    if not tokens:
        return None, None
    name: str | None = None
    filename: str | None = None
    filename_star: str | None = None
    for token in tokens[1:]:
        if "=" not in token:
            continue
        key, _, raw_value = token.partition("=")
        key = key.strip().lower()
        if key == "name":
            name = _unquote_param(raw_value)
        elif key == "filename":
            filename = _unquote_param(raw_value)
        elif key == "filename*":
            filename_star = _decode_ext_filename(_unquote_param(raw_value))
    if filename_star is not None:
        filename = filename_star
    return name, filename


def _parse_part_headers(raw_headers: bytes) -> dict[str, str]:
    try:
        text = raw_headers.decode("utf-8")
    except UnicodeDecodeError:
        text = raw_headers.decode("latin-1")
    headers: dict[str, str] = {}
    for line in text.split("\r\n"):
        if not line:
            continue
        key, sep, value = line.partition(":")
        if not sep:
            raise MultipartParseError("multipart 部分头部格式非法")
        headers[key.strip().lower()] = value.strip()
    return headers


def parse_multipart(content_type: str | None, body: bytes) -> MultipartForm:
    """解析 ``multipart/form-data`` 请求体。"""
    media_type, params = parse_content_type(content_type)
    if media_type != "multipart/form-data":
        raise MultipartParseError("Content-Type 不是 multipart/form-data")
    boundary = params.get("boundary", "")
    if not boundary:
        raise MultipartParseError("multipart/form-data 缺少 boundary 参数")
    if len(boundary) > 200:
        raise MultipartParseError("multipart boundary 过长")
    if not body:
        raise MultipartParseError("multipart 请求体为空")

    delimiter = b"--" + boundary.encode("utf-8")
    segments = body.split(delimiter)
    if len(segments) < 2:
        raise MultipartParseError("multipart 请求体缺少 boundary 分隔符")

    parts: list[MultipartPart] = []
    for segment in segments[1:]:
        if segment.startswith(b"--"):
            break  # 结束分隔符
        if segment.startswith(b"\r\n"):
            segment = segment[2:]
        else:
            raise MultipartParseError("multipart 部分缺少起始换行")
        if not segment.endswith(b"\r\n"):
            raise MultipartParseError("multipart 部分缺少结束换行")
        segment = segment[:-2]
        raw_headers, separator, data = segment.partition(b"\r\n\r\n")
        if not separator:
            raise MultipartParseError("multipart 部分缺少头部与内容分隔")
        headers = _parse_part_headers(raw_headers)
        name, filename = _parse_content_disposition(headers.get("content-disposition"))
        part_content_type: str | None = None
        raw_ct = headers.get("content-type")
        if raw_ct:
            parsed_media, _ = parse_content_type(raw_ct)
            part_content_type = parsed_media or None
        parts.append(
            MultipartPart(
                name=name,
                filename=filename,
                content_type=part_content_type,
                data=data,
            )
        )
        if len(parts) > MAX_MULTIPART_PARTS:
            raise MultipartParseError("multipart 部分数量超过上限")
    return MultipartForm(parts=tuple(parts))


__all__ = [
    "MAX_MULTIPART_PARTS",
    "MultipartForm",
    "MultipartParseError",
    "MultipartPart",
    "parse_content_type",
    "parse_multipart",
]
