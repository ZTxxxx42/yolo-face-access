"""结构化日志（标准库 ``logging`` + 自定义 JSON formatter，DESIGN 9.1）。

每条 JSON 日志一行::

    {"ts": "2026-12-22T17:18:00.123+08:00", "level": "INFO",
     "logger": "face_access.pipeline", "event": "event_recorded",
     "message": "...", "service": "inference", ...其他上下文字段}

- ``ts``：本地时间 ISO8601（带 UTC 偏移）；
- ``service``：由 ``setup_logging`` 注入的常量（``inference`` / ``web``）；
- ``event``：稳定事件名（便于检索与监控），通过 :func:`log_event` 记录；
- 上下文字段：调用方通过 ``extra=`` 传入，如 ``request_id``、``track_id``、``event_id``、
  ``person_id``；
- 敏感信息（口令、会话令牌、Cookie、RTSP 凭据）在输出前统一脱敏。

不引入 structlog 等额外依赖。
"""

from __future__ import annotations

import json
import logging
import re
import sys
from collections.abc import Mapping
from contextlib import suppress
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

if TYPE_CHECKING:
    from face_access.infrastructure.config import Settings

#: 默认事件名：未通过 ``extra={"event": ...}`` / :func:`log_event` 指定时使用
DEFAULT_EVENT = "log"

#: 文件日志轮转参数：单文件 10 MB × 5 份备份（DESIGN 7 / 9.1）
LOG_FILE_MAX_BYTES = 10 * 1024 * 1024
LOG_FILE_BACKUP_COUNT = 5

# ---------------------------------------------------------------------------
# 日志记录的标准属性（用于区分"上下文字段"与 logging 内部字段）
# ---------------------------------------------------------------------------
_DUMMY_RECORD = logging.LogRecord("", 0, "", 0, "", (), None)
_LOG_RECORD_STANDARD_ATTRS: frozenset[str] = frozenset(_DUMMY_RECORD.__dict__.keys()) | {
    "message",
    "asctime",
    "event",
}

# ---------------------------------------------------------------------------
# 脱敏
# ---------------------------------------------------------------------------
#: 键名命中即整体替换为 ``***`` 的上下文键（大小写不敏感）
_SENSITIVE_KEY_EXACT: frozenset[str] = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "pass",
        "secret",
        "token",
        "session",
        "session_token",
        "session_id",
        "cookie",
        "cookies",
        "set_cookie",
        "authorization",
        "api_key",
        "apikey",
        "credential",
        "credentials",
        "initial_password",
    }
)
_SENSITIVE_KEY_SUFFIXES: tuple[str, ...] = (
    "_password",
    "_passwd",
    "_token",
    "_secret",
    "_cookie",
    "_api_key",
)

#: RTSP URL 中的 user:pass@ 凭据部分
_RTSP_CREDENTIALS_RE = re.compile(r"(?i)\b(rtsps?://)([^/\s@]+)@")
#: Authorization / Cookie 等 HTTP 头：整行剩余内容都视为敏感
_HEADER_SECRET_RE = re.compile(
    r"(?i)\b(authorization|cookie|set-cookie|x-session-token)\b(\s*[:=]\s*)([^\r\n]+)"
)
#: key=value / key: value 形式的敏感字段（口令、令牌等）
_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|initial_password|secret|token|session_token|session_id"
    r"|authorization|cookie)\b(\s*[=:]\s*)([^\s,;&\"']+)"
)


def redact_rtsp_url(url: str) -> str:
    """隐藏 RTSP URL 中的 ``user:pass@``，只保留 ``rtsp://host[:port]/path``。

    无凭据的 URL 原样返回；解析失败时退回正则脱敏。
    """
    if not url:
        return url
    try:
        parts = urlsplit(url)
        if parts.scheme.lower() in ("rtsp", "rtsps") and parts.username is not None:
            host = parts.hostname or ""
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            netloc = f"{host}:{parts.port}" if parts.port is not None else host
            return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except ValueError:
        pass
    return _RTSP_CREDENTIALS_RE.sub(r"\1", url)


def redact_text(text: str) -> str:
    """对任意文本做兜底脱敏：隐藏 RTSP 凭据、HTTP 认证头与 ``password=...`` 之类的赋值。"""
    if not text:
        return text
    text = _RTSP_CREDENTIALS_RE.sub(r"\1", text)
    text = _HEADER_SECRET_RE.sub(r"\1\2***", text)
    return _SECRET_ASSIGNMENT_RE.sub(r"\1\2***", text)


def _is_sensitive_key(key: str) -> bool:
    normalized = key.lower().replace("-", "_")
    return normalized in _SENSITIVE_KEY_EXACT or normalized.endswith(_SENSITIVE_KEY_SUFFIXES)


def _sanitize_value(key: str, value: Any) -> Any:
    """按上下文键名与内容对单个值脱敏，结果保证可 JSON 序列化。"""
    if _is_sensitive_key(key):
        return "***" if value is not None else None
    if isinstance(value, str):
        lowered = key.lower()
        if "rtsp" in lowered and "url" in lowered:
            return redact_rtsp_url(value)
        return redact_text(value)
    if isinstance(value, Mapping):
        return {str(k): _sanitize_value(str(k), v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_sanitize_value(key, item) for item in value]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, Path):
        return str(value)
    return redact_text(str(value))


def _local_iso_timestamp(created: float) -> str:
    """把日志时间戳转为本地时间 ISO8601 字符串（带 UTC 偏移，毫秒精度）。"""
    return datetime.fromtimestamp(created).astimezone().isoformat(timespec="milliseconds")


def _iter_context_fields(record: logging.LogRecord) -> list[tuple[str, Any]]:
    """取出调用方通过 ``extra=`` 附加的上下文字段（排除 logging 标准属性）。"""
    fields: list[tuple[str, Any]] = []
    for key, value in record.__dict__.items():
        if key in _LOG_RECORD_STANDARD_ATTRS or key.startswith("_"):
            continue
        fields.append((key, _sanitize_value(key, value)))
    return fields


# ---------------------------------------------------------------------------
# Formatters
# ---------------------------------------------------------------------------
class JsonFormatter(logging.Formatter):
    """单行 JSON 日志格式化器（DESIGN 9.1）。"""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": _local_iso_timestamp(record.created),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", None) or DEFAULT_EVENT,
            "message": redact_text(record.getMessage()),
        }
        for key, value in _iter_context_fields(record):
            if key not in payload:
                payload[key] = value
        exc_text = getattr(record, "exc_text", None)
        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info))
        elif isinstance(exc_text, str) and exc_text:
            payload["exception"] = redact_text(exc_text)
        stack_info = getattr(record, "stack_info", None)
        if isinstance(stack_info, str) and stack_info:
            payload["stack_info"] = redact_text(self.formatStack(stack_info))
        return json.dumps(payload, ensure_ascii=False, default=str)


class TextFormatter(logging.Formatter):
    """开发可读的文本日志格式（``logging.format: text``）。"""

    def format(self, record: logging.LogRecord) -> str:
        ts = _local_iso_timestamp(record.created)
        event = getattr(record, "event", None) or DEFAULT_EVENT
        parts = [ts, record.levelname, record.name, f"event={event}"]
        for key, value in _iter_context_fields(record):
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False, default=str)
            parts.append(f"{key}={value}")
        line = " ".join(parts) + " | " + redact_text(record.getMessage())
        exc_text = getattr(record, "exc_text", None)
        if record.exc_info:
            line += "\n" + redact_text(self.formatException(record.exc_info))
        elif isinstance(exc_text, str) and exc_text:
            line += "\n" + redact_text(exc_text)
        stack_info = getattr(record, "stack_info", None)
        if isinstance(stack_info, str) and stack_info:
            line += "\n" + redact_text(self.formatStack(stack_info))
        return line


class ServiceFilter(logging.Filter):
    """为每条记录注入 ``service`` 常量（除非调用方已显式提供）。"""

    def __init__(self, service: str) -> None:
        super().__init__()
        self._service = service

    def filter(self, record: logging.LogRecord) -> bool:
        if not getattr(record, "service", None):
            record.service = self._service
        return True


# ---------------------------------------------------------------------------
# 初始化与记录辅助
# ---------------------------------------------------------------------------
def setup_logging(config: Settings, service: str) -> None:
    """按配置初始化根 logger。

    - 输出到 stdout（systemd 下进入 journald，由 journald 轮转）；
    - ``logging.format`` 为 ``json``（生产）或 ``text``（开发）；
    - ``logging.file`` 非空时额外写 ``RotatingFileHandler``（10 MB × 5）；
    - 每条记录附带 ``service`` 常量。
    """
    log_config = config.logging
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        # 关闭旧 handler 失败不应阻止启动
        with suppress(Exception):
            handler.close()

    level = getattr(logging, log_config.level, logging.INFO)
    root.setLevel(level)

    formatter: logging.Formatter = (
        JsonFormatter() if log_config.format == "json" else TextFormatter()
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(ServiceFilter(service))
    root.addHandler(stream_handler)

    if log_config.file is not None:
        file_path = Path(log_config.file)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            file_path,
            maxBytes=LOG_FILE_MAX_BYTES,
            backupCount=LOG_FILE_BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        file_handler.addFilter(ServiceFilter(service))
        root.addHandler(file_handler)


def log_event(
    logger: logging.Logger,
    level: int,
    event: str,
    message: str = "",
    /,
    **fields: Any,
) -> None:
    """记录一条带稳定 ``event`` 名的结构化日志。

    ``fields`` 会作为上下文字段写入（例如 ``track_id=3, event_id="..."``）；
    不要传入 logging 保留属性名（如 ``name``、``args``、``message``）。
    """
    extra: dict[str, Any] = {"event": event}
    extra.update(fields)
    logger.log(level, message or event, extra=extra, stacklevel=2)


__all__ = [
    "DEFAULT_EVENT",
    "LOG_FILE_BACKUP_COUNT",
    "LOG_FILE_MAX_BYTES",
    "JsonFormatter",
    "ServiceFilter",
    "TextFormatter",
    "log_event",
    "redact_rtsp_url",
    "redact_text",
    "setup_logging",
]
