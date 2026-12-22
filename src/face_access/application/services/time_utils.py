"""时间工具：UTC / 本地时区转换、ISO-8601 解析与格式化。

约定：仓储层返回的 ``datetime`` 为 UTC naive；应用服务对外统一使用带时区的 UTC，
Web 层输出时转换为配置时区的本地时间（ISO-8601 带偏移，秒精度）。
"""

from __future__ import annotations

from datetime import UTC, date, datetime, tzinfo
from zoneinfo import ZoneInfo


def resolve_timezone(name: str | None) -> tzinfo:
    """把配置的 IANA 时区名解析为 ``tzinfo``；``None`` 时使用系统本地时区。

    系统本地时区按"当前时刻的系统偏移"取固定偏移（与 ``datetime.now().astimezone()``
    一致）；生产环境建议显式配置 ``app.timezone`` 以正确处理夏令时。
    """
    if name:
        return ZoneInfo(name)
    return datetime.now().astimezone().tzinfo or UTC


def ensure_utc(value: datetime) -> datetime:
    """把 ``datetime`` 规范化为带时区的 UTC：naive 按 UTC 解释。"""
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def to_local(value: datetime, tz: tzinfo) -> datetime:
    """把仓储时间（UTC naive 或 aware）转换为指定时区的本地 aware 时间。"""
    return ensure_utc(value).astimezone(tz)


def format_local_iso(value: datetime | None, tz: tzinfo) -> str | None:
    """输出本地时区 ISO-8601（秒精度，带偏移）；``None`` 原样返回。"""
    if value is None:
        return None
    return to_local(value, tz).isoformat(timespec="seconds")


def format_local_date(value: date | None) -> str | None:
    """日期输出 ``YYYY-MM-DD``；``None`` 原样返回。"""
    if value is None:
        return None
    return value.isoformat()


def parse_datetime_param(value: str, tz: tzinfo, *, field: str) -> datetime:
    """解析 ISO-8601 时间参数：带偏移按原值，naive 按配置本地时区解释，返回 UTC aware。

    解析失败抛 ``ValueError``（由调用方转换为字段级校验错误）。
    """
    text = value.strip()
    if not text:
        raise ValueError(f"{field} 不能为空")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{field} 不是合法的 ISO-8601 时间：{value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        parsed = parsed.replace(tzinfo=tz)
    return parsed.astimezone(UTC)


def parse_hhmm(value: str, *, field: str) -> int:
    """解析 ``HH:MM`` 为当日分钟数（0..1439）；非法抛 ``ValueError``。"""
    if not isinstance(value, str):
        raise ValueError(f"{field} 必须是 HH:MM 字符串")
    text = value.strip()
    parts = text.split(":")
    if len(parts) != 2 or not all(part.isdigit() and len(part) == 2 for part in parts):
        raise ValueError(f"{field} 必须是 HH:MM 24 小时制格式（如 08:00）")
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"{field} 超出范围（00:00~23:59）")
    return hour * 60 + minute


__all__ = [
    "ensure_utc",
    "format_local_date",
    "format_local_iso",
    "parse_datetime_param",
    "parse_hhmm",
    "resolve_timezone",
    "to_local",
]
