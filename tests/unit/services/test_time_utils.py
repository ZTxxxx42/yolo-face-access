"""应用层时间工具单元测试。"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from face_access.application.services.time_utils import (
    ensure_utc,
    format_local_date,
    format_local_iso,
    parse_datetime_param,
    parse_hhmm,
    resolve_timezone,
    to_local,
)

SHANGHAI = resolve_timezone("Asia/Shanghai")


def test_resolve_timezone_uses_zoneinfo_when_named() -> None:
    tz = resolve_timezone("Asia/Shanghai")
    assert tz.utcoffset(datetime(2026, 3, 1, 12, 0)) == timedelta(hours=8)
    assert resolve_timezone("UTC").utcoffset(datetime(2026, 3, 1)) == timedelta(0)


def test_resolve_timezone_none_falls_back_to_system_offset() -> None:
    tz = resolve_timezone(None)
    assert tz.utcoffset(datetime(2026, 3, 1)) is not None


def test_ensure_utc_treats_naive_as_utc_and_converts_aware() -> None:
    naive = datetime(2026, 3, 1, 4, 0, 0)
    assert ensure_utc(naive) == datetime(2026, 3, 1, 4, 0, tzinfo=UTC)
    assert ensure_utc(naive).tzinfo is UTC
    aware = datetime(2026, 3, 1, 12, 0, tzinfo=timezone(timedelta(hours=8)))
    assert ensure_utc(aware) == datetime(2026, 3, 1, 4, 0, tzinfo=UTC)


def test_to_local_and_format_helpers() -> None:
    naive_utc = datetime(2026, 3, 1, 4, 0, 0)
    local = to_local(naive_utc, SHANGHAI)
    assert local.isoformat() == "2026-03-01T12:00:00+08:00"
    assert format_local_iso(naive_utc, SHANGHAI) == "2026-03-01T12:00:00+08:00"
    assert format_local_iso(datetime(2026, 3, 1, 4, 0, 0, 500000), SHANGHAI) == (
        "2026-03-01T12:00:00+08:00"
    )
    assert format_local_iso(None, SHANGHAI) is None
    assert format_local_date(date(2026, 3, 1)) == "2026-03-01"
    assert format_local_date(None) is None


def test_parse_datetime_param_with_offset_keeps_instant() -> None:
    parsed = parse_datetime_param("2026-03-01T12:00:00+08:00", SHANGHAI, field="from")
    assert parsed == datetime(2026, 3, 1, 4, 0, tzinfo=UTC)
    assert parsed.tzinfo is UTC


def test_parse_datetime_param_naive_assumes_local_timezone() -> None:
    parsed = parse_datetime_param("2026-03-01T12:00:00", SHANGHAI, field="to")
    assert parsed == datetime(2026, 3, 1, 4, 0, tzinfo=UTC)


def test_parse_datetime_param_supports_z_suffix() -> None:
    parsed = parse_datetime_param("2026-03-01T04:00:00Z", SHANGHAI, field="from")
    assert parsed == datetime(2026, 3, 1, 4, 0, tzinfo=UTC)


def test_parse_datetime_param_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="from 不能为空"):
        parse_datetime_param("   ", SHANGHAI, field="from")
    with pytest.raises(ValueError, match="from 不是合法的 ISO-8601 时间"):
        parse_datetime_param("not-a-date", SHANGHAI, field="from")


@pytest.mark.parametrize(
    ("text", "expected"), [("00:00", 0), ("08:30", 510), ("23:59", 1439), (" 07:05 ", 425)]
)
def test_parse_hhmm_valid(text: str, expected: int) -> None:
    assert parse_hhmm(text, field="start") == expected


@pytest.mark.parametrize(
    "text", ["24:00", "12:60", "8:00", "0800", "08:0", "", "ab:cd", "08:00:00", " 7:05 "]
)
def test_parse_hhmm_invalid(text: str) -> None:
    with pytest.raises(ValueError):
        parse_hhmm(text, field="start")


def test_parse_hhmm_non_string_rejected() -> None:
    with pytest.raises(ValueError, match="必须是 HH:MM 字符串"):
        parse_hhmm(510, field="start")  # type: ignore[arg-type]
