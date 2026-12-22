"""Web 请求解析（JSON、登录、改密、人员、时段、事件查询）单元测试。"""

from __future__ import annotations

from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import pytest
from starlette.datastructures import QueryParams

from face_access.application.ports import ScheduleData
from face_access.application.services.errors import ValidationAppError
from face_access.application.services.event_service import EVENT_ORDER_DESC, EventQuery
from face_access.domain.permission import MAX_SCHEDULES_PER_PERSON
from face_access.web.errors import RequestFormatError
from face_access.web.schemas import (
    LoginRequest,
    PasswordChangeRequest,
    parse_event_query,
    parse_json_object,
    parse_login_request,
    parse_password_request,
    parse_person_create_request,
    parse_person_list_query,
    parse_person_update_request,
    parse_preview_annotated,
    parse_schedules,
)

SHANGHAI = ZoneInfo("Asia/Shanghai")


def _fields(error: ValidationAppError) -> dict[str, str]:
    return error.fields


# -- parse_json_object ---------------------------------------------------


def test_parse_json_object_valid() -> None:
    assert parse_json_object(b'{"a": 1}') == {"a": 1}
    assert parse_json_object(b'  {"a": "x"}  ') == {"a": "x"}


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"", "请求体不能为空"),
        (b"   ", "请求体不能为空"),
        (b"\xff\xfe", "请求体必须是 UTF-8 编码的 JSON"),
        (b"{bad", "请求体不是合法的 JSON"),
        (b"[1, 2]", "请求体必须是 JSON 对象"),
        (b'"text"', "请求体必须是 JSON 对象"),
        (b"null", "请求体必须是 JSON 对象"),
    ],
)
def test_parse_json_object_errors(body: bytes, message: str) -> None:
    with pytest.raises(RequestFormatError) as exc_info:
        parse_json_object(body)
    assert exc_info.value.code == "invalid_json"
    assert exc_info.value.message == message


# -- parse_preview_annotated ---------------------------------------------


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({}, True),
        ({"annotated": ""}, True),
        ({"annotated": "  "}, True),
        ({"annotated": "1"}, True),
        ({"annotated": "true"}, True),
        ({"annotated": " TRUE "}, True),
        ({"annotated": "0"}, False),
        ({"annotated": "false"}, False),
        ({"annotated": "False"}, False),
    ],
)
def test_parse_preview_annotated(params: dict[str, str], expected: bool) -> None:
    assert parse_preview_annotated(params) is expected


@pytest.mark.parametrize("value", ["2", "yes", "on", "-1"])
def test_parse_preview_annotated_invalid(value: str) -> None:
    with pytest.raises(ValidationAppError) as exc_info:
        parse_preview_annotated({"annotated": value})
    assert _fields(exc_info.value) == {"annotated": "annotated 只能是 1 或 0"}


# -- login / password ----------------------------------------------------


def test_parse_login_request_valid_strips_username_only() -> None:
    result = parse_login_request({"username": "  admin  ", "password": " pass "})
    assert result == LoginRequest(username="admin", password=" pass ")


def test_parse_login_request_errors() -> None:
    with pytest.raises(ValidationAppError) as exc_info:
        parse_login_request({})
    assert _fields(exc_info.value) == {
        "username": "username 不能为空",
        "password": "password 不能为空",
    }
    with pytest.raises(ValidationAppError) as exc_info:
        parse_login_request({"username": "   ", "password": ""})
    assert _fields(exc_info.value) == {
        "username": "username 不能为空",
        "password": "password 不能为空",
    }
    with pytest.raises(ValidationAppError) as exc_info:
        parse_login_request({"username": 1, "password": 2})
    assert _fields(exc_info.value) == {
        "username": "username 必须是字符串",
        "password": "password 必须是字符串",
    }


def test_parse_password_request_valid_and_invalid() -> None:
    assert parse_password_request({"old_password": "old", "new_password": "new"}) == (
        PasswordChangeRequest(old_password="old", new_password="new")
    )
    with pytest.raises(ValidationAppError) as exc_info:
        parse_password_request({"old_password": "", "new_password": None})
    assert _fields(exc_info.value) == {
        "old_password": "old_password 不能为空",
        "new_password": "new_password 不能为空",
    }
    with pytest.raises(ValidationAppError) as exc_info:
        parse_password_request({"old_password": 1, "new_password": []})
    assert _fields(exc_info.value) == {
        "old_password": "old_password 必须是字符串",
        "new_password": "new_password 必须是字符串",
    }


# -- parse_schedules -----------------------------------------------------


def test_parse_schedules_none_returns_empty() -> None:
    assert parse_schedules(None) == []


def test_parse_schedules_valid() -> None:
    result = parse_schedules(
        [
            {"weekdays": [1, 3, 5], "start": "08:00", "end": "17:30"},
            {"weekdays": [6, 7], "start": "22:00", "end": "06:00"},
        ]
    )
    assert result == [
        ScheduleData(weekdays_mask=0b0010101, start_minute=480, end_minute=1050),
        ScheduleData(weekdays_mask=0b1100000, start_minute=1320, end_minute=360),
    ]


def test_parse_schedules_top_level_errors() -> None:
    with pytest.raises(ValidationAppError) as exc_info:
        parse_schedules({"weekdays": [1]})
    assert _fields(exc_info.value) == {"schedules": "schedules 必须是数组"}

    too_many = [{"weekdays": [1], "start": "08:00", "end": "09:00"}] * (
        MAX_SCHEDULES_PER_PERSON + 1
    )
    with pytest.raises(ValidationAppError) as exc_info:
        parse_schedules(too_many)
    assert _fields(exc_info.value) == {
        "schedules": f"单个人员最多允许 {MAX_SCHEDULES_PER_PERSON} 条时段规则"
    }


def test_parse_schedules_collects_per_item_errors() -> None:
    with pytest.raises(ValidationAppError) as exc_info:
        parse_schedules(
            [
                "not-a-dict",
                {"weekdays": [], "start": "08:00", "end": "09:00"},
                {"weekdays": [0], "start": "08:00", "end": "09:00"},
                {"weekdays": [1], "start": "24:00", "end": "08:00"},
                {"weekdays": [1], "start": "08:00"},
                {"weekdays": [1], "start": "08:00", "end": "08:00"},
                {"weekdays": [1], "start": 800, "end": "09:00"},
            ]
        )
    fields = _fields(exc_info.value)
    assert fields["schedules[0]"] == "每条时段规则必须是 JSON 对象"
    assert fields["schedules[1].weekdays"] == "weekdays 必须是非空数组（1=周一 … 7=周日）"
    assert fields["schedules[2].weekdays"]
    assert "超出范围" in fields["schedules[3].start"]
    assert "end 不能为空" in fields["schedules[4].end"]
    assert fields["schedules[5].end"] == "start 与 end 不能相同（时段长度不能为 0）"
    assert fields["schedules[6].start"] == "start 必须是 HH:MM 字符串"
    assert "schedules[0].start" not in fields


def test_parse_schedules_weekdays_not_list() -> None:
    with pytest.raises(ValidationAppError) as exc_info:
        parse_schedules([{"weekdays": "1", "start": "08:00", "end": "09:00"}])
    assert "schedules[0].weekdays" in _fields(exc_info.value)


# -- person create / update ----------------------------------------------


def test_parse_person_create_request_full() -> None:
    result = parse_person_create_request(
        {
            "person_no": " P001 ",
            "name": " 张三 ",
            "valid_from": "2026-03-01",
            "valid_until": None,
            "note": "备注",
            "schedules": [{"weekdays": [1], "start": "08:00", "end": "09:00"}],
        }
    )
    assert result["person_no"] == " P001 "
    assert result["name"] == " 张三 "
    assert result["valid_from"] == date(2026, 3, 1)
    assert result["valid_until"] is None
    assert result["note"] == "备注"
    assert result["schedules"] == [ScheduleData(weekdays_mask=1, start_minute=480, end_minute=540)]


def test_parse_person_create_request_minimal_defaults() -> None:
    result = parse_person_create_request({"person_no": "P1", "name": "张三"})
    assert result == {
        "person_no": "P1",
        "name": "张三",
        "valid_from": None,
        "valid_until": None,
        "schedules": [],
        "note": None,
    }


def test_parse_person_create_request_errors_are_merged() -> None:
    with pytest.raises(ValidationAppError) as exc_info:
        parse_person_create_request(
            {
                "person_no": "",
                "name": 123,
                "valid_from": "2026/03/01",
                "valid_until": 20260301,
                "note": 5,
                "schedules": [{"weekdays": [1], "start": "08:00", "end": "08:00"}],
            }
        )
    fields = _fields(exc_info.value)
    assert fields["person_no"] == "person_no 不能为空"
    assert fields["name"] == "name 必须是字符串"
    assert fields["valid_from"] == "valid_from 必须是 YYYY-MM-DD 格式的日期"
    assert fields["valid_until"] == "valid_until 必须是 YYYY-MM-DD 格式的日期或 null"
    assert fields["note"] == "note 必须是字符串"
    assert fields["schedules[0].end"] == "start 与 end 不能相同（时段长度不能为 0）"


def test_parse_person_create_request_missing_fields_and_invalid_date() -> None:
    with pytest.raises(ValidationAppError) as exc_info:
        parse_person_create_request({"valid_from": "2026-02-30"})
    fields = _fields(exc_info.value)
    assert fields["person_no"] == "person_no 不能为空"
    assert fields["name"] == "name 不能为空"
    assert fields["valid_from"] == "valid_from 不是合法的日期"


def test_parse_person_update_request_only_present_keys() -> None:
    assert parse_person_update_request({}) == {}
    updates = parse_person_update_request(
        {
            "name": "李四",
            "valid_from": "2026-03-01",
            "valid_until": None,
            "note": None,
            "schedules": [],
        }
    )
    assert updates == {
        "name": "李四",
        "valid_from": date(2026, 3, 1),
        "valid_until": None,
        "note": None,
        "schedules": [],
    }
    assert "person_no" not in updates


def test_parse_person_update_request_invalid_types() -> None:
    with pytest.raises(ValidationAppError) as exc_info:
        parse_person_update_request(
            {
                "person_no": 1,
                "name": None,
                "valid_from": "bad",
                "valid_until": [],
                "note": 9,
                "schedules": "x",
            }
        )
    fields = _fields(exc_info.value)
    assert fields == {
        "person_no": "person_no 必须是字符串",
        "name": "name 必须是字符串",
        "valid_from": "valid_from 必须是 YYYY-MM-DD 格式的日期",
        "valid_until": "valid_until 必须是 YYYY-MM-DD 格式的日期或 null",
        "note": "note 必须是字符串",
        "schedules": "schedules 必须是数组",
    }


# -- parse_person_list_query ---------------------------------------------


def test_parse_person_list_query_defaults() -> None:
    assert parse_person_list_query({}) == {
        "query": None,
        "status": None,
        "page": 1,
        "page_size": 20,
    }


def test_parse_person_list_query_values_and_errors() -> None:
    result = parse_person_list_query(
        {"query": "张", "status": "  active ", "page": "2", "page_size": " 50 "}
    )
    assert result == {"query": "张", "status": "active", "page": 2, "page_size": 50}
    blank = parse_person_list_query({"status": "   ", "page": "", "page_size": " "})
    assert blank["status"] is None
    with pytest.raises(ValidationAppError) as exc_info:
        parse_person_list_query({"page": "x", "page_size": "1.5"})
    assert _fields(exc_info.value) == {
        "page": "page 必须是整数",
        "page_size": "page_size 必须是整数",
    }


# -- parse_event_query ---------------------------------------------------


def test_parse_event_query_empty_defaults() -> None:
    query = parse_event_query(QueryParams(""), SHANGHAI)
    assert query == EventQuery(
        occurred_from=None,
        occurred_to=None,
        person_id=None,
        decision=None,
        reasons=(),
        is_stranger=None,
        query=None,
        page=1,
        page_size=20,
        order=EVENT_ORDER_DESC,
    )


def test_parse_event_query_full_filters() -> None:
    params = QueryParams(
        "from=2026-03-01T12:00:00&to=2026-03-01T13:00:00%2B08:00"
        "&person_id=p1&decision=denied&reason=out_of_schedule,stranger&reason=stranger&reason="
        "&is_stranger=TRUE&query=%20&page=3&page_size=50&order=occurred_at_asc"
    )
    query = parse_event_query(params, SHANGHAI)
    assert query.occurred_from == datetime(2026, 3, 1, 4, 0, tzinfo=UTC)
    assert query.occurred_to == datetime(2026, 3, 1, 5, 0, tzinfo=UTC)
    assert query.person_id == "p1"
    assert query.decision == "denied"
    assert query.reasons == ("out_of_schedule", "stranger")
    assert query.is_stranger is True
    assert query.query is None
    assert query.page == 3
    assert query.page_size == 50
    assert query.order == "occurred_at_asc"


@pytest.mark.parametrize(
    ("raw", "expected"), [("true", True), ("1", True), ("false", False), ("0", False)]
)
def test_parse_event_query_is_stranger_variants(raw: str, expected: bool) -> None:
    assert parse_event_query(QueryParams({"is_stranger": raw}), SHANGHAI).is_stranger is expected


def test_parse_event_query_export_ignores_pagination() -> None:
    query = parse_event_query(
        QueryParams("page=5&page_size=1&query=abc"), SHANGHAI, for_export=True
    )
    assert query.page == 1
    assert query.page_size == 20
    assert query.query == "abc"


def test_parse_event_query_collects_errors() -> None:
    with pytest.raises(ValidationAppError) as exc_info:
        parse_event_query(
            QueryParams(
                "from=bad&to=bad&is_stranger=maybe&page=a&page_size=b"
            ),
            SHANGHAI,
        )
    fields = _fields(exc_info.value)
    assert set(fields) == {"from", "to", "is_stranger", "page", "page_size"}
    assert "不是合法的 ISO-8601 时间" in fields["from"]
    assert fields["is_stranger"] == "is_stranger 只能是 true 或 false"
    assert fields["page"] == "page 必须是整数"


def test_parse_event_query_blank_datetime_params_ignored() -> None:
    query = parse_event_query(QueryParams({"from": "  ", "to": "", "decision": "  "}), SHANGHAI)
    assert query.occurred_from is None
    assert query.occurred_to is None
    assert query.decision is None
