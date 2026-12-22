"""Web 层请求解析：JSON 对象、查询参数、人员/时段/登录/改密/事件筛选。

所有校验失败统一抛 ``ValidationAppError``（422，details 为 ``{"fields": {...}}``）；
请求体格式错误抛 ``RequestFormatError``（400）；请求体过大抛 ``PayloadTooLargeError``（413）。
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, tzinfo
from typing import Any

from starlette.datastructures import QueryParams
from starlette.requests import Request

from face_access.application.ports import ScheduleData
from face_access.application.services.errors import ValidationAppError
from face_access.application.services.event_service import EVENT_ORDER_DESC, EventQuery
from face_access.application.services.time_utils import parse_datetime_param, parse_hhmm
from face_access.domain.errors import ValidationError as DomainValidationError
from face_access.domain.permission import MAX_SCHEDULES_PER_PERSON, weekdays_to_mask
from face_access.web.errors import RequestFormatError

#: JSON 请求体大小上限（DESIGN 6.1：JSON ≤ 1MB）
JSON_BODY_LIMIT = 1024 * 1024
#: multipart 请求体在图片上限之外的额外开销（头部、boundary 等）
MULTIPART_OVERHEAD_BYTES = 64 * 1024

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TRUE_VALUES = frozenset({"true", "1"})
_FALSE_VALUES = frozenset({"false", "0"})


@dataclass(frozen=True, slots=True)
class LoginRequest:
    username: str
    password: str


@dataclass(frozen=True, slots=True)
class PasswordChangeRequest:
    old_password: str
    new_password: str


def parse_json_object(body: bytes) -> dict[str, Any]:
    """把请求体字节解析为 JSON 对象；空体/非 UTF-8/非对象抛 ``RequestFormatError``。"""
    if not body or not body.strip():
        raise RequestFormatError("请求体不能为空", code="invalid_json")
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RequestFormatError("请求体必须是 UTF-8 编码的 JSON", code="invalid_json") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RequestFormatError("请求体不是合法的 JSON", code="invalid_json") from exc
    if not isinstance(data, dict):
        raise RequestFormatError("请求体必须是 JSON 对象", code="invalid_json")
    return data


async def read_json_object(request: Request) -> dict[str, Any]:
    """读取并解析 JSON 请求体（≤1MB）。"""
    from face_access.web.body import read_body_limited

    body = await read_body_limited(request, JSON_BODY_LIMIT, code="request_body_too_large")
    return parse_json_object(body)


def _parse_int_query(
    params: Mapping[str, str],
    name: str,
    default: int,
    fields: dict[str, str],
) -> int:
    raw = params.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError:
        fields[name] = f"{name} 必须是整数"
        return default


def _clean_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped != "" else None


def parse_person_list_query(params: Mapping[str, str]) -> dict[str, Any]:
    fields: dict[str, str] = {}
    page = _parse_int_query(params, "page", 1, fields)
    page_size = _parse_int_query(params, "page_size", 20, fields)
    if fields:
        raise ValidationAppError(fields)
    return {
        "query": params.get("query"),
        "status": _clean_optional_text(params.get("status")),
        "page": page,
        "page_size": page_size,
    }


def parse_preview_annotated(params: Mapping[str, str]) -> bool:
    raw = params.get("annotated")
    if raw is None or raw.strip() == "":
        return True
    lowered = raw.strip().lower()
    if lowered in ("1", "true"):
        return True
    if lowered in ("0", "false"):
        return False
    raise ValidationAppError({"annotated": "annotated 只能是 1 或 0"})


def parse_login_request(data: Mapping[str, Any]) -> LoginRequest:
    fields: dict[str, str] = {}
    username = data.get("username")
    password = data.get("password")
    if username is None:
        fields["username"] = "username 不能为空"
    elif not isinstance(username, str):
        fields["username"] = "username 必须是字符串"
    elif not username.strip():
        fields["username"] = "username 不能为空"
    if password is None:
        fields["password"] = "password 不能为空"
    elif not isinstance(password, str):
        fields["password"] = "password 必须是字符串"
    elif password == "":
        fields["password"] = "password 不能为空"
    if fields:
        raise ValidationAppError(fields)
    assert isinstance(username, str) and isinstance(password, str)
    return LoginRequest(username=username.strip(), password=password)


def parse_password_request(data: Mapping[str, Any]) -> PasswordChangeRequest:
    fields: dict[str, str] = {}
    old_password = data.get("old_password")
    new_password = data.get("new_password")
    if old_password is None:
        fields["old_password"] = "old_password 不能为空"
    elif not isinstance(old_password, str):
        fields["old_password"] = "old_password 必须是字符串"
    elif old_password == "":
        fields["old_password"] = "old_password 不能为空"
    if new_password is None:
        fields["new_password"] = "new_password 不能为空"
    elif not isinstance(new_password, str):
        fields["new_password"] = "new_password 必须是字符串"
    elif new_password == "":
        fields["new_password"] = "new_password 不能为空"
    if fields:
        raise ValidationAppError(fields)
    assert isinstance(old_password, str) and isinstance(new_password, str)
    return PasswordChangeRequest(old_password=old_password, new_password=new_password)


def _parse_date_value(value: Any, field: str, fields: dict[str, str]) -> date | None:
    if value is None:
        return None
    if not isinstance(value, str):
        fields[field] = f"{field} 必须是 YYYY-MM-DD 格式的日期或 null"
        return None
    text = value.strip()
    if not _DATE_RE.match(text):
        fields[field] = f"{field} 必须是 YYYY-MM-DD 格式的日期"
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        fields[field] = f"{field} 不是合法的日期"
        return None


def parse_schedules(value: Any) -> list[ScheduleData]:
    """解析时段规则数组为 ``ScheduleData`` 列表；校验失败抛 ``ValidationAppError``。"""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValidationAppError({"schedules": "schedules 必须是数组"})
    if len(value) > MAX_SCHEDULES_PER_PERSON:
        raise ValidationAppError(
            {"schedules": f"单个人员最多允许 {MAX_SCHEDULES_PER_PERSON} 条时段规则"}
        )
    fields: dict[str, str] = {}
    schedules: list[ScheduleData] = []
    for index, raw in enumerate(value):
        prefix = f"schedules[{index}]"
        if not isinstance(raw, dict):
            fields[prefix] = "每条时段规则必须是 JSON 对象"
            continue
        mask: int | None = None
        weekdays_raw = raw.get("weekdays")
        if not isinstance(weekdays_raw, list) or len(weekdays_raw) == 0:
            fields[f"{prefix}.weekdays"] = "weekdays 必须是非空数组（1=周一 … 7=周日）"
        else:
            try:
                mask = weekdays_to_mask(weekdays_raw)
            except DomainValidationError as exc:
                fields[f"{prefix}.weekdays"] = str(exc)

        start_minute, start_error = _parse_time_value(raw.get("start"), "start")
        if start_error is not None:
            fields[f"{prefix}.start"] = start_error
        end_minute, end_error = _parse_time_value(raw.get("end"), "end")
        if end_error is not None:
            fields[f"{prefix}.end"] = end_error

        if (
            mask is not None
            and start_minute is not None
            and end_minute is not None
            and start_error is None
            and end_error is None
        ):
            if start_minute == end_minute:
                fields[f"{prefix}.end"] = "start 与 end 不能相同（时段长度不能为 0）"
            else:
                schedules.append(
                    ScheduleData(
                        weekdays_mask=mask,
                        start_minute=start_minute,
                        end_minute=end_minute,
                    )
                )
    if fields:
        raise ValidationAppError(fields)
    return schedules


def _parse_time_value(value: Any, field: str) -> tuple[int | None, str | None]:
    if value is None:
        return None, f"{field} 不能为空（格式 HH:MM，如 08:00）"
    if not isinstance(value, str):
        return None, f"{field} 必须是 HH:MM 字符串"
    try:
        return parse_hhmm(value, field=field), None
    except ValueError as exc:
        return None, str(exc)


def parse_person_create_request(data: Mapping[str, Any]) -> dict[str, Any]:
    fields: dict[str, str] = {}
    person_no = data.get("person_no")
    if person_no is None:
        fields["person_no"] = "person_no 不能为空"
    elif not isinstance(person_no, str):
        fields["person_no"] = "person_no 必须是字符串"
    elif not person_no.strip():
        fields["person_no"] = "person_no 不能为空"

    name = data.get("name")
    if name is None:
        fields["name"] = "name 不能为空"
    elif not isinstance(name, str):
        fields["name"] = "name 必须是字符串"
    elif not name.strip():
        fields["name"] = "name 不能为空"

    valid_from = _parse_date_value(data.get("valid_from"), "valid_from", fields)
    valid_until = _parse_date_value(data.get("valid_until"), "valid_until", fields)

    note = data.get("note")
    if note is not None and not isinstance(note, str):
        fields["note"] = "note 必须是字符串"

    schedules: list[ScheduleData] = []
    try:
        schedules = parse_schedules(data.get("schedules"))
    except ValidationAppError as exc:
        fields.update(exc.fields)

    if fields:
        raise ValidationAppError(fields)
    assert isinstance(person_no, str) and isinstance(name, str)
    return {
        "person_no": person_no,
        "name": name,
        "valid_from": valid_from,
        "valid_until": valid_until,
        "schedules": schedules,
        "note": note,
    }


def parse_person_update_request(data: Mapping[str, Any]) -> dict[str, Any]:
    """解析 PATCH 请求体：仅返回出现过的字段（schedules 出现即整体替换）。"""
    fields: dict[str, str] = {}
    updates: dict[str, Any] = {}
    if "person_no" in data:
        value = data["person_no"]
        if not isinstance(value, str):
            fields["person_no"] = "person_no 必须是字符串"
        else:
            updates["person_no"] = value
    if "name" in data:
        value = data["name"]
        if not isinstance(value, str):
            fields["name"] = "name 必须是字符串"
        else:
            updates["name"] = value
    if "valid_from" in data:
        updates["valid_from"] = _parse_date_value(data["valid_from"], "valid_from", fields)
    if "valid_until" in data:
        updates["valid_until"] = _parse_date_value(data["valid_until"], "valid_until", fields)
    if "note" in data:
        note = data["note"]
        if note is not None and not isinstance(note, str):
            fields["note"] = "note 必须是字符串"
        else:
            updates["note"] = note
    if "schedules" in data:
        try:
            updates["schedules"] = parse_schedules(data["schedules"])
        except ValidationAppError as exc:
            fields.update(exc.fields)
    if fields:
        raise ValidationAppError(fields)
    return updates


def parse_event_query(
    params: QueryParams,
    tz: tzinfo,
    *,
    for_export: bool = False,
) -> EventQuery:
    """解析事件列表/导出的查询参数为 ``EventQuery``（业务校验由 ``EventService`` 完成）。"""
    fields: dict[str, str] = {}
    occurred_from = None
    raw_from = params.get("from")
    if raw_from is not None and raw_from.strip() != "":
        try:
            occurred_from = parse_datetime_param(raw_from, tz, field="from")
        except ValueError as exc:
            fields["from"] = str(exc)
    occurred_to = None
    raw_to = params.get("to")
    if raw_to is not None and raw_to.strip() != "":
        try:
            occurred_to = parse_datetime_param(raw_to, tz, field="to")
        except ValueError as exc:
            fields["to"] = str(exc)

    person_id = _clean_optional_text(params.get("person_id"))
    decision = _clean_optional_text(params.get("decision"))

    reasons: list[str] = []
    for raw_reason in params.getlist("reason"):
        for piece in raw_reason.split(","):
            code = piece.strip()
            if code and code not in reasons:
                reasons.append(code)

    is_stranger: bool | None = None
    raw_stranger = params.get("is_stranger")
    if raw_stranger is not None and raw_stranger.strip() != "":
        lowered = raw_stranger.strip().lower()
        if lowered in _TRUE_VALUES:
            is_stranger = True
        elif lowered in _FALSE_VALUES:
            is_stranger = False
        else:
            fields["is_stranger"] = "is_stranger 只能是 true 或 false"

    query = params.get("query")
    if query is not None and query.strip() == "":
        query = None

    page = 1
    page_size = 20
    if not for_export:
        page = _parse_int_query(params, "page", 1, fields)
        page_size = _parse_int_query(params, "page_size", 20, fields)

    order = _clean_optional_text(params.get("order")) or EVENT_ORDER_DESC

    if fields:
        raise ValidationAppError(fields)
    return EventQuery(
        occurred_from=occurred_from,
        occurred_to=occurred_to,
        person_id=person_id,
        decision=decision,
        reasons=tuple(reasons),
        is_stranger=is_stranger,
        query=query,
        page=page,
        page_size=page_size,
        order=order,
    )


__all__ = [
    "JSON_BODY_LIMIT",
    "MULTIPART_OVERHEAD_BYTES",
    "LoginRequest",
    "PasswordChangeRequest",
    "parse_event_query",
    "parse_json_object",
    "parse_login_request",
    "parse_password_request",
    "parse_person_create_request",
    "parse_person_list_query",
    "parse_person_update_request",
    "parse_preview_annotated",
    "parse_schedules",
    "read_json_object",
]
