"""通行事件查询、抓拍图读取与 CSV 导出集成测试。"""

from __future__ import annotations

import csv
import io
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from web_helpers import (
    ORIGIN,
    WebTestApp,
    authenticate,
    create_person,
    create_web_client,
)

from face_access.application.ports import AccessEventCreate, MediaStoreError

BASE_UTC = datetime(2026, 3, 1, 4, 0, tzinfo=UTC)  # 本地（Asia/Shanghai）12:00:00

SUMMARY_KEYS = {
    "id",
    "occurred_at",
    "person_id",
    "person_no",
    "person_name",
    "is_stranger",
    "decision",
    "decision_reason",
    "similarity",
    "face_count",
    "snapshot_url",
    "snapshot_status",
}
DETAIL_EXTRA_KEYS = {"threshold_snapshot", "track_id", "created_at"}


@pytest.fixture
def web(tmp_path: Path, write_config) -> WebTestApp:
    app = create_web_client(tmp_path, write_config)
    authenticate(app.client)
    try:
        yield app
    finally:
        app.close()


def _insert_event(
    web: WebTestApp,
    event_id: str,
    occurred_at: datetime,
    *,
    person: dict[str, Any] | None = None,
    decision: str = "allowed",
    reason: str = "allowed",
    similarity: float | None = 0.9123,
    threshold_snapshot: float = 0.45,
    face_count: int = 1,
    track_id: int | None = None,
    snapshot_path: str | None = None,
    snapshot_status: str = "stored",
    created_at: datetime | None = None,
) -> None:
    web.components.repos.event.insert(
        AccessEventCreate(
            id=event_id,
            occurred_at=occurred_at,
            person_id=person["id"] if person else None,
            person_no_snapshot=person["person_no"] if person else None,
            person_name_snapshot=person["name"] if person else None,
            decision=decision,
            decision_reason=reason,
            similarity=similarity,
            threshold_snapshot=threshold_snapshot,
            face_count=face_count,
            track_id=track_id,
            snapshot_path=snapshot_path,
            snapshot_status=snapshot_status,
            created_at=created_at,
        )
    )


def _assert_error(resp, *, status: int, code: str) -> dict:
    assert resp.status_code == status, resp.text
    error = resp.json()["error"]
    assert error["code"] == code
    assert error["request_id"] == resp.headers["X-Request-Id"]
    return error


def _make_person(web: WebTestApp, person_no: str = "P001", name: str = "张三") -> dict:
    resp = create_person(web.client, person_no=person_no, name=name, headers={"Origin": ORIGIN})
    assert resp.status_code == 201, resp.text
    return resp.json()


# ---------------------------------------------------------------------------
# 列表与筛选
# ---------------------------------------------------------------------------
def test_events_list_default_order_and_shape(web: WebTestApp) -> None:
    person = _make_person(web)
    _insert_event(
        web,
        "e-stored",
        BASE_UTC,
        person=person,
        snapshot_path="snapshots/2026/03/01/e-stored.jpg",
        track_id=7,
        created_at=BASE_UTC,
    )
    _insert_event(
        web, "e-expired", datetime(2026, 3, 1, 3, 0, tzinfo=UTC), snapshot_status="expired"
    )
    _insert_event(
        web,
        "e-stored-nopath",
        datetime(2026, 3, 1, 2, 0, tzinfo=UTC),
        person=person,
        snapshot_path=None,
        snapshot_status="stored",
    )
    _insert_event(web, "e-older", datetime(2026, 3, 1, 1, 0, tzinfo=UTC), person=person)

    resp = web.client.get("/api/events")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert set(body.keys()) == {"items", "total", "page", "page_size"}
    assert body["total"] == 4
    assert body["page"] == 1
    assert body["page_size"] == 20
    assert [item["id"] for item in body["items"]] == [
        "e-stored",
        "e-expired",
        "e-stored-nopath",
        "e-older",
    ]
    first = body["items"][0]
    assert set(first.keys()) == SUMMARY_KEYS
    assert first == {
        "id": "e-stored",
        "occurred_at": "2026-03-01T12:00:00+08:00",
        "person_id": person["id"],
        "person_no": "P001",
        "person_name": "张三",
        "is_stranger": False,
        "decision": "allowed",
        "decision_reason": "allowed",
        "similarity": 0.9123,
        "face_count": 1,
        "snapshot_url": "/api/events/e-stored/snapshot",
        "snapshot_status": "stored",
    }
    by_id = {item["id"]: item for item in body["items"]}
    # 过期/未存抓拍图不返回 URL
    assert by_id["e-expired"]["snapshot_url"] is None
    assert by_id["e-expired"]["person_id"] is None
    assert by_id["e-expired"]["is_stranger"] is True
    assert by_id["e-expired"]["person_no"] is None
    assert by_id["e-expired"]["person_name"] is None
    assert by_id["e-stored-nopath"]["snapshot_url"] is None
    assert by_id["e-older"]["snapshot_url"] is None


def test_events_list_uses_snapshot_fields_without_join(web: WebTestApp) -> None:
    person = _make_person(web, person_no="OLD-1", name="旧名字")
    _insert_event(web, "e1", BASE_UTC, person=person)

    # 修改人员编号/姓名后，事件仍展示当时的快照字段
    patch = web.client.patch(
        f"/api/persons/{person['id']}",
        json={"person_no": "NEW-1", "name": "新名字"},
        headers={"Origin": ORIGIN},
    )
    assert patch.status_code == 200, patch.text

    item = web.client.get("/api/events").json()["items"][0]
    assert item["person_no"] == "OLD-1"
    assert item["person_name"] == "旧名字"
    # 按旧快照编号查询可命中，按新编号不命中
    assert web.client.get("/api/events", params={"query": "OLD-1"}).json()["total"] == 1
    assert web.client.get("/api/events", params={"query": "NEW-1"}).json()["total"] == 0


def test_events_time_range_local_and_utc(web: WebTestApp) -> None:
    for hour, eid in ((1, "e1"), (2, "e2"), (3, "e3"), (4, "e4")):
        _insert_event(web, eid, datetime(2026, 3, 1, hour, 0, tzinfo=UTC))

    # naive 时间按配置本地时区（Asia/Shanghai = UTC+8）解释；from 含、to 不含
    resp = web.client.get(
        "/api/events", params={"from": "2026-03-01T10:00:00", "to": "2026-03-01T11:00:00"}
    )
    assert resp.status_code == 200
    assert [i["id"] for i in resp.json()["items"]] == ["e2"]

    # 带时区偏移的参数按原值解释
    resp = web.client.get(
        "/api/events",
        params={"from": "2026-03-01T02:00:00Z", "to": "2026-03-01T12:00:00+08:00"},
    )
    assert [i["id"] for i in resp.json()["items"]] == ["e3", "e2"]

    # 仅 from
    resp = web.client.get("/api/events", params={"from": "2026-03-01T11:00:00+08:00"})
    assert [i["id"] for i in resp.json()["items"]] == ["e4", "e3"]

    # 仅 to
    resp = web.client.get("/api/events", params={"to": "2026-03-01T10:00:00+08:00"})
    assert [i["id"] for i in resp.json()["items"]] == ["e1"]


def test_events_filters(web: WebTestApp) -> None:
    alice = _make_person(web, person_no="A100", name="Alice王")
    bob = _make_person(web, person_no="B200", name="Bob李")

    _insert_event(web, "e-alice-allow", datetime(2026, 3, 1, 1, tzinfo=UTC), person=alice)
    _insert_event(
        web,
        "e-alice-out",
        datetime(2026, 3, 1, 2, tzinfo=UTC),
        person=alice,
        decision="denied",
        reason="out_of_schedule",
        similarity=0.8,
    )
    _insert_event(
        web,
        "e-bob-disabled",
        datetime(2026, 3, 1, 3, tzinfo=UTC),
        person=bob,
        decision="denied",
        reason="person_disabled",
        similarity=None,
    )
    _insert_event(
        web,
        "e-stranger",
        datetime(2026, 3, 1, 4, tzinfo=UTC),
        decision="denied",
        reason="stranger",
        similarity=None,
        face_count=2,
    )

    def ids(**params: Any) -> list[str]:
        resp = web.client.get("/api/events", params=params)
        assert resp.status_code == 200, resp.text
        return [item["id"] for item in resp.json()["items"]]

    assert ids(person_id=alice["id"]) == ["e-alice-out", "e-alice-allow"]
    assert ids(decision="denied") == ["e-stranger", "e-bob-disabled", "e-alice-out"]
    assert ids(decision="allowed") == ["e-alice-allow"]
    assert ids(reason="out_of_schedule") == ["e-alice-out"]
    # reason 多选：重复参数与逗号分隔都支持
    assert ids(reason=["out_of_schedule", "person_disabled"]) == ["e-bob-disabled", "e-alice-out"]
    assert ids(reason="out_of_schedule,stranger") == ["e-stranger", "e-alice-out"]
    assert ids(is_stranger="true") == ["e-stranger"]
    assert ids(is_stranger="false") == ["e-bob-disabled", "e-alice-out", "e-alice-allow"]
    # query 模糊且大小写不敏感
    assert ids(query="a100") == ["e-alice-out", "e-alice-allow"]
    assert ids(query="王") == ["e-alice-out", "e-alice-allow"]
    assert ids(query="bob") == ["e-bob-disabled"]
    assert ids(query="  alice  ") == ["e-alice-out", "e-alice-allow"]
    # 空 query 视为不筛选
    assert len(ids(query="")) == 4
    # LIKE 通配符被转义，不会匹配全部
    assert ids(query="%") == []
    assert ids(query="_") == []
    # 组合筛选
    assert ids(decision="denied", reason=["stranger", "person_disabled"]) == [
        "e-stranger",
        "e-bob-disabled",
    ]
    assert ids(person_id=alice["id"], decision="denied") == ["e-alice-out"]
    assert ids(person_id=alice["id"], is_stranger="true") == []


def test_events_pagination_and_order(web: WebTestApp) -> None:
    for index in range(5):
        _insert_event(
            web,
            f"e{index}",
            datetime(2026, 3, 1, index, tzinfo=UTC),
            person=None,
            reason="stranger",
        )

    def page(**params: Any) -> dict:
        resp = web.client.get("/api/events", params=params)
        assert resp.status_code == 200, resp.text
        return resp.json()

    desc1 = page(page=1, page_size=2)
    assert desc1["total"] == 5
    assert desc1["page"] == 1
    assert desc1["page_size"] == 2
    assert [i["id"] for i in desc1["items"]] == ["e4", "e3"]
    assert [i["id"] for i in page(page=2, page_size=2)["items"]] == ["e2", "e1"]
    assert [i["id"] for i in page(page=3, page_size=2)["items"]] == ["e0"]
    beyond = page(page=4, page_size=2)
    assert beyond["items"] == []
    assert beyond["total"] == 5

    # 升序分页（跨页边界）
    assert [i["id"] for i in page(order="occurred_at_asc", page=1, page_size=2)["items"]] == [
        "e0",
        "e1",
    ]
    assert [i["id"] for i in page(order="occurred_at_asc", page=2, page_size=2)["items"]] == [
        "e2",
        "e3",
    ]
    assert [i["id"] for i in page(order="occurred_at_asc", page=3, page_size=2)["items"]] == [
        "e4",
    ]
    assert page(order="occurred_at_asc", page=4, page_size=2)["items"] == []

    # 升序 + 筛选
    asc = page(order="occurred_at_asc", page=1, page_size=2, decision="allowed")
    assert asc["total"] == 5
    assert [i["id"] for i in asc["items"]] == ["e0", "e1"]

    # 空结果集
    empty = page(query="none-such")
    assert empty == {"items": [], "total": 0, "page": 1, "page_size": 20}


@pytest.mark.parametrize(
    ("params", "field"),
    [
        ({"page": "0"}, "page"),
        ({"page": "-1"}, "page"),
        ({"page": "abc"}, "page"),
        ({"page_size": "0"}, "page_size"),
        ({"page_size": "201"}, "page_size"),
        ({"page_size": "x"}, "page_size"),
        ({"decision": "maybe"}, "decision"),
        ({"reason": "unknown_reason"}, "reason"),
        ({"reason": "allowed,bogus"}, "reason"),
        ({"order": "name"}, "order"),
        ({"from": "not-a-date"}, "from"),
        ({"to": "2026/03/01"}, "to"),
        ({"is_stranger": "maybe"}, "is_stranger"),
        ({"from": "2026-03-02T00:00:00+08:00", "to": "2026-03-01T00:00:00+08:00"}, "from"),
    ],
)
def test_events_list_validation_errors(
    web: WebTestApp, params: dict[str, str], field: str
) -> None:
    resp = web.client.get("/api/events", params=params)
    error = _assert_error(resp, status=422, code="validation_error")
    assert field in error["details"]["fields"]


def test_events_requires_auth(tmp_path: Path, write_config) -> None:
    web = create_web_client(tmp_path, write_config)
    try:
        for path in ("/api/events", "/api/events/e1", "/api/events/export.csv"):
            resp = web.client.get(path)
            _assert_error(resp, status=401, code="unauthenticated")
    finally:
        web.close()


# ---------------------------------------------------------------------------
# 详情
# ---------------------------------------------------------------------------
def test_event_detail(web: WebTestApp) -> None:
    person = _make_person(web)
    _insert_event(
        web,
        "e1",
        BASE_UTC,
        person=person,
        track_id=42,
        threshold_snapshot=0.55,
        snapshot_path="snapshots/e1.jpg",
        created_at=datetime(2026, 3, 1, 4, 0, 5, tzinfo=UTC),
    )
    resp = web.client.get("/api/events/e1")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == SUMMARY_KEYS | DETAIL_EXTRA_KEYS
    assert body["threshold_snapshot"] == 0.55
    assert body["track_id"] == 42
    assert body["created_at"] == "2026-03-01T12:00:05+08:00"
    assert body["snapshot_url"] == "/api/events/e1/snapshot"


def test_event_detail_not_found(web: WebTestApp) -> None:
    error = _assert_error(web.client.get("/api/events/missing"), status=404, code="not_found")
    assert "不存在" in error["message"]


# ---------------------------------------------------------------------------
# 抓拍图
# ---------------------------------------------------------------------------
def test_snapshot_returns_jpeg(web: WebTestApp) -> None:
    from web_helpers import make_jpeg

    data = make_jpeg(64, 48)
    web.components.media.write_bytes("snapshots/e1.jpg", data)
    _insert_event(web, "e1", BASE_UTC, snapshot_path="snapshots/e1.jpg")

    resp = web.client.get("/api/events/e1/snapshot")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/jpeg"
    assert resp.headers["cache-control"] == "private, max-age=3600"
    assert resp.content == data


def test_snapshot_missing_file_marks_event_missing(web: WebTestApp) -> None:
    _insert_event(web, "e1", BASE_UTC, snapshot_path="snapshots/gone.jpg")
    resp = web.client.get("/api/events/e1/snapshot")
    error = _assert_error(resp, status=404, code="snapshot_unavailable")
    assert "缺失" in error["message"]
    record = web.components.repos.event.get("e1")
    assert record is not None
    assert record.snapshot_status == "missing"


def test_snapshot_expired_and_not_stored(web: WebTestApp) -> None:
    _insert_event(
        web, "e-expired", BASE_UTC, snapshot_path="snapshots/x.jpg", snapshot_status="expired"
    )
    error = _assert_error(
        web.client.get("/api/events/e-expired/snapshot"), status=404, code="snapshot_unavailable"
    )
    assert "保留期" in error["message"]

    _insert_event(web, "e-missing", BASE_UTC, snapshot_status="missing")
    error = _assert_error(
        web.client.get("/api/events/e-missing/snapshot"), status=404, code="snapshot_unavailable"
    )
    assert "缺失" in error["message"]

    _insert_event(web, "e-nopath", BASE_UTC, snapshot_path=None, snapshot_status="stored")
    error = _assert_error(
        web.client.get("/api/events/e-nopath/snapshot"), status=404, code="snapshot_unavailable"
    )
    assert error["code"] == "snapshot_unavailable"

    # 不存在的事件 → 普通 404
    error = _assert_error(web.client.get("/api/events/nope/snapshot"), status=404, code="not_found")
    assert "不存在" in error["message"]


def test_snapshot_media_store_error_returns_500(
    web: WebTestApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    web.components.media.write_bytes("snapshots/e1.jpg", b"x")
    _insert_event(web, "e1", BASE_UTC, snapshot_path="snapshots/e1.jpg")

    def broken_read(path: str) -> bytes:
        raise MediaStoreError("磁盘读取失败")

    monkeypatch.setattr(web.components.media, "read_bytes", broken_read)
    error = _assert_error(
        web.client.get("/api/events/e1/snapshot"), status=500, code="internal_error"
    )
    assert error["message"] == "读取抓拍图失败"


# ---------------------------------------------------------------------------
# CSV 导出
# ---------------------------------------------------------------------------
def _parse_csv(resp) -> list[list[str]]:
    text = resp.content.decode("utf-8-sig")
    return list(csv.reader(io.StringIO(text)))


def test_events_export_csv(web: WebTestApp) -> None:
    person = _make_person(web, person_no="P001", name="张三")
    _insert_event(
        web,
        "e1",
        datetime(2026, 3, 1, 1, tzinfo=UTC),
        person=person,
        similarity=0.98765,
        face_count=1,
    )
    _insert_event(
        web,
        "e2",
        datetime(2026, 3, 1, 2, tzinfo=UTC),
        person=person,
        decision="denied",
        reason="out_of_schedule",
        similarity=None,
        face_count=2,
    )
    _insert_event(
        web,
        "e3",
        datetime(2026, 3, 1, 3, tzinfo=UTC),
        decision="denied",
        reason="stranger",
        similarity=None,
    )
    _insert_event(
        web,
        "e4",
        datetime(2026, 3, 1, 4, tzinfo=UTC),
        decision="denied",
        reason="custom_reason",
        similarity=0.5,
    )

    resp = web.client.get("/api/events/export.csv")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "text/csv; charset=utf-8"
    assert (
        resp.headers["content-disposition"]
        == 'attachment; filename="events_20260301_120000.csv"'
    )
    assert resp.headers["cache-control"] == "no-store"
    assert resp.content.startswith(b"\xef\xbb\xbf")

    rows = _parse_csv(resp)
    assert rows[0] == [
        "发生时间",
        "人员编号",
        "姓名",
        "是否陌生人",
        "决策",
        "原因说明(中文)",
        "原因码",
        "相似度",
        "画面人数",
    ]
    assert len(rows) == 5
    # 按发生时间升序（与列表默认倒序相反）
    assert rows[1][0] == "2026-03-01T09:00:00+08:00"
    assert rows[1][1:9] == ["P001", "张三", "否", "允许", "允许通行", "allowed", "0.9877", "1"]
    assert rows[2][0] == "2026-03-01T10:00:00+08:00"
    assert rows[2][1:9] == [
        "P001",
        "张三",
        "否",
        "拒绝",
        "不在允许通行时段",
        "out_of_schedule",
        "",
        "2",
    ]
    assert rows[3][1:9] == ["", "", "是", "拒绝", "未登记陌生人", "stranger", "", "1"]
    # 未知原因码回退为原始码
    assert rows[4][5:7] == ["custom_reason", "custom_reason"]
    assert rows[4][7] == "0.5000"
    assert rows[4][0] == "2026-03-01T12:00:00+08:00"


def test_events_export_csv_applies_filters_and_ignores_paging(web: WebTestApp) -> None:
    person = _make_person(web)
    for index in range(3):
        _insert_event(
            web,
            f"e{index}",
            datetime(2026, 3, 1, index + 1, tzinfo=UTC),
            person=person if index != 1 else None,
            decision="allowed" if index == 0 else "denied",
            reason="allowed" if index == 0 else "stranger",
        )

    # 分页参数被忽略，仍导出全部匹配行
    resp = web.client.get("/api/events/export.csv", params={"page": 99, "page_size": 1})
    assert len(_parse_csv(resp)) == 4

    resp = web.client.get("/api/events/export.csv", params={"decision": "denied"})
    rows = _parse_csv(resp)
    assert [r[6] for r in rows[1:]] == ["stranger", "stranger"]

    resp = web.client.get(
        "/api/events/export.csv",
        params={"from": "2026-03-01T10:00:00", "to": "2026-03-01T11:30:00"},
    )
    rows = _parse_csv(resp)
    assert [r[0] for r in rows[1:]] == [
        "2026-03-01T10:00:00+08:00",
        "2026-03-01T11:00:00+08:00",
    ]


def test_events_export_csv_formula_injection_guard(web: WebTestApp) -> None:
    person = _make_person(web, person_no="=1+1", name="+cmd|' /C calc'!A0")
    _insert_event(web, "e1", datetime(2026, 3, 1, 1, tzinfo=UTC), person=person)
    other = _make_person(web, person_no="-2+3", name="@SUM(A1:A2)")
    _insert_event(web, "e2", datetime(2026, 3, 1, 2, tzinfo=UTC), person=other)

    rows = _parse_csv(web.client.get("/api/events/export.csv"))
    assert rows[1][1] == "'=1+1"
    assert rows[1][2] == "'+cmd|' /C calc'!A0"
    assert rows[2][1] == "'-2+3"
    assert rows[2][2] == "'@SUM(A1:A2)"


def test_events_export_csv_empty_still_has_header(web: WebTestApp) -> None:
    resp = web.client.get("/api/events/export.csv")
    assert resp.status_code == 200
    rows = _parse_csv(resp)
    assert len(rows) == 1
    assert rows[0][0] == "发生时间"


def test_events_export_validation_error_returns_422(web: WebTestApp) -> None:
    resp = web.client.get("/api/events/export.csv", params={"decision": "bad"})
    error = _assert_error(resp, status=422, code="validation_error")
    assert "decision" in error["details"]["fields"]


def test_events_export_audit_log_without_sensitive_data(
    web: WebTestApp, caplog: pytest.LogCaptureFixture
) -> None:
    person = _make_person(web)
    _insert_event(web, "e1", datetime(2026, 3, 1, 1, tzinfo=UTC), person=person)
    _insert_event(
        web,
        "e2",
        datetime(2026, 3, 1, 2, tzinfo=UTC),
        person=person,
        decision="denied",
        reason="stranger",
    )
    with caplog.at_level(logging.INFO, logger="face_access.event"):
        resp = web.client.get(
            "/api/events/export.csv", params={"decision": "denied", "is_stranger": "false"}
        )
    assert resp.status_code == 200
    records = [r for r in caplog.records if getattr(r, "event", None) == "events_exported"]
    assert len(records) == 1
    record = records[0]
    assert record.row_count == 1
    assert record.decision == "denied"
    assert record.is_stranger is False
    assert record.has_person_id is False
    assert record.reason_count == 0
    assert record.has_query is False
    assert record.has_occurred_from is False
    assert record.has_occurred_to is False
    # 不记录筛选内容与任何凭据
    serialized = {key: value for key, value in record.__dict__.items() if not key.startswith("_")}
    assert "password" not in serialized
    assert "token" not in serialized
    assert "cookie" not in serialized
