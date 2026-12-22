"""人员 CRUD、通行时段、启停与底库版本通知集成测试。"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from web_helpers import (
    ORIGIN,
    ORIGIN_HEADERS,
    WebTestApp,
    authenticate,
    create_person,
    create_web_client,
)


@pytest.fixture
def web(tmp_path: Path, write_config) -> WebTestApp:
    app = create_web_client(tmp_path, write_config)
    authenticate(app.client)
    try:
        yield app
    finally:
        app.close()


def _assert_error(resp, *, status: int, code: str) -> dict:
    assert resp.status_code == status, resp.text
    error = resp.json()["error"]
    assert error["code"] == code
    assert error["request_id"] == resp.headers["X-Request-Id"]
    return error


def test_create_person_with_schedules_and_gallery_reload(web: WebTestApp) -> None:
    version_before = web.components.repos.gallery_state.get_version()
    resp = create_person(
        web.client,
        person_no="P001",
        name="张三",
        valid_from="2026-01-01",
        valid_until="2026-12-31",
        note="前台",
        schedules=[
            {"weekdays": [1, 3, 5], "start": "08:00", "end": "18:00"},
            {"weekdays": [6, 7], "start": "22:00", "end": "06:00"},
        ],
        headers=ORIGIN_HEADERS,
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["id"]
    assert body["person_no"] == "P001"
    assert body["name"] == "张三"
    assert body["status"] == "active"
    assert body["valid_from"] == "2026-01-01"
    assert body["valid_until"] == "2026-12-31"
    assert body["note"] == "前台"
    assert body["schedules"] == [
        {"weekdays": [1, 3, 5], "start": "08:00", "end": "18:00"},
        {"weekdays": [6, 7], "start": "22:00", "end": "06:00"},
    ]
    assert body["faces"] == []
    assert body["schedule_count"] == 2
    assert body["template_count"] == 0
    assert body["usable_template_count"] == 0
    assert body["created_at"] == "2026-03-01T12:00:00+08:00"
    assert body["updated_at"] == "2026-03-01T12:00:00+08:00"
    assert body["disabled_at"] is None
    assert body["gallery_reloaded"] is True

    # 底库版本递增并通知推理服务重载
    assert web.components.repos.gallery_state.get_version() == version_before + 1
    assert web.inference.reload_calls == 1

    # 持久化：时段规则写入数据库
    schedules = web.components.repos.person.list_schedules(body["id"])
    assert [(s.weekdays_mask, s.start_minute, s.end_minute) for s in schedules] == [
        (0b0010101, 8 * 60, 18 * 60),
        (0b1100000, 22 * 60, 6 * 60),
    ]


def test_create_person_minimal_defaults(web: WebTestApp) -> None:
    resp = create_person(web.client, person_no="P002", name="李四", headers=ORIGIN_HEADERS)
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["schedules"] == []
    assert body["valid_from"] is None
    assert body["valid_until"] is None
    assert body["note"] is None
    assert body["status"] == "active"


def test_create_person_duplicate_person_no_conflict(web: WebTestApp) -> None:
    assert (
        create_person(web.client, person_no="DUP", name="甲", headers=ORIGIN_HEADERS).status_code
        == 201
    )
    version_before = web.components.repos.gallery_state.get_version()
    resp = create_person(web.client, person_no="DUP", name="乙", headers=ORIGIN_HEADERS)
    _assert_error(resp, status=409, code="person_no_conflict")
    # 冲突不递增版本、不触发重载
    assert web.components.repos.gallery_state.get_version() == version_before
    assert web.inference.reload_calls == 1


@pytest.mark.parametrize(
    ("payload", "field"),
    [
        ({}, "person_no"),
        ({"person_no": "  ", "name": "甲"}, "person_no"),
        ({"person_no": "P1", "name": ""}, "name"),
        ({"person_no": "P1", "name": "甲", "valid_from": "2026/01/01"}, "valid_from"),
        ({"person_no": "P1", "name": "甲", "valid_until": "2026-13-40"}, "valid_until"),
        (
            {
                "person_no": "P1",
                "name": "甲",
                "valid_from": "2026-05-01",
                "valid_until": "2026-04-01",
            },
            "valid_until",
        ),
        ({"person_no": "P1", "name": "甲", "schedules": "bad"}, "schedules"),
        (
            {
                "person_no": "P1",
                "name": "甲",
                "schedules": [{"weekdays": [0], "start": "08:00", "end": "09:00"}],
            },
            "schedules[0].weekdays",
        ),
        (
            {
                "person_no": "P1",
                "name": "甲",
                "schedules": [{"weekdays": [], "start": "08:00", "end": "09:00"}],
            },
            "schedules[0].weekdays",
        ),
        (
            {
                "person_no": "P1",
                "name": "甲",
                "schedules": [{"weekdays": [1], "start": "08:00", "end": "08:00"}],
            },
            "schedules[0].end",
        ),
        (
            {
                "person_no": "P1",
                "name": "甲",
                "schedules": [{"weekdays": [1], "start": "24:00", "end": "09:00"}],
            },
            "schedules[0].start",
        ),
        (
            {
                "person_no": "P1",
                "name": "甲",
                "schedules": [{"weekdays": [1], "start": "8:00", "end": "09:00"}],
            },
            "schedules[0].start",
        ),
        ({"person_no": "x" * 33, "name": "甲"}, "person_no"),
        ({"person_no": "P1", "name": "甲" * 65}, "name"),
        ({"person_no": "P1", "name": "甲", "note": "n" * 256}, "note"),
    ],
)
def test_create_person_validation_errors(web: WebTestApp, payload: dict, field: str) -> None:
    version_before = web.components.repos.gallery_state.get_version()
    resp = web.client.post("/api/persons", json=payload, headers=ORIGIN_HEADERS)
    error = _assert_error(resp, status=422, code="validation_error")
    assert field in error["details"]["fields"]
    assert web.components.repos.gallery_state.get_version() == version_before


def test_schedules_max_50(web: WebTestApp) -> None:
    ok = [{"weekdays": [1], "start": "08:00", "end": "09:00"}] * 50
    resp = create_person(
        web.client, person_no="P50", name="甲", schedules=ok, headers=ORIGIN_HEADERS
    )
    assert resp.status_code == 201, resp.text
    assert resp.json()["schedule_count"] == 50

    too_many = [{"weekdays": [1], "start": "08:00", "end": "09:00"}] * 51
    resp = create_person(
        web.client, person_no="P51", name="乙", schedules=too_many, headers=ORIGIN_HEADERS
    )
    error = _assert_error(resp, status=422, code="validation_error")
    assert "schedules" in error["details"]["fields"]


def test_list_persons_pagination_filter_and_counts(web: WebTestApp) -> None:
    ids = {}
    for no, name in [("A001", "张三"), ("A002", "张四"), ("B001", "李五")]:
        resp = create_person(web.client, person_no=no, name=name, headers=ORIGIN_HEADERS)
        assert resp.status_code == 201
        ids[no] = resp.json()["id"]

    # 停用其中一个
    disabled = web.client.post(f"/api/persons/{ids['B001']}/disable", headers=ORIGIN_HEADERS)
    assert disabled.status_code == 200

    page1 = web.client.get("/api/persons", params={"page": 1, "page_size": 2})
    assert page1.status_code == 200, page1.text
    body = page1.json()
    assert body["total"] == 3
    assert body["page"] == 1
    assert body["page_size"] == 2
    assert len(body["items"]) == 2
    item = body["items"][0]
    assert set(item) == {
        "id",
        "person_no",
        "name",
        "status",
        "valid_from",
        "valid_until",
        "note",
        "schedule_count",
        "template_count",
        "usable_template_count",
        "created_at",
        "updated_at",
        "disabled_at",
    }

    page2 = web.client.get("/api/persons", params={"page": 2, "page_size": 2}).json()
    assert len(page2["items"]) == 1
    assert {i["id"] for i in body["items"] + page2["items"]} == set(ids.values())

    # 关键字筛选（编号或姓名）
    q = web.client.get("/api/persons", params={"query": "张"}).json()
    assert q["total"] == 2
    assert {i["person_no"] for i in q["items"]} == {"A001", "A002"}
    q = web.client.get("/api/persons", params={"query": "b001"}).json()
    assert q["total"] == 1
    assert q["items"][0]["person_no"] == "B001"

    # 状态筛选
    disabled = web.client.get("/api/persons", params={"status": "disabled"}).json()
    assert disabled["total"] == 1
    assert disabled["items"][0]["status"] == "disabled"
    assert disabled["items"][0]["disabled_at"] is not None
    active = web.client.get("/api/persons", params={"status": "active"}).json()
    assert active["total"] == 2

    # 非法筛选参数
    _assert_error(
        web.client.get("/api/persons", params={"status": "deleted"}),
        status=422,
        code="validation_error",
    )
    _assert_error(
        web.client.get("/api/persons", params={"page": "abc"}),
        status=422,
        code="validation_error",
    )
    _assert_error(
        web.client.get("/api/persons", params={"page_size": "0"}),
        status=422,
        code="validation_error",
    )
    _assert_error(
        web.client.get("/api/persons", params={"page_size": "201"}),
        status=422,
        code="validation_error",
    )


def test_get_person_detail_and_not_found(web: WebTestApp) -> None:
    created = create_person(
        web.client,
        person_no="P010",
        name="王五",
        schedules=[{"weekdays": [1, 2], "start": "09:00", "end": "17:30"}],
        headers=ORIGIN_HEADERS,
    ).json()

    detail = web.client.get(f"/api/persons/{created['id']}")
    assert detail.status_code == 200
    body = detail.json()
    assert body["id"] == created["id"]
    assert body["schedules"] == [{"weekdays": [1, 2], "start": "09:00", "end": "17:30"}]
    assert body["faces"] == []
    assert "gallery_reloaded" not in body

    _assert_error(
        web.client.get("/api/persons/missing-id"), status=404, code="not_found"
    )


def test_patch_person_updates_fields_and_replaces_schedules(web: WebTestApp) -> None:
    created = create_person(
        web.client,
        person_no="P020",
        name="赵六",
        note="原备注",
        valid_from="2026-01-01",
        valid_until="2026-06-30",
        schedules=[
            {"weekdays": [1], "start": "08:00", "end": "12:00"},
            {"weekdays": [2], "start": "13:00", "end": "18:00"},
        ],
        headers=ORIGIN_HEADERS,
    ).json()
    person_id = created["id"]
    version_before = web.components.repos.gallery_state.get_version()

    # 仅改姓名，其余字段（含时段）保持不变
    resp = web.client.patch(
        f"/api/persons/{person_id}", json={"name": "赵六改"}, headers=ORIGIN_HEADERS
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["name"] == "赵六改"
    assert body["note"] == "原备注"
    assert body["valid_from"] == "2026-01-01"
    assert body["schedule_count"] == 2
    assert body["gallery_reloaded"] is True
    assert web.components.repos.gallery_state.get_version() == version_before + 1

    # schedules 出现即整体替换；valid_until/note 置 null 清空
    resp = web.client.patch(
        f"/api/persons/{person_id}",
        json={
            "schedules": [{"weekdays": [7], "start": "10:00", "end": "11:00"}],
            "valid_until": None,
            "note": None,
            "valid_from": None,
        },
        headers=ORIGIN_HEADERS,
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["schedules"] == [{"weekdays": [7], "start": "10:00", "end": "11:00"}]
    assert body["schedule_count"] == 1
    assert body["valid_until"] is None
    assert body["valid_from"] is None
    assert body["note"] is None
    stored = web.components.repos.person.list_schedules(person_id)
    assert [(s.weekdays_mask, s.start_minute, s.end_minute) for s in stored] == [
        (1 << 6, 600, 660)
    ]

    # schedules 传空数组 → 清空所有时段
    resp = web.client.patch(
        f"/api/persons/{person_id}", json={"schedules": []}, headers=ORIGIN_HEADERS
    )
    assert resp.status_code == 200
    assert resp.json()["schedules"] == []
    assert web.components.repos.person.list_schedules(person_id) == []


def test_patch_person_validation_conflict_and_not_found(web: WebTestApp) -> None:
    first = create_person(web.client, person_no="C001", name="甲", headers=ORIGIN_HEADERS).json()
    create_person(web.client, person_no="C002", name="乙", headers=ORIGIN_HEADERS)

    # person_no 冲突
    resp = web.client.patch(
        f"/api/persons/{first['id']}", json={"person_no": "C002"}, headers=ORIGIN_HEADERS
    )
    _assert_error(resp, status=409, code="person_no_conflict")

    # 校验失败
    _assert_error(
        web.client.patch(
            f"/api/persons/{first['id']}", json={"name": ""}, headers=ORIGIN_HEADERS
        ),
        status=422,
        code="validation_error",
    )
    _assert_error(
        web.client.patch(
            f"/api/persons/{first['id']}",
            json={"schedules": [{"weekdays": [1], "start": "10:00", "end": "10:00"}]},
            headers=ORIGIN_HEADERS,
        ),
        status=422,
        code="validation_error",
    )
    _assert_error(
        web.client.patch(
            f"/api/persons/{first['id']}",
            json={"valid_until": "not-a-date"},
            headers=ORIGIN_HEADERS,
        ),
        status=422,
        code="validation_error",
    )

    # 不存在
    _assert_error(
        web.client.patch("/api/persons/nope", json={"name": "x"}, headers=ORIGIN_HEADERS),
        status=404,
        code="not_found",
    )

    # 空 PATCH 视为无变化，返回 200
    resp = web.client.patch(f"/api/persons/{first['id']}", json={}, headers=ORIGIN_HEADERS)
    assert resp.status_code == 200
    assert resp.json()["person_no"] == "C001"


def test_disable_enable_person_idempotent(web: WebTestApp) -> None:
    version_before = web.components.repos.gallery_state.get_version()
    created = create_person(
        web.client, person_no="S001", name="启停", headers=ORIGIN_HEADERS
    ).json()
    person_id = created["id"]
    assert web.components.repos.gallery_state.get_version() == version_before + 1
    assert web.inference.reload_calls == 1

    resp = web.client.post(f"/api/persons/{person_id}/disable", headers=ORIGIN_HEADERS)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "disabled"
    assert body["disabled_at"] == "2026-03-01T12:00:00+08:00"
    assert body["gallery_reloaded"] is True
    assert web.components.repos.gallery_state.get_version() == version_before + 2
    assert web.inference.reload_calls == 2

    # 幂等：再次停用仍返回 200
    resp = web.client.post(f"/api/persons/{person_id}/disable", headers=ORIGIN_HEADERS)
    assert resp.status_code == 200
    assert resp.json()["status"] == "disabled"

    resp = web.client.post(f"/api/persons/{person_id}/enable", headers=ORIGIN_HEADERS)
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "active"
    assert body["disabled_at"] is None

    _assert_error(
        web.client.post("/api/persons/nope/disable", headers=ORIGIN_HEADERS),
        status=404,
        code="not_found",
    )
    _assert_error(
        web.client.post("/api/persons/nope/enable", headers=ORIGIN_HEADERS),
        status=404,
        code="not_found",
    )


def test_gallery_reload_failure_does_not_fail_business(web: WebTestApp) -> None:
    version_before = web.components.repos.gallery_state.get_version()
    web.inference.reload_result = RuntimeError("推理服务暂时不可用")
    resp = create_person(web.client, person_no="R001", name="重载失败", headers=ORIGIN_HEADERS)
    assert resp.status_code == 201, resp.text
    assert resp.json()["gallery_reloaded"] is False
    # 版本仍递增（推理服务 2s 轮询兜底）
    assert web.components.repos.gallery_state.get_version() == version_before + 1
    assert web.inference.reload_calls == 1

    person_id = resp.json()["id"]
    resp = web.client.post(f"/api/persons/{person_id}/disable", headers=ORIGIN_HEADERS)
    assert resp.status_code == 200
    assert resp.json()["gallery_reloaded"] is False
    assert web.components.repos.gallery_state.get_version() == version_before + 2


def test_delete_person_method_not_allowed(web: WebTestApp) -> None:
    created = create_person(
        web.client, person_no="D001", name="不可删", headers=ORIGIN_HEADERS
    ).json()
    resp = web.client.delete(f"/api/persons/{created['id']}", headers=ORIGIN_HEADERS)
    error = _assert_error(resp, status=405, code="method_not_allowed")
    assert "停用" in error["message"]
    assert resp.headers.get("Allow") == "GET, PATCH"


def test_unknown_api_method_and_trailing_slash(web: WebTestApp) -> None:
    # 已存在的路径 + 未注册方法 → 405 JSON
    resp = web.client.put("/api/persons", json={}, headers=ORIGIN_HEADERS)
    _assert_error(resp, status=405, code="method_not_allowed")

    # 未知 /api 路径 → 404 JSON
    _assert_error(web.client.get("/api/does-not-exist"), status=404, code="not_found")
    _assert_error(
        web.client.post("/api/does-not-exist", json={}, headers=ORIGIN_HEADERS),
        status=404,
        code="not_found",
    )

    # 尾斜杠重定向
    no_redirect = TestClient(web.app, follow_redirects=False)
    try:
        resp = no_redirect.get("/api/persons/")
        assert resp.status_code == 307
        assert resp.headers["location"] == "/api/persons"
    finally:
        no_redirect.close()


def test_person_mutations_require_auth(tmp_path: Path, write_config) -> None:
    web = create_web_client(tmp_path, write_config)
    try:
        authenticate(web.client)
        # 用未登录客户端访问
        anon = TestClient(web.app)
        try:
            resp = anon.post(
                "/api/persons",
                json={"person_no": "X1", "name": "x"},
                headers={"Origin": ORIGIN},
            )
            assert resp.status_code == 401
            assert resp.json()["error"]["code"] == "unauthenticated"
        finally:
            anon.close()
    finally:
        web.close()
