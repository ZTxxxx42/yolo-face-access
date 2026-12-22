"""Web 响应序列化单元测试。"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

from face_access.application.ports import (
    AccessEventRecord,
    EventPage,
    FaceTemplateRecord,
    PersonListItem,
    PersonListPage,
    PersonRecord,
)
from face_access.application.services.face_service import (
    FaceListResult,
    FaceRegistrationResult,
    FaceView,
)
from face_access.application.services.person_service import PersonDetail, PersonListResult
from face_access.domain.permission import AccessSchedule
from face_access.domain.quality import FaceQualityMetrics
from face_access.web.serializers import (
    face_image_url,
    is_template_usable,
    serialize_event_detail,
    serialize_event_page,
    serialize_event_summary,
    serialize_face,
    serialize_face_list,
    serialize_face_registration,
    serialize_face_views,
    serialize_person_detail,
    serialize_person_list,
    serialize_person_summary,
    serialize_schedule,
)

SHANGHAI = ZoneInfo("Asia/Shanghai")
NOW = datetime(2026, 3, 1, 4, 0, tzinfo=UTC)
LOCAL = "2026-03-01T12:00:00+08:00"


def _template(**overrides: object) -> FaceTemplateRecord:
    base = {
        "id": "t1",
        "person_id": "p1",
        "image_path": "faces/p1/t1.jpg",
        "embedding": b"\x00" * 8,
        "embedding_dim": 2,
        "embedder_version": "w600k:abc",
        "det_score": 0.9,
        "blur_score": 120.5,
        "face_size_px": 96.0,
        "source": "upload",
        "created_at": NOW,
    }
    base.update(overrides)
    return FaceTemplateRecord(**base)  # type: ignore[arg-type]


def _person(**overrides: object) -> PersonRecord:
    base = {
        "id": "p1",
        "person_no": "P001",
        "name": "张三",
        "status": "active",
        "valid_from": date(2026, 3, 1),
        "valid_until": None,
        "note": None,
        "created_at": NOW,
        "updated_at": NOW,
        "disabled_at": None,
    }
    base.update(overrides)
    return PersonRecord(**base)  # type: ignore[arg-type]


def _event(**overrides: object) -> AccessEventRecord:
    base = {
        "id": "e1",
        "occurred_at": NOW,
        "person_id": "p1",
        "person_no_snapshot": "P001",
        "person_name_snapshot": "张三",
        "decision": "allowed",
        "decision_reason": "allowed",
        "similarity": 0.88,
        "threshold_snapshot": 0.45,
        "face_count": 1,
        "track_id": None,
        "landmarks": None,
        "snapshot_path": "snapshots/2026/03/e1.jpg",
        "snapshot_status": "stored",
        "created_at": NOW,
    }
    base.update(overrides)
    return AccessEventRecord(**base)  # type: ignore[arg-type]


def test_face_image_url_and_usable() -> None:
    assert face_image_url("p1", "t1") == "/api/persons/p1/faces/t1/image"
    template = _template()
    assert is_template_usable(template, None) is True
    assert is_template_usable(template, "w600k:abc") is True
    assert is_template_usable(template, "w600k:other") is False


def test_serialize_schedule() -> None:
    schedule = AccessSchedule.from_weekdays([1, 7], 480, 1080)
    assert serialize_schedule(schedule) == {
        "weekdays": [1, 7],
        "start": "08:00",
        "end": "18:00",
    }
    overnight = AccessSchedule.from_weekdays([6], 1320, 360)
    assert serialize_schedule(overnight)["start"] == "22:00"
    assert serialize_schedule(overnight)["end"] == "06:00"


def test_serialize_face() -> None:
    template = _template()
    assert serialize_face(template, tz=SHANGHAI, current_embedder_version="w600k:abc") == {
        "id": "t1",
        "image_url": "/api/persons/p1/faces/t1/image",
        "embedder_version": "w600k:abc",
        "is_usable": True,
        "det_score": 0.9,
        "blur_score": 120.5,
        "face_size_px": 96.0,
        "source": "upload",
        "created_at": LOCAL,
    }
    stale = serialize_face(template, tz=SHANGHAI, current_embedder_version="v2")
    assert stale["is_usable"] is False
    overridden = serialize_face(
        template, tz=SHANGHAI, current_embedder_version="v2", is_usable=True
    )
    assert overridden["is_usable"] is True


def test_serialize_person_summary_and_detail() -> None:
    schedule = AccessSchedule.from_weekdays([1, 2, 3], 480, 1080)
    detail = PersonDetail(
        record=_person(note="备注"),
        schedules=(schedule,),
        faces=(_template(), _template(id="t2", embedder_version="old")),
        current_embedder_version="w600k:abc",
    )
    payload = serialize_person_summary(detail, tz=SHANGHAI)
    assert payload == {
        "id": "p1",
        "person_no": "P001",
        "name": "张三",
        "status": "active",
        "valid_from": "2026-03-01",
        "valid_until": None,
        "note": "备注",
        "schedules": [{"weekdays": [1, 2, 3], "start": "08:00", "end": "18:00"}],
        "faces": [
            serialize_face(_template(), tz=SHANGHAI, current_embedder_version="w600k:abc"),
            serialize_face(
                _template(id="t2", embedder_version="old"),
                tz=SHANGHAI,
                current_embedder_version="w600k:abc",
            ),
        ],
        "schedule_count": 1,
        "template_count": 2,
        "usable_template_count": 1,
        "created_at": LOCAL,
        "updated_at": LOCAL,
        "disabled_at": None,
    }
    assert "gallery_reloaded" not in payload
    with_flag = serialize_person_detail(detail, tz=SHANGHAI, gallery_reloaded=True)
    assert with_flag["gallery_reloaded"] is True
    without_flag = serialize_person_detail(detail, tz=SHANGHAI)
    assert "gallery_reloaded" not in without_flag


def test_serialize_person_list() -> None:
    disabled_at = datetime(2026, 3, 1, 5, 0, tzinfo=UTC)
    page = PersonListPage(
        items=(
            PersonListItem(person=_person(), schedule_count=1, template_count=2),
            PersonListItem(
                person=_person(
                    id="p2",
                    person_no="P002",
                    name="李四",
                    status="disabled",
                    valid_from=None,
                    valid_until=date(2026, 12, 31),
                    disabled_at=disabled_at,
                ),
                schedule_count=0,
                template_count=0,
            ),
        ),
        total=2,
        page=1,
        page_size=20,
    )
    result = PersonListResult(
        page=page,
        usable_template_counts={"p1": 1},
        current_embedder_version="w600k:abc",
    )
    payload = serialize_person_list(result, tz=SHANGHAI)
    assert payload["total"] == 2
    assert payload["page"] == 1
    assert payload["page_size"] == 20
    first, second = payload["items"]
    assert first == {
        "id": "p1",
        "person_no": "P001",
        "name": "张三",
        "status": "active",
        "valid_from": "2026-03-01",
        "valid_until": None,
        "note": None,
        "schedule_count": 1,
        "template_count": 2,
        "usable_template_count": 1,
        "created_at": LOCAL,
        "updated_at": LOCAL,
        "disabled_at": None,
    }
    assert second["usable_template_count"] == 0
    assert second["status"] == "disabled"
    assert second["valid_from"] is None
    assert second["valid_until"] == "2026-12-31"
    assert second["disabled_at"] == "2026-03-01T13:00:00+08:00"
    assert "faces" not in first


def test_serialize_face_list_and_views() -> None:
    views = (
        FaceView(template=_template(), is_usable=True),
        FaceView(template=_template(id="t2"), is_usable=False),
    )
    result = FaceListResult(faces=views, current_embedder_version="w600k:abc")
    payload = serialize_face_list(result, tz=SHANGHAI)
    assert set(payload) == {"items"}
    assert [item["id"] for item in payload["items"]] == ["t1", "t2"]
    assert [item["is_usable"] for item in payload["items"]] == [True, False]
    assert serialize_face_views(views, tz=SHANGHAI, current_embedder_version="w600k:abc") == (
        payload["items"]
    )


def test_serialize_face_registration() -> None:
    metrics = FaceQualityMetrics(
        det_score=0.92, face_size_px=96.0, face_ratio=0.25, blur_score=120.5
    )
    result = FaceRegistrationResult(
        template=_template(source="camera_capture"), metrics=metrics, gallery_reloaded=False
    )
    assert serialize_face_registration(result, tz=SHANGHAI) == {
        "id": "t1",
        "image_url": "/api/persons/p1/faces/t1/image",
        "similarity_to_self": 1.0,
        "metrics": {
            "det_score": 0.92,
            "blur_score": 120.5,
            "face_size_px": 96.0,
            "face_ratio": 0.25,
        },
        "embedder_version": "w600k:abc",
        "source": "camera_capture",
        "created_at": LOCAL,
        "gallery_reloaded": False,
    }


def test_serialize_event_summary_detail_and_page() -> None:
    record = _event()
    summary = serialize_event_summary(record, tz=SHANGHAI)
    assert summary == {
        "id": "e1",
        "occurred_at": LOCAL,
        "person_id": "p1",
        "person_no": "P001",
        "person_name": "张三",
        "is_stranger": False,
        "decision": "allowed",
        "decision_reason": "allowed",
        "similarity": 0.88,
        "face_count": 1,
        "snapshot_url": "/api/events/e1/snapshot",
        "snapshot_status": "stored",
    }
    detail = serialize_event_detail(record, tz=SHANGHAI)
    assert detail["threshold_snapshot"] == 0.45
    assert detail["track_id"] is None
    assert detail["created_at"] == LOCAL
    assert detail["snapshot_url"] == "/api/events/e1/snapshot"

    stranger = _event(
        id="e2",
        person_id=None,
        person_no_snapshot=None,
        person_name_snapshot=None,
        decision="denied",
        decision_reason="stranger",
        similarity=None,
        snapshot_path=None,
        snapshot_status="expired",
    )
    stranger_summary = serialize_event_summary(stranger, tz=SHANGHAI)
    assert stranger_summary["is_stranger"] is True
    assert stranger_summary["snapshot_url"] is None
    assert stranger_summary["person_no"] is None
    assert stranger_summary["similarity"] is None

    page = EventPage(items=(record, stranger), total=2, page=1, page_size=20)
    page_payload = serialize_event_page(page, tz=SHANGHAI)
    assert page_payload["total"] == 2
    assert [item["id"] for item in page_payload["items"]] == ["e1", "e2"]


def test_serialize_helpers_tolerate_string_ids() -> None:
    assert face_image_url(str(uuid.uuid4()), str(uuid.uuid4())).startswith("/api/persons/")
