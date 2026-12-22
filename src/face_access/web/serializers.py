"""Web 层响应序列化：把应用服务结果转为 DESIGN 6.2 约定的 JSON 结构。"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import tzinfo
from typing import Any

from face_access.application.ports import AccessEventRecord, EventPage, FaceTemplateRecord
from face_access.application.services.event_service import snapshot_url_for
from face_access.application.services.face_service import (
    FaceListResult,
    FaceRegistrationResult,
    FaceView,
)
from face_access.application.services.person_service import (
    PersonDetail,
    PersonListResult,
)
from face_access.application.services.time_utils import format_local_date, format_local_iso
from face_access.domain.permission import AccessSchedule, format_minute


def face_image_url(person_id: str, template_id: str) -> str:
    return f"/api/persons/{person_id}/faces/{template_id}/image"


def is_template_usable(
    template: FaceTemplateRecord, current_embedder_version: str | None
) -> bool:
    """当前嵌入模型版本未知时不判定失效；已知时须版本一致才可用。"""
    if current_embedder_version is None:
        return True
    return template.embedder_version == current_embedder_version


def serialize_schedule(schedule: AccessSchedule) -> dict[str, Any]:
    return {
        "weekdays": list(schedule.weekdays()),
        "start": format_minute(schedule.start_minute),
        "end": format_minute(schedule.end_minute),
    }


def serialize_face(
    template: FaceTemplateRecord,
    *,
    tz: tzinfo,
    current_embedder_version: str | None,
    is_usable: bool | None = None,
) -> dict[str, Any]:
    return {
        "id": template.id,
        "image_url": face_image_url(template.person_id, template.id),
        "embedder_version": template.embedder_version,
        "is_usable": (
            is_template_usable(template, current_embedder_version)
            if is_usable is None
            else is_usable
        ),
        "det_score": template.det_score,
        "blur_score": template.blur_score,
        "face_size_px": template.face_size_px,
        "source": template.source,
        "created_at": format_local_iso(template.created_at, tz),
    }


def serialize_person_summary(
    detail: PersonDetail, *, tz: tzinfo
) -> dict[str, Any]:
    record = detail.record
    faces = [
        serialize_face(
            template,
            tz=tz,
            current_embedder_version=detail.current_embedder_version,
        )
        for template in detail.faces
    ]
    return {
        "id": record.id,
        "person_no": record.person_no,
        "name": record.name,
        "status": record.status,
        "valid_from": format_local_date(record.valid_from),
        "valid_until": format_local_date(record.valid_until),
        "note": record.note,
        "schedules": [serialize_schedule(schedule) for schedule in detail.schedules],
        "faces": faces,
        "schedule_count": len(detail.schedules),
        "template_count": len(detail.faces),
        "usable_template_count": sum(1 for face in faces if face["is_usable"]),
        "created_at": format_local_iso(record.created_at, tz),
        "updated_at": format_local_iso(record.updated_at, tz),
        "disabled_at": format_local_iso(record.disabled_at, tz),
    }


def serialize_person_detail(
    detail: PersonDetail,
    *,
    tz: tzinfo,
    gallery_reloaded: bool | None = None,
) -> dict[str, Any]:
    payload = serialize_person_summary(detail, tz=tz)
    if gallery_reloaded is not None:
        payload["gallery_reloaded"] = gallery_reloaded
    return payload


def serialize_person_list(result: PersonListResult, *, tz: tzinfo) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for item in result.page.items:
        person = item.person
        items.append(
            {
                "id": person.id,
                "person_no": person.person_no,
                "name": person.name,
                "status": person.status,
                "valid_from": format_local_date(person.valid_from),
                "valid_until": format_local_date(person.valid_until),
                "note": person.note,
                "schedule_count": item.schedule_count,
                "template_count": item.template_count,
                "usable_template_count": result.usable_template_counts.get(person.id, 0),
                "created_at": format_local_iso(person.created_at, tz),
                "updated_at": format_local_iso(person.updated_at, tz),
                "disabled_at": format_local_iso(person.disabled_at, tz),
            }
        )
    return {
        "items": items,
        "total": result.page.total,
        "page": result.page.page,
        "page_size": result.page.page_size,
    }


def serialize_face_list(result: FaceListResult, *, tz: tzinfo) -> dict[str, Any]:
    return {
        "items": [
            _serialize_face_view(view, tz=tz, version=result.current_embedder_version)
            for view in result.faces
        ]
    }


def _serialize_face_view(
    view: FaceView, *, tz: tzinfo, version: str | None
) -> dict[str, Any]:
    return serialize_face(
        view.template,
        tz=tz,
        current_embedder_version=version,
        is_usable=view.is_usable,
    )


def serialize_face_registration(
    result: FaceRegistrationResult, *, tz: tzinfo
) -> dict[str, Any]:
    template = result.template
    metrics = result.metrics
    return {
        "id": template.id,
        "image_url": face_image_url(template.person_id, template.id),
        "similarity_to_self": 1.0,
        "metrics": {
            "det_score": metrics.det_score,
            "blur_score": metrics.blur_score,
            "face_size_px": metrics.face_size_px,
            "face_ratio": metrics.face_ratio,
        },
        "embedder_version": template.embedder_version,
        "source": template.source,
        "created_at": format_local_iso(template.created_at, tz),
        "gallery_reloaded": result.gallery_reloaded,
    }


def serialize_event_summary(record: AccessEventRecord, *, tz: tzinfo) -> dict[str, Any]:
    return {
        "id": record.id,
        "occurred_at": format_local_iso(record.occurred_at, tz),
        "person_id": record.person_id,
        "person_no": record.person_no_snapshot,
        "person_name": record.person_name_snapshot,
        "is_stranger": record.is_stranger,
        "decision": record.decision,
        "decision_reason": record.decision_reason,
        "similarity": record.similarity,
        "face_count": record.face_count,
        "snapshot_url": snapshot_url_for(record),
        "snapshot_status": record.snapshot_status,
    }


def serialize_event_detail(record: AccessEventRecord, *, tz: tzinfo) -> dict[str, Any]:
    payload = serialize_event_summary(record, tz=tz)
    payload.update(
        {
            "threshold_snapshot": record.threshold_snapshot,
            "track_id": record.track_id,
            "created_at": format_local_iso(record.created_at, tz),
            "snapshot_status": record.snapshot_status,
        }
    )
    return payload


def serialize_event_page(page: EventPage, *, tz: tzinfo) -> dict[str, Any]:
    return {
        "items": [serialize_event_summary(record, tz=tz) for record in page.items],
        "total": page.total,
        "page": page.page,
        "page_size": page.page_size,
    }


def serialize_face_views(
    views: Sequence[FaceView], *, tz: tzinfo, current_embedder_version: str | None
) -> list[dict[str, Any]]:
    """仅序列化 ``FaceView`` 列表（供单元测试/复用）。"""
    return [
        _serialize_face_view(view, tz=tz, version=current_embedder_version)
        for view in views
    ]


__all__ = [
    "face_image_url",
    "is_template_usable",
    "serialize_event_detail",
    "serialize_event_page",
    "serialize_event_summary",
    "serialize_face",
    "serialize_face_list",
    "serialize_face_registration",
    "serialize_face_views",
    "serialize_person_detail",
    "serialize_person_list",
    "serialize_person_summary",
    "serialize_schedule",
]
