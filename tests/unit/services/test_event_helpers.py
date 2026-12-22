"""通行事件服务纯函数与摘要单元测试。"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from face_access.application.ports import AccessEventRecord
from face_access.application.services.event_service import (
    decision_label_zh,
    reason_label_zh,
    sanitize_csv_cell,
    snapshot_url_for,
)
from face_access.application.services.retention_service import RetentionSummary
from face_access.domain.retention import compute_retention_cutoffs


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, ""),
        ("normal", "normal"),
        ("张三", "张三"),
        ("=SUM(A1:A2)", "'=SUM(A1:A2)"),
        ("+cmd", "'+cmd"),
        ("-1+1", "'-1+1"),
        ("@import", "'@import"),
        ("a=b", "a=b"),
        ("  =x", "  =x"),
    ],
)
def test_sanitize_csv_cell_blocks_formula_injection(value: object, expected: str) -> None:
    assert sanitize_csv_cell(value) == expected


def test_reason_and_decision_labels() -> None:
    assert reason_label_zh("stranger") == "未登记陌生人"
    assert reason_label_zh("allowed") == "允许通行"
    assert reason_label_zh("unknown_code") == "unknown_code"
    assert decision_label_zh("allowed") == "允许"
    assert decision_label_zh("denied") == "拒绝"
    assert decision_label_zh("other") == "other"


def _record(**overrides: object) -> AccessEventRecord:
    base = {
        "id": "evt-1",
        "occurred_at": datetime(2026, 3, 1, 4, 0, tzinfo=UTC),
        "person_id": "p1",
        "person_no_snapshot": "P001",
        "person_name_snapshot": "张三",
        "decision": "allowed",
        "decision_reason": "allowed",
        "similarity": 0.9,
        "threshold_snapshot": 0.45,
        "face_count": 1,
        "track_id": None,
        "landmarks": None,
        "snapshot_path": "snapshots/2026/03/evt-1.jpg",
        "snapshot_status": "stored",
        "created_at": datetime(2026, 3, 1, 4, 0, tzinfo=UTC),
    }
    base.update(overrides)
    return AccessEventRecord(**base)  # type: ignore[arg-type]


def test_snapshot_url_only_when_stored_with_path() -> None:
    assert snapshot_url_for(_record()) == "/api/events/evt-1/snapshot"
    assert snapshot_url_for(_record(snapshot_status="expired")) is None
    assert snapshot_url_for(_record(snapshot_status="none")) is None
    assert snapshot_url_for(_record(snapshot_path=None)) is None
    assert snapshot_url_for(_record(snapshot_path="")) is None


def test_retention_summary_to_dict_uses_iso_seconds() -> None:
    started = datetime(2026, 3, 1, 4, 0, 0, 123456, tzinfo=UTC)
    summary = RetentionSummary(
        started_at=started,
        finished_at=started,
        duration_ms=0,
        snapshots_expired=1,
        orphan_files_deleted=2,
        events_deleted=3,
        sessions_deleted=4,
        errors=5,
    )
    assert summary.to_dict() == {
        "started_at": "2026-03-01T04:00:00+00:00",
        "finished_at": "2026-03-01T04:00:00+00:00",
        "duration_ms": 0,
        "snapshots_expired": 1,
        "orphan_files_deleted": 2,
        "events_deleted": 3,
        "sessions_deleted": 4,
        "errors": 5,
    }


def test_compute_retention_cutoffs_defaults_and_rejects_naive_now() -> None:
    now = datetime(2026, 3, 1, 4, 0, tzinfo=UTC)
    cutoffs = compute_retention_cutoffs(now)
    assert cutoffs.now_utc == now
    assert cutoffs.events_cutoff == datetime(2025, 12, 1, 4, 0, tzinfo=UTC)
    assert cutoffs.snapshots_cutoff == datetime(2026, 1, 30, 4, 0, tzinfo=UTC)
    assert cutoffs.orphan_cutoff == datetime(2026, 2, 28, 4, 0, tzinfo=UTC)
    with pytest.raises(ValueError):
        compute_retention_cutoffs(datetime(2026, 3, 1, 4, 0))
