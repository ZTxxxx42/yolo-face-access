"""保留期截止计算测试（DESIGN 3.6 / config.retention / 10.2）。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from face_access.domain.errors import ValidationError
from face_access.domain.retention import (
    RetentionCutoffs,
    RetentionPolicy,
    compute_retention_cutoffs,
    validate_retention_policy,
)

NOW = datetime(2026, 3, 31, 12, 0, 0, tzinfo=UTC)


def test_policy_defaults_match_config() -> None:
    policy = RetentionPolicy()
    assert policy.events_days == 90
    assert policy.snapshots_days == 30
    assert policy.orphan_grace_hours == 24.0


def test_compute_cutoffs_with_defaults() -> None:
    cutoffs = compute_retention_cutoffs(NOW, events_days=90, snapshots_days=30)
    assert isinstance(cutoffs, RetentionCutoffs)
    assert cutoffs.now_utc == NOW
    assert cutoffs.events_cutoff == NOW - timedelta(days=90)
    assert cutoffs.snapshots_cutoff == NOW - timedelta(days=30)
    assert cutoffs.orphan_cutoff == NOW - timedelta(hours=24)
    assert cutoffs.events_cutoff.tzinfo is UTC
    assert cutoffs.snapshots_cutoff.tzinfo is UTC
    assert cutoffs.orphan_cutoff.tzinfo is UTC


def test_compute_cutoffs_with_custom_values() -> None:
    cutoffs = compute_retention_cutoffs(
        NOW,
        events_days=7,
        snapshots_days=3,
        orphan_grace_hours=1.5,
    )
    assert cutoffs.events_cutoff == NOW - timedelta(days=7)
    assert cutoffs.snapshots_cutoff == NOW - timedelta(days=3)
    assert cutoffs.orphan_cutoff == NOW - timedelta(hours=1.5)


def test_non_utc_aware_time_is_converted_to_utc() -> None:
    shanghai_now = datetime(2026, 3, 31, 20, 0, 0, tzinfo=ZoneInfo("Asia/Shanghai"))
    cutoffs = compute_retention_cutoffs(shanghai_now, events_days=90, snapshots_days=30)
    expected_now = datetime(2026, 3, 31, 12, 0, 0, tzinfo=UTC)
    assert cutoffs.now_utc == expected_now
    assert cutoffs.now_utc.tzinfo is UTC
    assert cutoffs.events_cutoff == expected_now - timedelta(days=90)
    assert cutoffs.snapshots_cutoff == expected_now - timedelta(days=30)


def test_naive_time_rejected() -> None:
    with pytest.raises(ValueError):
        compute_retention_cutoffs(
            datetime(2026, 3, 31, 12, 0), events_days=90, snapshots_days=30
        )


def test_snapshots_days_may_equal_events_days() -> None:
    cutoffs = compute_retention_cutoffs(NOW, events_days=30, snapshots_days=30)
    assert cutoffs.events_cutoff == cutoffs.snapshots_cutoff


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"events_days": 0, "snapshots_days": 0}, "events_days"),
        ({"events_days": -1, "snapshots_days": 0}, "events_days"),
        ({"events_days": 30, "snapshots_days": 0}, "snapshots_days"),
        ({"events_days": 30, "snapshots_days": -5}, "snapshots_days"),
        ({"events_days": 30, "snapshots_days": 31}, "snapshots_days"),
        (
            {"events_days": 90, "snapshots_days": 30, "orphan_grace_hours": -1.0},
            "orphan_grace_hours",
        ),
        (
            {"events_days": 90, "snapshots_days": 30, "orphan_grace_hours": float("nan")},
            "orphan_grace_hours",
        ),
    ],
)
def test_validation_errors(kwargs: dict[str, float], field: str) -> None:
    with pytest.raises(ValidationError) as excinfo:
        compute_retention_cutoffs(NOW, **kwargs)  # type: ignore[arg-type]
    assert excinfo.value.field == field


def test_validate_retention_policy_accepts_zero_grace() -> None:
    validate_retention_policy(90, 30, 0.0)
    validate_retention_policy(1, 1, 0.0)


def test_policy_dataclass_validates_relationships() -> None:
    with pytest.raises(ValidationError):
        RetentionPolicy(events_days=10, snapshots_days=20)
    with pytest.raises(ValidationError):
        RetentionPolicy(events_days=0, snapshots_days=0)
    with pytest.raises(ValidationError):
        RetentionPolicy(orphan_grace_hours=-0.5)
    policy = RetentionPolicy(events_days=10, snapshots_days=10, orphan_grace_hours=0.0)
    assert policy.snapshots_days == 10
