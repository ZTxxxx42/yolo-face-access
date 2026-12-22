"""通行决策领域测试（DESIGN 5.3 / 10.2）。"""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from face_access.domain.decision import AccessDecisionOutcome, decide_access
from face_access.domain.enums import (
    REASON_CODE_PRIORITY,
    Decision,
    MatchOutcome,
    PersonStatus,
    ReasonCode,
)
from face_access.domain.errors import ValidationError
from face_access.domain.permission import AccessSchedule
from face_access.domain.person import PersonSnapshot
from face_access.domain.recognition import RecognitionResult

SHANGHAI = ZoneInfo("Asia/Shanghai")


def _now(hour: int = 10, minute: int = 0) -> datetime:
    # 2026-03-02 是周一
    return datetime(2026, 3, 2, hour, minute, tzinfo=SHANGHAI)


def _matched(person_id: str = "p-001", similarity: float = 0.9) -> RecognitionResult:
    return RecognitionResult(
        outcome=MatchOutcome.MATCHED,
        person_id=person_id,
        similarity=similarity,
        second_similarity=None,
    )


def _stranger(similarity: float | None = 0.2) -> RecognitionResult:
    return RecognitionResult(
        outcome=MatchOutcome.STRANGER,
        person_id=None,
        similarity=similarity,
        second_similarity=None,
    )


def _ambiguous() -> RecognitionResult:
    return RecognitionResult(
        outcome=MatchOutcome.AMBIGUOUS,
        person_id=None,
        similarity=0.8,
        second_similarity=0.79,
    )


def _snapshot(
    *,
    person_id: str = "p-001",
    status: PersonStatus = PersonStatus.ACTIVE,
    valid_from: date | None = None,
    valid_until: date | None = None,
    schedules: tuple[AccessSchedule, ...] = (),
) -> PersonSnapshot:
    return PersonSnapshot(
        person_id=person_id,
        person_no="E001",
        name="张三",
        status=status,
        valid_from=valid_from,
        valid_until=valid_until,
        schedules=schedules,
    )


def test_allowed_when_single_registered_face_passes_permission() -> None:
    outcome = decide_access(
        face_count=1,
        match=_matched(),
        person=_snapshot(),
        now_local=_now(),
    )
    assert outcome == AccessDecisionOutcome(
        decision=Decision.ALLOWED, reason_code=ReasonCode.ALLOWED
    )
    assert outcome.allowed is True


@pytest.mark.parametrize("liveness", [None, True])
def test_liveness_not_enabled_or_passed_does_not_block(liveness: bool | None) -> None:
    outcome = decide_access(
        face_count=1,
        match=_matched(),
        person=_snapshot(),
        now_local=_now(),
        liveness_passed=liveness,
    )
    assert outcome.decision is Decision.ALLOWED


def test_multiple_faces_has_highest_priority() -> None:
    schedule = AccessSchedule.from_weekdays([1], 8 * 60, 9 * 60)  # 周一 08:00~09:00
    person = _snapshot(
        status=PersonStatus.DISABLED,
        valid_from=date(2030, 1, 1),
        schedules=(schedule,),
    )
    outcome = decide_access(
        face_count=2,
        match=_ambiguous(),
        person=person,
        now_local=_now(),
        liveness_passed=False,
    )
    assert outcome.decision is Decision.DENIED
    assert outcome.reason_code is ReasonCode.MULTIPLE_FACES


def test_liveness_failed_has_priority_over_identity_and_permission() -> None:
    outcome = decide_access(
        face_count=1,
        match=_ambiguous(),
        person=_snapshot(status=PersonStatus.DISABLED),
        now_local=_now(),
        liveness_passed=False,
    )
    assert outcome.reason_code is ReasonCode.LIVENESS_FAILED

    stranger_outcome = decide_access(
        face_count=1,
        match=_stranger(),
        person=None,
        now_local=_now(),
        liveness_passed=False,
    )
    assert stranger_outcome.reason_code is ReasonCode.LIVENESS_FAILED


def test_ambiguous_match_denied() -> None:
    outcome = decide_access(
        face_count=1,
        match=_ambiguous(),
        person=None,
        now_local=_now(),
    )
    assert outcome.decision is Decision.DENIED
    assert outcome.reason_code is ReasonCode.AMBIGUOUS_MATCH


def test_stranger_denied() -> None:
    outcome = decide_access(
        face_count=1,
        match=_stranger(),
        person=None,
        now_local=_now(),
    )
    assert outcome.decision is Decision.DENIED
    assert outcome.reason_code is ReasonCode.STRANGER


def test_disabled_person_denied() -> None:
    outcome = decide_access(
        face_count=1,
        match=_matched(),
        person=_snapshot(status=PersonStatus.DISABLED),
        now_local=_now(),
    )
    assert outcome.reason_code is ReasonCode.PERSON_DISABLED


def test_not_yet_valid_person_denied() -> None:
    outcome = decide_access(
        face_count=1,
        match=_matched(),
        person=_snapshot(valid_from=date(2026, 3, 3)),
        now_local=_now(),
    )
    assert outcome.reason_code is ReasonCode.PERMISSION_NOT_YET_VALID


def test_expired_person_denied() -> None:
    outcome = decide_access(
        face_count=1,
        match=_matched(),
        person=_snapshot(valid_until=date(2026, 3, 1)),
        now_local=_now(),
    )
    assert outcome.reason_code is ReasonCode.PERMISSION_EXPIRED


def test_out_of_schedule_denied() -> None:
    schedule = AccessSchedule.from_weekdays([1], 8 * 60, 9 * 60)
    outcome = decide_access(
        face_count=1,
        match=_matched(),
        person=_snapshot(schedules=(schedule,)),
        now_local=_now(10, 0),
    )
    assert outcome.reason_code is ReasonCode.OUT_OF_SCHEDULE


def test_permission_priority_chain_is_consistent_with_reason_order() -> None:
    """验证同一输入下按优先级链选取最高优先级原因码。"""
    assert REASON_CODE_PRIORITY[0] is ReasonCode.MULTIPLE_FACES
    assert REASON_CODE_PRIORITY[-1] is ReasonCode.ALLOWED

    # 停用 + 未生效 + 时段外 → person_disabled 优先
    schedule = AccessSchedule.from_weekdays([1], 8 * 60, 9 * 60)
    person = _snapshot(
        status=PersonStatus.DISABLED,
        valid_from=date(2027, 1, 1),
        schedules=(schedule,),
    )
    outcome = decide_access(
        face_count=1, match=_matched(), person=person, now_local=_now(10, 0)
    )
    assert outcome.reason_code is ReasonCode.PERSON_DISABLED

    # 未生效 + 时段外 → permission_not_yet_valid 优先
    person = _snapshot(valid_from=date(2027, 1, 1), schedules=(schedule,))
    outcome = decide_access(
        face_count=1, match=_matched(), person=person, now_local=_now(10, 0)
    )
    assert outcome.reason_code is ReasonCode.PERMISSION_NOT_YET_VALID

    # 过期 + 时段外 → permission_expired 优先
    person = _snapshot(valid_until=date(2026, 1, 1), schedules=(schedule,))
    outcome = decide_access(
        face_count=1, match=_matched(), person=person, now_local=_now(10, 0)
    )
    assert outcome.reason_code is ReasonCode.PERMISSION_EXPIRED


def test_matched_without_person_snapshot_raises() -> None:
    with pytest.raises(ValidationError) as excinfo:
        decide_access(face_count=1, match=_matched(), person=None, now_local=_now())
    assert excinfo.value.field == "person"


def test_matched_with_mismatched_person_id_raises() -> None:
    with pytest.raises(ValidationError) as excinfo:
        decide_access(
            face_count=1,
            match=_matched(person_id="p-001"),
            person=_snapshot(person_id="p-999"),
            now_local=_now(),
        )
    assert excinfo.value.field == "person"


def test_matched_result_must_have_person_id() -> None:
    bad_match = RecognitionResult(
        outcome=MatchOutcome.MATCHED, person_id=None, similarity=0.9, second_similarity=None
    )
    with pytest.raises(ValidationError):
        decide_access(face_count=1, match=bad_match, person=_snapshot(), now_local=_now())


def test_face_count_must_be_positive() -> None:
    with pytest.raises(ValidationError) as excinfo:
        decide_access(face_count=0, match=_matched(), person=_snapshot(), now_local=_now())
    assert excinfo.value.field == "face_count"


def test_naive_time_is_rejected() -> None:
    with pytest.raises(ValueError):
        decide_access(
            face_count=1,
            match=_matched(),
            person=_snapshot(),
            now_local=datetime(2026, 3, 2, 10, 0),
        )
