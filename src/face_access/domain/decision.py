"""通行决策纯函数（DESIGN 5.3）。

原因码优先级（高 → 低）：
``multiple_faces`` > ``liveness_failed`` > ``ambiguous_match`` > ``stranger`` >
``person_disabled`` > ``permission_not_yet_valid`` > ``permission_expired`` >
``out_of_schedule`` > ``allowed``。

规则：
- 整帧门控：画面中必须恰好 1 张脸，``face_count > 1`` 直接拒绝；
- 活体：仅在明确传入 ``liveness_passed=False`` 时拒绝（``None``/``True`` 不阻断）；
- 仅当识别结果为 MATCHED 且人员快照与识别到的人员一致、权限判定通过时才允许通行。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from face_access.domain.enums import Decision, MatchOutcome, ReasonCode
from face_access.domain.errors import ValidationError
from face_access.domain.permission import (
    AccessSchedule,
    PermissionSubject,
    evaluate_permission,
)
from face_access.domain.recognition import RecognitionResult


@dataclass(frozen=True)
class AccessDecisionOutcome:
    """通行决策输出。"""

    decision: Decision
    reason_code: ReasonCode

    @property
    def allowed(self) -> bool:
        return self.decision is Decision.ALLOWED


def _require_aware(value: datetime, name: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} 必须是带时区的 datetime")


def _validate_face_count(face_count: int) -> None:
    if not isinstance(face_count, int) or isinstance(face_count, bool):
        raise ValidationError(
            f"face_count 必须是整数，收到 {face_count!r}", field="face_count"
        )
    if face_count < 1:
        raise ValidationError(
            f"face_count 必须为正整数（无脸帧不进入通行决策），收到 {face_count}",
            field="face_count",
        )


def _resolve_matched_person(
    match: RecognitionResult,
    person: PermissionSubject | None,
) -> PermissionSubject:
    """校验 MATCHED 结果与人员快照的一致性，返回可用的人员视图。"""
    if not isinstance(match.person_id, str) or not match.person_id:
        raise ValidationError(
            "识别结果为 matched 时必须携带 person_id", field="person"
        )
    if person is None:
        raise ValidationError(
            f"识别到人员 {match.person_id}，但缺少对应的人员快照", field="person"
        )
    subject_id = getattr(person, "person_id", None)
    if subject_id != match.person_id:
        raise ValidationError(
            f"识别结果人员 ID {match.person_id!r} 与人员快照 {subject_id!r} 不一致",
            field="person",
        )
    return person


def decide_access(
    *,
    face_count: int,
    match: RecognitionResult,
    person: PermissionSubject | None,
    now_local: datetime,
    liveness_passed: bool | None = None,
    schedules: Sequence[AccessSchedule] | None = None,
) -> AccessDecisionOutcome:
    """根据人脸数量、活体、识别结果、人员快照与权限规则给出通行决策。

    :param face_count: 本帧检测到的人脸数量（必须 ≥ 1，无脸帧由调用方直接跳过）；
    :param match: 唯一一张脸（或多人帧中的识别结果）的开放集识别结果；
    :param person: 命中人员的人员快照；未命中时可为 None；
    :param now_local: 带时区的本地时间；
    :param liveness_passed: ``False`` 表示活体未通过；``None`` 表示未启用人脸活体；
    :param schedules: 可选显式时段规则（覆盖人员快照自带规则）。
    """
    _validate_face_count(face_count)
    _require_aware(now_local, "now_local")

    if face_count > 1:
        return AccessDecisionOutcome(
            decision=Decision.DENIED, reason_code=ReasonCode.MULTIPLE_FACES
        )
    if liveness_passed is False:
        return AccessDecisionOutcome(
            decision=Decision.DENIED, reason_code=ReasonCode.LIVENESS_FAILED
        )

    outcome = match.outcome
    if outcome is MatchOutcome.AMBIGUOUS:
        return AccessDecisionOutcome(
            decision=Decision.DENIED, reason_code=ReasonCode.AMBIGUOUS_MATCH
        )
    if outcome is MatchOutcome.STRANGER:
        return AccessDecisionOutcome(
            decision=Decision.DENIED, reason_code=ReasonCode.STRANGER
        )
    if outcome is not MatchOutcome.MATCHED:
        raise ValidationError(f"未知的识别结果类型：{outcome!r}", field="match")

    subject = _resolve_matched_person(match, person)
    permission = evaluate_permission(subject, now_local, schedules=schedules)
    if permission.allowed:
        return AccessDecisionOutcome(
            decision=Decision.ALLOWED, reason_code=ReasonCode.ALLOWED
        )
    return AccessDecisionOutcome(
        decision=Decision.DENIED, reason_code=permission.reason_code
    )


__all__ = ["AccessDecisionOutcome", "decide_access"]
