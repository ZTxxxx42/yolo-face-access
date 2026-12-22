"""领域枚举与异常测试。"""

from __future__ import annotations

import pytest

from face_access.domain.enums import (
    REASON_CODE_PRIORITY,
    Decision,
    FaceQualityRejection,
    MatchOutcome,
    PersonStatus,
    ReasonCode,
    SnapshotStatus,
    TemplateSource,
)
from face_access.domain.errors import (
    ConflictError,
    DomainError,
    NotFoundError,
    PersonNoConflictError,
    ValidationError,
)


def test_reason_code_values_are_exact() -> None:
    assert {code.value for code in ReasonCode} == {
        "multiple_faces",
        "liveness_failed",
        "ambiguous_match",
        "stranger",
        "person_disabled",
        "permission_not_yet_valid",
        "permission_expired",
        "out_of_schedule",
        "allowed",
    }


def test_reason_code_priority_order() -> None:
    assert [code.value for code in REASON_CODE_PRIORITY] == [
        "multiple_faces",
        "liveness_failed",
        "ambiguous_match",
        "stranger",
        "person_disabled",
        "permission_not_yet_valid",
        "permission_expired",
        "out_of_schedule",
        "allowed",
    ]
    assert set(REASON_CODE_PRIORITY) == set(ReasonCode)


def test_other_enum_values() -> None:
    assert {item.value for item in Decision} == {"allowed", "denied"}
    assert {item.value for item in PersonStatus} == {"active", "disabled"}
    assert {item.value for item in TemplateSource} == {"upload", "camera_capture"}
    assert {item.value for item in SnapshotStatus} == {"stored", "expired", "missing"}
    assert {item.value for item in MatchOutcome} == {"matched", "stranger", "ambiguous_match"}
    assert {item.value for item in FaceQualityRejection} == {
        "no_face",
        "multiple_faces",
        "face_too_small",
        "face_ratio_too_small",
        "low_det_score",
        "blurry",
    }


def test_validation_error_carries_field() -> None:
    error = ValidationError("人员编号不能为空", field="person_no")
    assert error.field == "person_no"
    assert isinstance(error, DomainError)


def test_error_hierarchy() -> None:
    assert issubclass(ValidationError, DomainError)
    assert issubclass(NotFoundError, DomainError)
    assert issubclass(ConflictError, DomainError)
    assert issubclass(PersonNoConflictError, ConflictError)


def test_domain_errors_are_exception_subclasses() -> None:
    with pytest.raises(DomainError):
        raise PersonNoConflictError("人员编号重复")
