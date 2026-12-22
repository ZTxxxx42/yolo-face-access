"""领域层枚举：原因码、决策、人员状态、抓拍状态与匹配/质量结果。"""

from __future__ import annotations

from enum import StrEnum


class ReasonCode(StrEnum):
    """通行事件与决策的原因码（值即数据库/API 的稳定字符串）。"""

    MULTIPLE_FACES = "multiple_faces"
    LIVENESS_FAILED = "liveness_failed"
    AMBIGUOUS_MATCH = "ambiguous_match"
    STRANGER = "stranger"
    PERSON_DISABLED = "person_disabled"
    PERMISSION_NOT_YET_VALID = "permission_not_yet_valid"
    PERMISSION_EXPIRED = "permission_expired"
    OUT_OF_SCHEDULE = "out_of_schedule"
    ALLOWED = "allowed"


#: 原因码优先级（从高到低）。决策纯函数按此顺序短路。
REASON_CODE_PRIORITY: tuple[ReasonCode, ...] = (
    ReasonCode.MULTIPLE_FACES,
    ReasonCode.LIVENESS_FAILED,
    ReasonCode.AMBIGUOUS_MATCH,
    ReasonCode.STRANGER,
    ReasonCode.PERSON_DISABLED,
    ReasonCode.PERMISSION_NOT_YET_VALID,
    ReasonCode.PERMISSION_EXPIRED,
    ReasonCode.OUT_OF_SCHEDULE,
    ReasonCode.ALLOWED,
)


class Decision(StrEnum):
    """通行决策结果。"""

    ALLOWED = "allowed"
    DENIED = "denied"


class PersonStatus(StrEnum):
    """人员状态。"""

    ACTIVE = "active"
    DISABLED = "disabled"


class TemplateSource(StrEnum):
    """人脸模板来源。"""

    UPLOAD = "upload"
    CAMERA_CAPTURE = "camera_capture"


class SnapshotStatus(StrEnum):
    """事件抓拍图状态。"""

    STORED = "stored"
    EXPIRED = "expired"
    MISSING = "missing"


class MatchOutcome(StrEnum):
    """开放集 1:N 匹配结果类型。"""

    MATCHED = "matched"
    STRANGER = "stranger"
    AMBIGUOUS = "ambiguous_match"


class FaceQualityRejection(StrEnum):
    """人脸质量校验拒绝原因（封闭枚举）。

    与 DESIGN 6.2 API 错误码的对应关系见 ``docs/DESIGN.md``；
    ``low_det_score`` 在 API 层映射为 ``low_detection_score``（见交接说明）。
    """

    NO_FACE = "no_face"
    MULTIPLE_FACES = "multiple_faces"
    FACE_TOO_SMALL = "face_too_small"
    FACE_RATIO_TOO_SMALL = "face_ratio_too_small"
    LOW_DET_SCORE = "low_det_score"
    BLURRY = "blurry"
