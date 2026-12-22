"""领域层枚举：原因码、决策、人员状态、抓拍状态与匹配/质量结果。"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType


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

    枚举值是领域层与内部判定使用的稳定字符串；对外 API 质量码统一由
    :func:`api_quality_code` / :data:`API_QUALITY_CODES` 映射
    （仅 ``low_det_score`` → ``low_detection_score``，其余直通，见 DESIGN 6.2）。
    """

    NO_FACE = "no_face"
    MULTIPLE_FACES = "multiple_faces"
    FACE_TOO_SMALL = "face_too_small"
    FACE_RATIO_TOO_SMALL = "face_ratio_too_small"
    LOW_DET_SCORE = "low_det_score"
    BLURRY = "blurry"


#: 领域质量拒绝原因 → API 质量错误码（DESIGN 6.2，唯一映射源）。
#: 仅 ``low_det_score`` 对外改名为 ``low_detection_score``，其余成员与枚举值一致。
API_QUALITY_CODES: Mapping[FaceQualityRejection, str] = MappingProxyType(
    {
        FaceQualityRejection.NO_FACE: "no_face",
        FaceQualityRejection.MULTIPLE_FACES: "multiple_faces",
        FaceQualityRejection.FACE_TOO_SMALL: "face_too_small",
        FaceQualityRejection.FACE_RATIO_TOO_SMALL: "face_ratio_too_small",
        FaceQualityRejection.LOW_DET_SCORE: "low_detection_score",
        FaceQualityRejection.BLURRY: "blurry",
    }
)


def api_quality_code(reason: FaceQualityRejection) -> str:
    """把领域质量拒绝原因映射为 API 质量错误码（Web 与推理内部接口共用）。"""
    return API_QUALITY_CODES[reason]
