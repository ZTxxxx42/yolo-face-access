"""纯 NumPy ByteTrack 跟踪实现（卡尔曼滤波 + IoU 匹配 + 轨迹生命周期）。"""

from __future__ import annotations

from face_access.infrastructure.tracking.byte_track import (
    ByteTracker,
    ByteTrackParams,
    Detection,
    Track,
)
from face_access.infrastructure.tracking.kalman import (
    KalmanFilter,
    xyah_to_xyxy,
    xyxy_to_xyah,
)
from face_access.infrastructure.tracking.matching import (
    MatchResult,
    cost_matrix,
    greedy_match,
    hungarian_match,
    iou,
    iou_matrix,
    match_cost,
    match_iou,
)

__all__ = [
    "ByteTracker",
    "ByteTrackParams",
    "Detection",
    "KalmanFilter",
    "MatchResult",
    "Track",
    "cost_matrix",
    "greedy_match",
    "hungarian_match",
    "iou",
    "iou_matrix",
    "match_cost",
    "match_iou",
    "xyah_to_xyxy",
    "xyxy_to_xyah",
]
