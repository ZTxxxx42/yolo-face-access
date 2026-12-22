"""ByteTrack 核心（纯 NumPy 实现，参见 ADR-0005）。

流程（每帧）：
1. 过滤短边小于 ``min_box_side_px`` 的检测框，并按分数拆为高分组（``>= high_thresh``）
   与低分组（``[low_thresh, high_thresh)``）；
2. 对全部现有轨迹（已确认 + 待确认）做卡尔曼预测；
3. 第一阶段：全部已确认轨迹（含丢失）与高分检测框匹配；
4. 第二阶段：第一阶段未匹配的已确认轨迹与低分检测框匹配（挽回遮挡/模糊导致的掉分）；
5. 第三阶段：待确认轨迹与第一阶段剩余的高分检测框匹配，未匹配的待确认轨迹立即删除；
6. 剩余高分检测框中 ``score >= new_track_thresh`` 的新建轨迹（初始为待确认，累计命中
   ``confirm_hits`` 次后确认）；
7. 已确认轨迹连续未匹配超过 ``track_buffer_frames`` 帧则删除；
8. 仅返回本帧被更新且已确认的轨迹，按 ``track_id`` 升序。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from face_access.domain.errors import ValidationError
from face_access.domain.quality import bbox_short_side
from face_access.infrastructure.tracking.kalman import KalmanFilter, xyah_to_xyxy, xyxy_to_xyah
from face_access.infrastructure.tracking.matching import MatchResult, match_iou


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValidationError(f"{name} 必须是数值，不能是布尔值", field=name)
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} 必须是数值，收到 {value!r}", field=name) from exc
    if not math.isfinite(number):
        raise ValidationError(f"{name} 必须是有限数值，收到 {value!r}", field=name)
    return number


def _require_unit_interval(value: Any, name: str) -> float:
    number = _finite_number(value, name)
    if not 0.0 <= number <= 1.0:
        raise ValidationError(f"{name} 必须在 [0, 1] 区间内，收到 {value!r}", field=name)
    return number


def _require_int(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{name} 必须是整数，收到 {value!r}", field=name)
    if value < minimum:
        raise ValidationError(f"{name} 必须 >= {minimum}，收到 {value}", field=name)
    return value


@dataclass(frozen=True)
class ByteTrackParams:
    """ByteTrack 参数（默认值与 DESIGN 参数表一致）。"""

    high_thresh: float = 0.5
    low_thresh: float = 0.1
    new_track_thresh: float = 0.6
    match_iou_threshold: float = 0.8
    confirm_hits: int = 2
    track_buffer_frames: int = 30
    min_box_side_px: float = 20
    matcher: Literal["greedy", "hungarian"] = "greedy"

    def __post_init__(self) -> None:
        high = _require_unit_interval(self.high_thresh, "high_thresh")
        low = _require_unit_interval(self.low_thresh, "low_thresh")
        new_track = _require_unit_interval(self.new_track_thresh, "new_track_thresh")
        iou_threshold = _require_unit_interval(self.match_iou_threshold, "match_iou_threshold")
        confirm_hits = _require_int(self.confirm_hits, "confirm_hits", 1)
        buffer_frames = _require_int(self.track_buffer_frames, "track_buffer_frames", 0)
        min_side = _finite_number(self.min_box_side_px, "min_box_side_px")
        if min_side < 0.0:
            raise ValidationError(
                f"min_box_side_px 必须 >= 0，收到 {self.min_box_side_px!r}",
                field="min_box_side_px",
            )
        if low > high:
            raise ValidationError(
                f"low_thresh 必须小于等于 high_thresh，收到 low={low}, high={high}",
                field="low_thresh",
            )
        if self.matcher not in ("greedy", "hungarian"):
            raise ValidationError(
                f"matcher 必须是 'greedy' 或 'hungarian'，收到 {self.matcher!r}",
                field="matcher",
            )
        object.__setattr__(self, "high_thresh", high)
        object.__setattr__(self, "low_thresh", low)
        object.__setattr__(self, "new_track_thresh", new_track)
        object.__setattr__(self, "match_iou_threshold", iou_threshold)
        object.__setattr__(self, "confirm_hits", confirm_hits)
        object.__setattr__(self, "track_buffer_frames", buffer_frames)
        object.__setattr__(self, "min_box_side_px", min_side)


@dataclass(frozen=True)
class Detection:
    """单帧检测结果（坐标 ``(x1, y1, x2, y2)``，分数归一化到 ``[0, 1]``）。"""

    bbox: tuple[float, float, float, float]
    score: float
    landmarks: np.ndarray | None = None

    def __post_init__(self) -> None:
        try:
            raw = list(self.bbox)
        except TypeError as exc:
            raise ValidationError(
                f"bbox 必须是 4 个数值，收到 {self.bbox!r}", field="bbox"
            ) from exc
        if len(raw) != 4:
            raise ValidationError(
                f"bbox 必须包含 4 个坐标 (x1, y1, x2, y2)，收到 {len(raw)} 个", field="bbox"
            )
        try:
            x1, y1, x2, y2 = (float(value) for value in raw)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"bbox 必须全部是数值，收到 {self.bbox!r}", field="bbox") from exc
        if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
            raise ValidationError(f"bbox 包含非有限值（NaN/Inf），收到 {self.bbox!r}", field="bbox")
        if x2 <= x1 or y2 <= y1:
            raise ValidationError(
                f"bbox 必须满足 x2 > x1 且 y2 > y1，收到 {(x1, y1, x2, y2)!r}", field="bbox"
            )
        score = _require_unit_interval(self.score, "score")
        object.__setattr__(self, "bbox", (x1, y1, x2, y2))
        object.__setattr__(self, "score", score)


class Track:
    """单条轨迹（含卡尔曼状态与生命周期计数）。

    ``event_emitted`` 由上层（流水线/去重）读写，用于标记该轨迹是否已产出过事件。
    """

    def __init__(
        self,
        *,
        track_id: int,
        detection: Detection,
        kalman: KalmanFilter,
        confirm_hits: int,
    ) -> None:
        self._track_id = track_id
        self._kalman = kalman
        self._confirm_hits = confirm_hits
        self._last_bbox: tuple[float, float, float, float] = detection.bbox
        self._mean, self._cov = kalman.initiate(xyxy_to_xyah(detection.bbox))
        self.score: float = detection.score
        self.landmarks: np.ndarray | None = detection.landmarks
        self.hits: int = 1
        self.time_since_update: int = 0
        self.event_emitted: bool = False

    @property
    def track_id(self) -> int:
        return self._track_id

    @property
    def confirmed(self) -> bool:
        return self.hits >= self._confirm_hits

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """当前卡尔曼状态对应的 ``(x1, y1, x2, y2)``；状态异常时回退到最近有效框。"""
        if self._state_is_valid():
            try:
                converted = xyah_to_xyxy(self._mean[:4])
                x1, y1, x2, y2 = (float(value) for value in converted)
                if (
                    all(math.isfinite(value) for value in (x1, y1, x2, y2))
                    and x2 > x1
                    and y2 > y1
                ):
                    return (x1, y1, x2, y2)
            except (TypeError, ValueError):
                pass
        return self._last_bbox

    def _state_is_valid(self) -> bool:
        return (
            self._mean.shape == (8,)
            and self._cov.shape == (8, 8)
            and bool(np.all(np.isfinite(self._mean)))
            and bool(np.all(np.isfinite(self._cov)))
            and float(self._mean[2]) > 0.0
            and float(self._mean[3]) > 0.0
        )

    def _reinitiate_from_last_bbox(self) -> None:
        self._mean, self._cov = self._kalman.initiate(xyxy_to_xyah(self._last_bbox))

    def predict(self) -> None:
        """按匀速模型预测到当前帧；若状态被污染/外推非法则从最近有效框重新初始化。"""
        if not self._state_is_valid():
            self._reinitiate_from_last_bbox()
        try:
            predicted_mean, predicted_cov = self._kalman.predict(self._mean, self._cov)
        except ValueError:
            self._reinitiate_from_last_bbox()
            predicted_mean, predicted_cov = self._mean, self._cov
        self._mean, self._cov = predicted_mean, predicted_cov
        if not self._state_is_valid():
            # 速度外推可能让宽高比/高度变为非正或产生 NaN：回退为原地静止
            self._reinitiate_from_last_bbox()
        self.time_since_update += 1

    def update(self, detection: Detection) -> None:
        """用匹配到的检测框校正卡尔曼状态并刷新轨迹元数据。"""
        measurement = xyxy_to_xyah(detection.bbox)
        if not self._state_is_valid():
            self._reinitiate_from_last_bbox()
        try:
            mean, cov = self._kalman.update(self._mean, self._cov, measurement)
        except (ValueError, np.linalg.LinAlgError):
            mean, cov = self._kalman.initiate(measurement)
        if not (
            mean.shape == (8,)
            and cov.shape == (8, 8)
            and bool(np.all(np.isfinite(mean)))
            and bool(np.all(np.isfinite(cov)))
            and float(mean[2]) > 0.0
            and float(mean[3]) > 0.0
        ):
            mean, cov = self._kalman.initiate(measurement)
        self._mean, self._cov = mean, cov
        self._last_bbox = detection.bbox
        self.score = detection.score
        self.landmarks = detection.landmarks
        self.hits += 1
        self.time_since_update = 0


class ByteTracker:
    """ByteTrack 多目标跟踪器：维护已确认/待确认轨迹，逐帧接收检测并输出已确认更新轨迹。"""

    def __init__(
        self,
        params: ByteTrackParams | None = None,
        *,
        kalman: KalmanFilter | None = None,
    ) -> None:
        if params is not None and not isinstance(params, ByteTrackParams):
            raise TypeError(f"params 必须是 ByteTrackParams 或 None，收到 {type(params).__name__}")
        self._params = params if params is not None else ByteTrackParams()
        self._kalman = kalman if kalman is not None else KalmanFilter()
        self._confirmed: list[Track] = []
        self._tentative: list[Track] = []
        self._frame_id = 0
        self._next_track_id = 1

    # --- 只读状态 ---

    @property
    def params(self) -> ByteTrackParams:
        return self._params

    @property
    def frame_id(self) -> int:
        return self._frame_id

    @property
    def confirmed_tracks(self) -> tuple[Track, ...]:
        return tuple(sorted(self._confirmed, key=lambda track: track.track_id))

    @property
    def tentative_tracks(self) -> tuple[Track, ...]:
        return tuple(sorted(self._tentative, key=lambda track: track.track_id))

    @property
    def tracks(self) -> tuple[Track, ...]:
        """全部轨迹（已确认 + 待确认），按 ``track_id`` 升序。"""
        return tuple(
            sorted([*self._confirmed, *self._tentative], key=lambda track: track.track_id)
        )

    @property
    def lost_tracks(self) -> tuple[Track, ...]:
        """当前处于丢失状态（至少 1 帧未匹配）的已确认轨迹。"""
        return tuple(
            track
            for track in sorted(self._confirmed, key=lambda item: item.track_id)
            if track.time_since_update > 0
        )

    # --- 控制 ---

    def reset(self) -> None:
        """清空轨迹与帧计数；``track_id`` 继续递增不复用。"""
        self._confirmed.clear()
        self._tentative.clear()
        self._frame_id = 0

    # --- 内部匹配 ---

    def _match_boxes(
        self,
        boxes_a: list[tuple[float, float, float, float]],
        boxes_b: list[tuple[float, float, float, float]],
    ) -> MatchResult:
        return match_iou(
            boxes_a,
            boxes_b,
            match_iou_threshold=self._params.match_iou_threshold,
            matcher=self._params.matcher,
        )

    def _create_track(
        self,
        detection: Detection,
        updated_ids: set[int],
    ) -> None:
        track = Track(
            track_id=self._next_track_id,
            detection=detection,
            kalman=self._kalman,
            confirm_hits=self._params.confirm_hits,
        )
        self._next_track_id += 1
        if track.confirmed:
            self._confirmed.append(track)
            updated_ids.add(track.track_id)
        else:
            self._tentative.append(track)

    # --- 主流程 ---

    def update(self, detections: Sequence[Detection]) -> list[Track]:
        """处理一帧检测，返回本帧被更新且已确认的轨迹（按 ``track_id`` 升序）。"""
        for detection in detections:
            if not isinstance(detection, Detection):
                raise TypeError(
                    f"detections 元素必须是 Detection，收到 {type(detection).__name__}"
                )
        self._frame_id += 1
        params = self._params
        updated_ids: set[int] = set()

        kept = [
            detection
            for detection in detections
            if bbox_short_side(detection.bbox) >= params.min_box_side_px
        ]
        high = [detection for detection in kept if detection.score >= params.high_thresh]
        low = [
            detection
            for detection in kept
            if params.low_thresh <= detection.score < params.high_thresh
        ]

        for track in self._confirmed:
            track.predict()
        for track in self._tentative:
            track.predict()

        # 第一阶段：全部已确认轨迹（含丢失） × 高分检测
        confirmed_indices = list(range(len(self._confirmed)))
        stage1 = self._match_boxes(
            [self._confirmed[index].bbox for index in confirmed_indices],
            [detection.bbox for detection in high],
        )
        for row, col in stage1.matches:
            track = self._confirmed[confirmed_indices[row]]
            track.update(high[col])
            updated_ids.add(track.track_id)

        # 第二阶段：第一阶段未匹配的已确认轨迹 × 低分检测
        unmatched_confirmed = [confirmed_indices[row] for row in stage1.unmatched_a]
        stage2 = self._match_boxes(
            [self._confirmed[index].bbox for index in unmatched_confirmed],
            [detection.bbox for detection in low],
        )
        for row, col in stage2.matches:
            track = self._confirmed[unmatched_confirmed[row]]
            track.update(low[col])
            updated_ids.add(track.track_id)

        # 第三阶段：待确认轨迹 × 第一阶段剩余的高分检测
        remaining_high = [high[col] for col in stage1.unmatched_b]
        stage3 = self._match_boxes(
            [track.bbox for track in self._tentative],
            [detection.bbox for detection in remaining_high],
        )
        next_tentative: list[Track] = []
        for row, col in stage3.matches:
            track = self._tentative[row]
            track.update(remaining_high[col])
            if track.confirmed:
                self._confirmed.append(track)
                updated_ids.add(track.track_id)
            else:
                next_tentative.append(track)
        # 未匹配的待确认轨迹立即删除
        self._tentative = next_tentative

        # 剩余高分检测：达到新建阈值则新建轨迹（低分检测永不新建）
        matched_high_cols = {col for _, col in stage3.matches}
        for col in stage1.unmatched_b:
            if col in matched_high_cols:
                continue
            detection = high[col]
            if detection.score >= params.new_track_thresh:
                self._create_track(detection, updated_ids)

        # 清理超过缓冲期的已确认轨迹
        self._confirmed = [
            track
            for track in self._confirmed
            if track.time_since_update <= params.track_buffer_frames
        ]

        return [
            track
            for track in sorted(self._confirmed, key=lambda item: item.track_id)
            if track.track_id in updated_ids
        ]


__all__ = [
    "ByteTracker",
    "ByteTrackParams",
    "Detection",
    "Track",
]
