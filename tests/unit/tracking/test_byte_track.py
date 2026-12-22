"""ByteTrack 核心单元测试（两阶段匹配、确认、丢失缓冲、重置、异常状态保护）。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from face_access.domain.errors import ValidationError
from face_access.infrastructure.tracking.byte_track import (
    ByteTracker,
    ByteTrackParams,
    Detection,
    Track,
)
from face_access.infrastructure.tracking.matching import iou


def _det(
    x: float = 100.0,
    y: float = 100.0,
    w: float = 100.0,
    h: float = 100.0,
    *,
    score: float = 0.9,
    landmarks: np.ndarray | None = None,
) -> Detection:
    return Detection(
        bbox=(x, y, x + w, y + h),
        score=score,
        landmarks=landmarks,
    )


def _confirm_track(
    tracker: ByteTracker,
    detection: Detection | None = None,
) -> Track:
    """连续两帧同一检测使轨迹确认，返回确认后的轨迹。"""
    first = detection if detection is not None else _det()
    assert tracker.update([first]) == []
    output = tracker.update([first])
    assert len(output) == 1
    return output[0]


# --- 参数与输入校验 ---


def test_params_defaults_match_design() -> None:
    params = ByteTrackParams()
    assert params.high_thresh == 0.5
    assert params.low_thresh == 0.1
    assert params.new_track_thresh == 0.6
    assert params.match_iou_threshold == 0.8
    assert params.confirm_hits == 2
    assert params.track_buffer_frames == 30
    assert params.min_box_side_px == 20
    assert params.matcher == "greedy"


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"high_thresh": 0.2, "low_thresh": 0.3}, "low_thresh"),
        ({"high_thresh": 1.5}, "high_thresh"),
        ({"low_thresh": -0.1}, "low_thresh"),
        ({"new_track_thresh": 1.1}, "new_track_thresh"),
        ({"match_iou_threshold": float("nan")}, "match_iou_threshold"),
        ({"match_iou_threshold": 1.2}, "match_iou_threshold"),
        ({"confirm_hits": 0}, "confirm_hits"),
        ({"track_buffer_frames": -1}, "track_buffer_frames"),
        ({"min_box_side_px": -5}, "min_box_side_px"),
        ({"matcher": "bogus"}, "matcher"),
    ],
)
def test_params_validation(kwargs: dict[str, object], field: str) -> None:
    with pytest.raises(ValidationError) as excinfo:
        ByteTrackParams(**kwargs)  # type: ignore[arg-type]
    assert excinfo.value.field == field


def test_detection_normalizes_bbox_and_validates() -> None:
    detection = Detection(bbox=[10, 20, 110, 140], score=0.8)
    assert detection.bbox == (10.0, 20.0, 110.0, 140.0)

    with pytest.raises(ValidationError) as excinfo:
        Detection(bbox=(100.0, 0.0, 50.0, 100.0), score=0.8)
    assert excinfo.value.field == "bbox"
    with pytest.raises(ValidationError):
        Detection(bbox=(0.0, 0.0, float("nan"), 100.0), score=0.8)
    for bad_score in (1.2, -0.1, float("nan")):
        with pytest.raises(ValidationError) as excinfo:
            Detection(bbox=(0.0, 0.0, 50.0, 50.0), score=bad_score)
        assert excinfo.value.field == "score"


# --- 生命周期：新建 / 确认 ---


def test_first_detection_creates_tentative_track() -> None:
    tracker = ByteTracker()
    output = tracker.update([_det(landmarks=np.zeros((5, 2)))])
    assert output == []
    assert tracker.frame_id == 1
    assert len(tracker.confirmed_tracks) == 0
    assert len(tracker.tentative_tracks) == 1

    track = tracker.tentative_tracks[0]
    assert track.track_id == 1
    assert track.hits == 1
    assert track.confirmed is False
    assert track.time_since_update == 0
    assert track.event_emitted is False
    assert track.bbox == pytest.approx((100.0, 100.0, 200.0, 200.0))
    assert track.score == 0.9
    assert track.landmarks is not None


def test_track_confirmed_after_confirm_hits() -> None:
    tracker = ByteTracker()
    first_landmarks = np.zeros((5, 2))
    second_landmarks = np.ones((5, 2))

    assert tracker.update([_det(landmarks=first_landmarks)]) == []
    tentative = tracker.tentative_tracks[0]

    output = tracker.update([_det(score=0.95, landmarks=second_landmarks)])
    assert len(output) == 1
    track = output[0]
    assert track is tentative
    assert track.track_id == 1
    assert track.confirmed is True
    assert track.hits == 2
    assert track.time_since_update == 0
    assert track.score == 0.95
    assert track.landmarks is second_landmarks
    assert tracker.tentative_tracks == ()
    assert tracker.confirmed_tracks == (track,)


def test_confirm_hits_one_confirms_on_first_frame() -> None:
    tracker = ByteTracker(ByteTrackParams(confirm_hits=1))
    output = tracker.update([_det()])
    assert len(output) == 1
    track = output[0]
    assert track.track_id == 1
    assert track.hits == 1
    assert track.confirmed is True


def test_tentative_track_lost_after_one_miss_is_not_confirmed() -> None:
    tracker = ByteTracker()
    tracker.update([_det()])
    assert len(tracker.tentative_tracks) == 1

    assert tracker.update([]) == []
    assert tracker.tentative_tracks == ()
    assert tracker.confirmed_tracks == ()

    # 之后同一位置再出现，是全新轨迹（新 track_id）
    tracker.update([_det()])
    assert len(tracker.tentative_tracks) == 1
    assert tracker.tentative_tracks[0].track_id == 2


# --- 两阶段匹配 ---


def test_low_score_detection_recovers_track_in_second_stage() -> None:
    tracker = ByteTracker()
    track = _confirm_track(tracker)

    output = tracker.update([_det(score=0.25)])
    assert output == [track]
    assert track.hits == 3
    assert track.score == 0.25
    assert track.time_since_update == 0
    assert tracker.confirmed_tracks == (track,)


def test_low_score_detection_alone_never_creates_track() -> None:
    tracker = ByteTracker()
    assert tracker.update([_det(score=0.25)]) == []
    assert tracker.update([_det(score=0.05)]) == []
    assert tracker.tracks == ()


def test_high_score_below_new_track_thresh_does_not_spawn() -> None:
    tracker = ByteTracker()
    # 0.55 属于高分组但低于 new_track_thresh=0.6
    assert tracker.update([_det(score=0.55)]) == []
    assert tracker.update([_det(score=0.55)]) == []
    assert tracker.tracks == ()


def test_high_score_at_new_track_thresh_spawns() -> None:
    tracker = ByteTracker()
    tracker.update([_det(score=0.6)])
    assert len(tracker.tentative_tracks) == 1


def test_lost_track_recovered_by_high_score_detection() -> None:
    tracker = ByteTracker()
    track = _confirm_track(tracker)

    assert tracker.update([]) == []
    assert track.time_since_update == 1
    assert track in tracker.confirmed_tracks
    assert tracker.lost_tracks == (track,)

    output = tracker.update([_det(x=110.0)])
    assert output == [track]
    assert track.track_id == 1
    assert track.hits == 3
    assert track.time_since_update == 0
    assert track.bbox == pytest.approx((110.0, 100.0, 210.0, 200.0), abs=5.0)


def test_lost_track_can_be_recovered_by_low_score_second_stage() -> None:
    tracker = ByteTracker()
    track = _confirm_track(tracker)

    assert tracker.update([]) == []
    assert track.time_since_update == 1

    output = tracker.update([_det(score=0.3)])
    assert output == [track]
    assert track.hits == 3
    assert track.time_since_update == 0


def test_matching_rejected_when_iou_below_threshold() -> None:
    tracker = ByteTracker()
    old_track = _confirm_track(tracker, _det(x=100.0))

    # 远处的新人脸：与旧轨迹无重叠，不应更新旧轨迹，而是新建 tentative
    assert tracker.update([_det(x=400.0)]) == []
    assert old_track.hits == 2
    assert old_track.time_since_update == 1
    assert len(tracker.confirmed_tracks) == 1
    assert len(tracker.tentative_tracks) == 1
    new_tentative = tracker.tentative_tracks[0]
    assert new_tentative.track_id == 2

    output = tracker.update([_det(x=400.0)])
    assert [track.track_id for track in output] == [2]
    new_track = output[0]
    assert new_track is new_tentative
    assert new_track.hits == 2
    assert new_track.confirmed is True
    assert old_track.hits == 2
    assert old_track.time_since_update == 2
    assert [track.track_id for track in tracker.confirmed_tracks] == [1, 2]


def test_two_tracks_maintain_identity_when_detection_order_changes() -> None:
    tracker = ByteTracker()
    det_a = _det(x=50.0)
    det_b = _det(x=300.0)
    assert tracker.update([det_a, det_b]) == []
    output = tracker.update([det_a, det_b])
    assert [track.track_id for track in output] == [1, 2]
    track_a, track_b = output

    output_reversed = tracker.update([det_b, det_a])
    assert [track.track_id for track in output_reversed] == [1, 2]
    assert output_reversed[0] is track_a
    assert output_reversed[1] is track_b
    assert iou(track_a.bbox, det_a.bbox) > 0.9
    assert iou(track_b.bbox, det_b.bbox) > 0.9
    assert track_a.hits == 3
    assert track_b.hits == 3


# --- 丢失缓冲 ---


def test_track_removed_after_exceeding_track_buffer_frames() -> None:
    tracker = ByteTracker()
    track = _confirm_track(tracker)

    for missed in range(1, 31):
        assert tracker.update([]) == []
        assert track.time_since_update == missed
        assert tracker.confirmed_tracks == (track,)

    # 第 31 帧未匹配（超过 30 帧缓冲）→ 删除
    assert tracker.update([]) == []
    assert tracker.confirmed_tracks == ()
    assert tracker.tracks == ()

    # 删除后同一位置重新出现：新 track_id（不复用）
    tracker.update([_det()])
    assert tracker.tentative_tracks[0].track_id == 2


def test_custom_track_buffer_frames_boundary() -> None:
    tracker = ByteTracker(ByteTrackParams(track_buffer_frames=3))
    track = _confirm_track(tracker)
    for _ in range(3):
        tracker.update([])
        assert tracker.confirmed_tracks == (track,)
    tracker.update([])
    assert tracker.confirmed_tracks == ()


def test_matched_track_resets_loss_counter() -> None:
    tracker = ByteTracker()
    track = _confirm_track(tracker)
    for _ in range(30):
        tracker.update([])
    assert track.time_since_update == 30
    output = tracker.update([_det()])
    assert output == [track]
    assert track.time_since_update == 0
    assert track.hits == 3


# --- 尺寸过滤 / 空输入 / 重置 / 属性 ---


def test_small_boxes_are_ignored() -> None:
    tracker = ByteTracker()
    tracker.update([_det(w=10.0, h=10.0)])
    assert tracker.tracks == ()

    # 短边恰好等于 min_box_side_px(20) → 保留
    tracker.update([_det(w=20.0, h=30.0)])
    assert len(tracker.tentative_tracks) == 1

    strict = ByteTracker(ByteTrackParams(min_box_side_px=50))
    strict.update([_det(w=49.0, h=100.0)])
    assert strict.tracks == ()
    strict.update([_det(w=50.0, h=100.0)])
    assert len(strict.tentative_tracks) == 1


def test_empty_detection_input_does_not_error() -> None:
    tracker = ByteTracker()
    assert tracker.update([]) == []
    assert tracker.frame_id == 1
    assert tracker.tracks == ()

    track = _confirm_track(tracker)
    assert tracker.frame_id == 3
    assert tracker.update(()) == []
    assert track.time_since_update == 1


def test_reset_clears_tracks_but_keeps_incrementing_track_ids() -> None:
    tracker = ByteTracker()
    track = _confirm_track(tracker)
    assert track.track_id == 1
    tracker.update([_det(x=500.0)])  # 另外留一条 tentative（id=2）
    assert len(tracker.tracks) == 2

    tracker.reset()
    assert tracker.tracks == ()
    assert tracker.confirmed_tracks == ()
    assert tracker.tentative_tracks == ()
    assert tracker.frame_id == 0

    assert tracker.update([_det()]) == []
    output = tracker.update([_det()])
    assert len(output) == 1
    assert output[0].track_id == 3


def test_event_emitted_flag_persists_on_track() -> None:
    tracker = ByteTracker()
    track = _confirm_track(tracker)
    assert track.event_emitted is False
    track.event_emitted = True

    output = tracker.update([_det()])
    assert output == [track]
    assert output[0] is track
    assert output[0].event_emitted is True


def test_tracks_property_includes_confirmed_and_tentative_sorted() -> None:
    tracker = ByteTracker()
    _confirm_track(tracker)  # id=1 confirmed
    tracker.update([_det(x=500.0)])  # id=2 tentative
    assert [track.track_id for track in tracker.tracks] == [1, 2]
    assert [track.track_id for track in tracker.confirmed_tracks] == [1]
    assert [track.track_id for track in tracker.tentative_tracks] == [2]


def test_constant_velocity_track_keeps_identity() -> None:
    tracker = ByteTracker()
    positions = [0.0, 20.0, 40.0, 60.0, 80.0]
    outputs = []
    for x in positions:
        outputs.append(tracker.update([_det(x=x)]))

    # 第一帧新建，第二帧确认，之后每帧输出同一条轨迹
    assert outputs[0] == []
    for frame_output in outputs[1:]:
        assert len(frame_output) == 1
        assert frame_output[0].track_id == 1
    track = outputs[-1][0]
    assert track.hits == 5
    assert track.confirmed is True
    # 卡尔曼平滑后的中心应紧跟真值（末帧中心 cx=80+50=130）
    center_x = (track.bbox[0] + track.bbox[2]) / 2.0
    assert abs(center_x - 130.0) < 10.0


# --- 卡尔曼状态异常保护 ---


def test_invalid_kalman_state_falls_back_to_last_bbox() -> None:
    tracker = ByteTracker()
    track = _confirm_track(tracker, _det(x=120.0, y=80.0))
    last_bbox = track.bbox

    # 白盒注入异常状态：高度为负
    track._mean = track._mean.copy()
    track._mean[3] = -10.0
    assert track.bbox == pytest.approx(last_bbox)

    # 预测时检测到异常 → 用最近有效框重新初始化，不产生 NaN/负尺寸
    assert tracker.update([]) == []
    assert track.time_since_update == 1
    corrected = track.bbox
    assert all(math.isfinite(value) for value in corrected)
    assert corrected[2] > corrected[0]
    assert corrected[3] > corrected[1]
    assert corrected == pytest.approx(last_bbox, abs=1.0)

    # 后续仍可正常匹配恢复
    output = tracker.update([_det(x=120.0, y=80.0)])
    assert output == [track]
    assert track.hits == 3


def test_nan_kalman_state_is_recovered() -> None:
    tracker = ByteTracker()
    track = _confirm_track(tracker, _det(x=200.0, y=150.0))
    last_bbox = track.bbox

    track._mean = np.full(8, np.nan)
    assert track.bbox == pytest.approx(last_bbox)

    output = tracker.update([_det(x=200.0, y=150.0)])
    assert output == [track]
    assert track.hits == 3
    assert all(math.isfinite(value) for value in track.bbox)
    assert track.bbox == pytest.approx(last_bbox, abs=5.0)
