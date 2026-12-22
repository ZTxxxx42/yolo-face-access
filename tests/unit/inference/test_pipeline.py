"""帧流水线单元测试：端到端流程、去重冷却、决策、质量门槛、抓拍、预览、统计与降级。"""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pytest
from _helpers import (
    DIM,
    EMBEDDER_VERSION,
    VEC_A,
    VEC_B,
    VEC_MID,
    VEC_STRANGER,
    FakeActuator,
    FakeClock,
    FakeEventRepository,
    FakeGalleryStateRepository,
    FakeMediaStore,
    FakePreviewPublisher,
    FakeTemplateRepository,
    StaticGalleryProvider,
    make_detection,
    make_gallery,
    make_image,
    make_pipeline,
    make_template_record,
)

from face_access.application.ports import FaceDetection, Frame, LivenessResult, ScheduleData
from face_access.domain.quality import QualityThresholds
from face_access.inference.annotate import BoxAnnotation
from face_access.inference.gallery import GalleryManager
from face_access.inference.pipeline import (
    FramePipeline,
    FrameResult,
    PipelineSettings,
    PipelineSettingsError,
    PipelineStats,
)
from face_access.infrastructure.config import Settings
from face_access.infrastructure.tracking import ByteTracker, ByteTrackParams
from face_access.infrastructure.vision import (
    EmbeddingError,
    FakeFaceDetector,
    FakeFaceEmbedder,
    FivePointFaceAligner,
    NoopAccessActuator,
    NoopLivenessChecker,
)

BBOX = (100.0, 100.0, 300.0, 300.0)
BBOX2 = (360.0, 100.0, 560.0, 300.0)
SNAPSHOT_PATH = "snapshots/2026/01/15/evt-1.jpg"

HEALTH_KEYS = {
    "status",
    "degraded",
    "consecutive_errors",
    "max_consecutive_errors",
    "frames_processed",
    "frames_skipped_stale",
    "frames_skipped_invalid",
    "frames_errored",
    "detections_total",
    "recognition_attempts",
    "recognition_reuses",
    "recognition_rejected",
    "events_emitted",
    "events_failed",
    "events_suppressed",
    "snapshot_failures",
    "actuator_failures",
    "preview_published",
    "preview_failures",
    "last_frame_ms",
    "gallery_version",
    "gallery_stale",
}


def det(bbox: tuple[float, float, float, float] = BBOX, **kwargs: Any) -> FaceDetection:
    return make_detection(bbox, **kwargs)


def make_params(**overrides: Any) -> PipelineSettings:
    values: dict[str, Any] = {
        "local_tz": UTC,
        "stats_log_interval_seconds": 0.0,
        "cooldown_seconds": 5.0,
    }
    values.update(overrides)
    return PipelineSettings(**values)


def run_frame(
    pipeline: FramePipeline,
    image: np.ndarray,
    clock: FakeClock,
    *,
    frame_id: int | None = None,
) -> FrameResult:
    return pipeline.process_frame(Frame(image=image, captured_at=clock.now(), frame_id=frame_id))


def emit(
    pipeline: FramePipeline,
    image: np.ndarray,
    clock: FakeClock,
    *,
    gap: float = 0.05,
) -> FrameResult:
    """连送两帧（首帧建 tentative 轨迹，第二帧确认并识别），返回第二帧结果。"""
    run_frame(pipeline, image, clock, frame_id=0)
    clock.advance(gap)
    return run_frame(pipeline, image, clock, frame_id=1)


def find_logs(caplog: pytest.LogCaptureFixture, event: str) -> list[Any]:
    return [rec for rec in caplog.records if getattr(rec, "event", None) == event]


class ConstantAligner:
    """返回恒定像素值的对齐器（构造低清晰度对齐脸）。"""

    def __init__(self, value: int = 128) -> None:
        self.value = value
        self.calls = 0

    def align(self, image: Any, landmarks: Any) -> np.ndarray:
        self.calls += 1
        return np.full((112, 112, 3), self.value, dtype=np.uint8)


class FixedAligner:
    """返回固定结果的对齐器（可返回 None 或错误尺寸）。"""

    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls = 0

    def align(self, image: Any, landmarks: Any) -> Any:
        self.calls += 1
        return self.result


class RecordingRenderer:
    """记录标注并返回固定字节的抓拍渲染器。"""

    def __init__(self, result: Any = b"SNAP-JPEG", error: BaseException | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[list[BoxAnnotation]] = []

    def __call__(self, image: np.ndarray, annotations: list[BoxAnnotation]) -> Any:
        self.calls.append(list(annotations))
        if self.error is not None:
            raise self.error
        return self.result


class StubEmbedder:
    """返回固定向量的最小特征提取器（构造非法向量场景）。"""

    def __init__(self, vector: Any, *, dim: int = DIM, version: str = "stub:1") -> None:
        self._vector = vector
        self._dim = dim
        self._version = version
        self.calls: list[Any] = []

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def version(self) -> str:
        return self._version

    def embed(self, aligned: Any) -> Any:
        self.calls.append(aligned)
        return self._vector


class FixedLiveness:
    """按固定结果返回活体检查结果的替身。"""

    enabled = True

    def __init__(self, passed: bool) -> None:
        self.passed = passed
        self.calls: list[Any] = []

    def check(self, aligned: Any) -> LivenessResult:
        self.calls.append(aligned)
        return LivenessResult(passed=self.passed, skipped=False, reason=None)


@pytest.fixture
def image() -> np.ndarray:
    return make_image(640, 480, seed=7)


# --------------------------------------------------------------------------- PipelineSettings


class TestPipelineSettings:
    def test_defaults(self) -> None:
        params = PipelineSettings()
        assert params.quality == QualityThresholds()
        assert params.similarity_threshold == 0.45
        assert params.ambiguity_margin == 0.0
        assert params.cooldown_seconds == 5.0
        assert params.local_tz is not None
        assert params.snapshot_max_width_px == 1280
        assert params.snapshot_jpeg_quality == 85
        assert params.preview_jpeg_quality == 80
        assert params.preview_fps == 10.0
        assert params.annotation_font_path is None
        assert params.max_frame_age_ms == 1500
        assert params.recognition_interval_ms == 500
        assert params.max_consecutive_errors == 20
        assert params.stats_log_interval_seconds == 60.0

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"quality": "bad"}, "quality"),
            ({"similarity_threshold": float("nan")}, "similarity_threshold"),
            ({"similarity_threshold": 1.5}, "similarity_threshold"),
            ({"similarity_threshold": -1.1}, "similarity_threshold"),
            ({"ambiguity_margin": -0.1}, "ambiguity_margin"),
            ({"ambiguity_margin": float("inf")}, "ambiguity_margin"),
            ({"cooldown_seconds": -1.0}, "cooldown_seconds"),
            ({"cooldown_seconds": float("nan")}, "cooldown_seconds"),
            ({"local_tz": None}, "local_tz"),
            ({"snapshot_max_width_px": -1}, "snapshot_max_width_px"),
            ({"snapshot_max_width_px": True}, "snapshot_max_width_px"),
            ({"snapshot_max_width_px": 1.5}, "snapshot_max_width_px"),
            ({"max_frame_age_ms": -1}, "max_frame_age_ms"),
            ({"max_frame_age_ms": True}, "max_frame_age_ms"),
            ({"max_frame_age_ms": 1.5}, "max_frame_age_ms"),
            ({"recognition_interval_ms": -1}, "recognition_interval_ms"),
            ({"recognition_interval_ms": True}, "recognition_interval_ms"),
            ({"max_consecutive_errors": 0}, "max_consecutive_errors"),
            ({"max_consecutive_errors": True}, "max_consecutive_errors"),
            ({"max_consecutive_errors": 1.5}, "max_consecutive_errors"),
            ({"snapshot_jpeg_quality": 0}, "snapshot_jpeg_quality"),
            ({"snapshot_jpeg_quality": 101}, "snapshot_jpeg_quality"),
            ({"snapshot_jpeg_quality": True}, "snapshot_jpeg_quality"),
            ({"preview_jpeg_quality": 0}, "preview_jpeg_quality"),
            ({"preview_jpeg_quality": 101}, "preview_jpeg_quality"),
            ({"preview_jpeg_quality": True}, "preview_jpeg_quality"),
            ({"preview_fps": 0}, "preview_fps"),
            ({"preview_fps": float("nan")}, "preview_fps"),
            ({"stats_log_interval_seconds": float("inf")}, "stats_log_interval_seconds"),
        ],
    )
    def test_rejects_invalid_values(self, overrides: dict[str, Any], match: str) -> None:
        with pytest.raises(PipelineSettingsError, match=match):
            make_params(**overrides)

    def test_settings_error_is_value_error(self) -> None:
        assert issubclass(PipelineSettingsError, ValueError)

    def test_accepts_boundary_values(self) -> None:
        low = make_params(
            similarity_threshold=-1.0,
            ambiguity_margin=0.0,
            cooldown_seconds=0.0,
            stats_log_interval_seconds=0.0,
            max_consecutive_errors=1,
            snapshot_jpeg_quality=1,
            preview_jpeg_quality=100,
            recognition_interval_ms=0,
            max_frame_age_ms=0,
            snapshot_max_width_px=0,
        )
        assert low.similarity_threshold == -1.0
        assert low.max_consecutive_errors == 1
        high = make_params(
            similarity_threshold=1.0,
            snapshot_jpeg_quality=100,
            preview_jpeg_quality=1,
        )
        assert high.similarity_threshold == 1.0

    def test_from_settings_maps_sections(self) -> None:
        settings = Settings(
            app={"timezone": "Asia/Shanghai"},
            pipeline={
                "preview_fps": 5.0,
                "snapshot_max_width_px": 640,
                "snapshot_jpeg_quality": 90,
                "preview_jpeg_quality": 70,
                "annotation_font_path": "fonts/noto.ttf",
            },
            recognition={
                "similarity_threshold": 0.6,
                "ambiguity_margin": 0.05,
                "interval_ms": 250,
            },
            dedup={"cooldown_seconds": 3.0},
            quality={
                "min_face_size_px": 64,
                "min_face_ratio": 0.1,
                "min_det_score": 0.7,
                "min_blur_score": 50.0,
            },
            camera={"max_frame_age_ms": 2000},
        )
        params = PipelineSettings.from_settings(settings)
        assert params.local_tz == ZoneInfo("Asia/Shanghai")
        assert params.quality == QualityThresholds(
            min_face_size_px=64.0,
            min_face_ratio=0.1,
            min_det_score=0.7,
            min_blur_score=50.0,
        )
        assert params.similarity_threshold == 0.6
        assert params.ambiguity_margin == 0.05
        assert params.recognition_interval_ms == 250
        assert params.cooldown_seconds == 3.0
        assert params.snapshot_max_width_px == 640
        assert params.snapshot_jpeg_quality == 90
        assert params.preview_jpeg_quality == 70
        assert params.preview_fps == 5.0
        assert params.annotation_font_path is not None
        assert Path(params.annotation_font_path).parts[-2:] == ("fonts", "noto.ttf")
        assert params.max_frame_age_ms == 2000
        # 未在 Settings 中映射的项保持默认值
        assert params.max_consecutive_errors == 20
        assert params.stats_log_interval_seconds == 60.0

    def test_from_settings_blank_timezone_falls_back_to_system_local(self) -> None:
        params = PipelineSettings.from_settings(Settings(app={"timezone": None}))
        assert params.local_tz is not None
        blank = PipelineSettings.from_settings(_namespace_settings("   "))
        assert blank.local_tz is not None

    def test_from_settings_rejects_unknown_timezone(self) -> None:
        with pytest.raises(ValueError, match="非法时区") as excinfo:
            PipelineSettings.from_settings(_namespace_settings("Mars/Olympus"))
        assert "Mars/Olympus" in str(excinfo.value)


def _namespace_settings(timezone_name: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        app=SimpleNamespace(timezone=timezone_name),
        pipeline=SimpleNamespace(
            preview_fps=10.0,
            snapshot_max_width_px=1280,
            snapshot_jpeg_quality=85,
            preview_jpeg_quality=80,
            annotation_font_path=None,
        ),
        recognition=SimpleNamespace(
            similarity_threshold=0.45,
            ambiguity_margin=0.0,
            interval_ms=500,
        ),
        dedup=SimpleNamespace(cooldown_seconds=5.0),
        quality=SimpleNamespace(
            min_face_size_px=80,
            min_face_ratio=0.03,
            min_det_score=0.6,
            min_blur_score=60.0,
        ),
        camera=SimpleNamespace(max_frame_age_ms=1500),
    )


# --------------------------------------------------------------------------- 构造与属性


class TestConstruction:
    def test_rejects_gallery_without_current(self) -> None:
        clock = FakeClock()
        with pytest.raises(TypeError, match="current"):
            FramePipeline(
                detector=FakeFaceDetector(),
                embedder=FakeFaceEmbedder(dim=DIM, default_vector=VEC_A),
                aligner=FivePointFaceAligner(),
                tracker=ByteTracker(ByteTrackParams()),
                gallery=object(),
                events=FakeEventRepository(clock=clock),
                media=FakeMediaStore(),
                actuator=NoopAccessActuator(),
                liveness=NoopLivenessChecker(),
                clock=clock,
            )

    def test_rejects_embedder_dim_mismatch_with_gallery(self) -> None:
        clock = FakeClock()
        gallery = make_gallery(
            records=[make_template_record("p1", vector=np.ones(8, dtype=np.float32))],
            embedding_dim=8,
        )
        with pytest.raises(ValueError, match="不一致") as excinfo:
            FramePipeline(
                detector=FakeFaceDetector(),
                embedder=FakeFaceEmbedder(dim=DIM, default_vector=VEC_A),
                aligner=FivePointFaceAligner(),
                tracker=ByteTracker(ByteTrackParams()),
                gallery=gallery,
                events=FakeEventRepository(clock=clock),
                media=FakeMediaStore(),
                actuator=NoopAccessActuator(),
                liveness=NoopLivenessChecker(),
                clock=clock,
            )
        message = str(excinfo.value)
        assert "8" in message and "4" in message

    def test_properties_and_reset_tracking(self, image: np.ndarray) -> None:
        clock = FakeClock()
        detector = FakeFaceDetector(default=[det()])
        publisher = FakePreviewPublisher()
        events = FakeEventRepository(clock=clock)
        pipeline = make_pipeline(
            detector=detector,
            clock=clock,
            preview_publisher=publisher,
            events=events,
        )
        assert pipeline.params.local_tz is UTC
        assert pipeline.params.cooldown_seconds == 5.0
        assert isinstance(pipeline.tracker, ByteTracker)
        assert pipeline.consecutive_errors == 0
        assert pipeline.degraded is False

        emit(pipeline, image, clock)
        assert len(pipeline.tracker.confirmed_tracks) == 1
        assert pipeline.cooldown.last_triggered(("person", "p1")) == clock.now()
        assert len(publisher.published) == 1
        assert pipeline.stats().events_emitted == 1

        pipeline.reset_tracking()
        assert pipeline.tracker.confirmed_tracks == ()
        assert pipeline.tracker.tracks == ()
        # 冷却表与统计保留
        assert pipeline.cooldown.last_triggered(("person", "p1")) is not None
        assert pipeline.stats().events_emitted == 1
        # 预览节流时间被清空：立即再次发布（若未清空则距上次发布仅 0.001s，不满足 0.1s 间隔）
        clock.advance(0.001)
        run_frame(pipeline, image, clock)
        assert len(publisher.published) == 2

    def test_from_settings_uses_tracking_config(self, scipy_available: Any) -> None:
        scipy_available(True)
        clock = FakeClock()
        settings = Settings(
            tracking={
                "confirm_hits": 3,
                "matcher": "hungarian",
                "high_thresh": 0.6,
                "low_thresh": 0.05,
                "new_track_thresh": 0.7,
                "match_iou_threshold": 0.5,
                "track_buffer_frames": 10,
                "min_box_side_px": 32,
            }
        )
        kwargs: dict[str, Any] = {
            "detector": FakeFaceDetector(),
            "embedder": FakeFaceEmbedder(dim=DIM, default_vector=VEC_A),
            "aligner": FivePointFaceAligner(),
            "gallery": make_gallery(),
            "events": FakeEventRepository(clock=clock),
            "media": FakeMediaStore(),
            "actuator": NoopAccessActuator(),
            "liveness": NoopLivenessChecker(),
            "clock": clock,
        }
        pipeline = FramePipeline.from_settings(settings, **kwargs)
        assert isinstance(pipeline.tracker, ByteTracker)
        params = pipeline.tracker.params
        assert params.confirm_hits == 3
        assert params.matcher == "hungarian"
        assert params.high_thresh == 0.6
        assert params.low_thresh == 0.05
        assert params.new_track_thresh == 0.7
        assert params.match_iou_threshold == 0.5
        assert params.track_buffer_frames == 10
        assert params.min_box_side_px == 32
        assert pipeline.params.similarity_threshold == 0.45

        custom = ByteTracker(ByteTrackParams(confirm_hits=5))
        pipeline2 = FramePipeline.from_settings(settings, tracker=custom, **kwargs)
        assert pipeline2.tracker is custom

    def test_gallery_manager_reload_visible_to_pipeline(self, image: np.ndarray) -> None:
        clock = FakeClock()
        templates = FakeTemplateRepository(
            [make_template_record("p1", person_no="E001", person_name="Alice", vector=VEC_A)]
        )
        state = FakeGalleryStateRepository(version=0, clock=clock)
        manager = GalleryManager(
            templates,
            state,
            embedder_version=EMBEDDER_VERSION,
            embedding_dim=DIM,
            clock=clock,
        )
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            gallery=manager,
            clock=clock,
        )
        assert pipeline.stats().gallery_version == 0
        assert pipeline.stats().gallery_stale is False

        # 空底库阶段识别为陌生人
        first = emit(pipeline, image, clock)
        assert first.events_emitted[0].decision_reason == "stranger"

        state.bump(clock.now())
        outcome = manager.reload()
        assert outcome.reloaded is True
        assert pipeline.stats().gallery_version == 1

        pipeline.reset_tracking()
        clock.advance(6.0)
        second = emit(pipeline, image, clock)
        assert second.events_emitted[0].person_id == "p1"
        assert second.events_emitted[0].decision_reason == "allowed"

    def test_gallery_provider_stale_flag_reported(self) -> None:
        provider = StaticGalleryProvider(make_gallery(version=7), stale=True)
        pipeline = make_pipeline(gallery=provider)
        stats = pipeline.stats()
        assert stats.gallery_version == 7
        assert stats.gallery_stale is True
        health = pipeline.health()
        assert health["gallery_stale"] is True
        assert health["status"] == "ok"


# --------------------------------------------------------------------------- 端到端允许通行


class TestAllowedFlow:
    def test_two_frames_emit_allowed_event_with_snapshot(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        clock = FakeClock()
        detector = FakeFaceDetector(default=[det()])
        events = FakeEventRepository(clock=clock)
        media = FakeMediaStore()
        actuator = FakeActuator()
        pipeline = make_pipeline(
            detector=detector,
            events=events,
            media=media,
            actuator=actuator,
            clock=clock,
        )

        first = run_frame(pipeline, image, clock, frame_id=10)
        assert first.processed is True
        assert first.frame_id == 10
        assert first.face_count == 0
        assert first.detections_count == 1
        assert first.events_emitted == ()
        assert first.skipped_reason is None
        assert events.records == []
        assert actuator.calls == 0

        clock.advance(0.05)
        second = run_frame(pipeline, image, clock, frame_id=11)
        assert second.processed is True
        assert second.frame_id == 11
        assert second.face_count == 1
        assert second.detections_count == 1
        assert len(second.events_emitted) == 1
        assert second.events_failed == 0
        assert second.events_suppressed == 0
        assert second.skipped_reason is None
        assert second.error is None
        assert second.total_ms >= 0.0

        assert len(events.records) == 1
        record = events.records[0]
        assert second.events_emitted[0] is record
        assert record.id == "evt-1"
        assert record.occurred_at == clock.now()
        assert record.person_id == "p1"
        assert record.person_no_snapshot == "E001"
        assert record.person_name_snapshot == "Alice"
        assert record.decision == "allowed"
        assert record.decision_reason == "allowed"
        assert record.similarity == pytest.approx(1.0, abs=1e-6)
        assert record.threshold_snapshot == 0.45
        assert record.face_count == 1
        assert record.track_id == 1
        assert record.landmarks is None
        assert record.snapshot_path == SNAPSHOT_PATH
        assert record.snapshot_status == "stored"
        assert record.created_at == clock.now()

        assert SNAPSHOT_PATH in media.files
        data = media.files[SNAPSHOT_PATH]
        assert data.startswith(b"\xff\xd8")
        decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None
        assert decoded.shape == (480, 640, 3)

        assert actuator.calls == 1
        assert actuator.events == [record]

        recorded = find_logs(caplog, "event_recorded")
        assert len(recorded) == 1
        log = recorded[0]
        assert log.levelno == logging.INFO
        assert log.event_id == "evt-1"
        assert log.track_id == 1
        assert log.person_id == "p1"
        assert log.decision == "allowed"
        assert log.decision_reason == "allowed"
        assert log.similarity == pytest.approx(1.0, abs=1e-6)
        assert log.face_count == 1
        assert log.snapshot_path == SNAPSHOT_PATH
        assert log.snapshot_status == "stored"

        stats = pipeline.stats()
        assert stats.frames_processed == 2
        assert stats.detections_total == 2
        assert stats.recognition_attempts == 1
        assert stats.events_emitted == 1
        assert stats.events_failed == 0
        assert stats.events_suppressed == 0
        assert stats.snapshot_failures == 0
        assert stats.actuator_failures == 0
        assert stats.last_frame_ms is not None
        assert stats.degraded is False

    def test_snapshot_path_uses_local_timezone_and_explicit_now(
        self, image: np.ndarray
    ) -> None:
        clock = FakeClock()
        now_utc = datetime(2026, 1, 15, 20, 0, tzinfo=UTC)  # 东八区为 1 月 16 日 04:00
        local_tz = timezone(timedelta(hours=8))
        events = FakeEventRepository(clock=clock)
        renderer = RecordingRenderer()
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            events=events,
            clock=clock,
            params=make_params(local_tz=local_tz),
            snapshot_renderer=renderer,
        )
        pipeline.process_frame(
            Frame(image=image, captured_at=now_utc, frame_id=0), now_utc=now_utc
        )
        pipeline.process_frame(
            Frame(image=image, captured_at=now_utc, frame_id=1), now_utc=now_utc
        )
        assert len(events.records) == 1
        record = events.records[0]
        assert record.occurred_at == now_utc
        assert record.snapshot_path == "snapshots/2026/01/16/evt-1.jpg"
        assert record.created_at == clock.now()
        assert len(renderer.calls) == 1


# --------------------------------------------------------------------------- 去重与冷却


class TestDedupAndCooldown:
    def test_same_track_emits_only_once(self, image: np.ndarray) -> None:
        clock = FakeClock()
        events = FakeEventRepository(clock=clock)
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            events=events,
            clock=clock,
        )
        second = emit(pipeline, image, clock)
        assert len(second.events_emitted) == 1

        clock.advance(0.05)
        third = run_frame(pipeline, image, clock, frame_id=2)
        assert third.processed is True
        assert third.events_emitted == ()
        assert third.events_suppressed == 1
        assert third.events_failed == 0
        assert len(events.records) == 1
        stats = pipeline.stats()
        assert stats.events_emitted == 1
        assert stats.events_suppressed == 1
        assert stats.recognition_reuses == 1
        assert stats.recognition_attempts == 1

    def test_new_track_same_person_suppressed_within_cooldown(self, image: np.ndarray) -> None:
        clock = FakeClock()
        events = FakeEventRepository(clock=clock)
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            events=events,
            clock=clock,
        )
        emit(pipeline, image, clock)
        recorded_at = clock.now()
        assert pipeline.cooldown.last_triggered(("person", "p1")) == recorded_at

        pipeline.reset_tracking()
        clock.advance(1.0)
        second = emit(pipeline, image, clock)
        assert second.face_count == 1
        assert second.events_emitted == ()
        assert second.events_suppressed == 1
        assert len(events.records) == 1
        assert pipeline.stats().events_suppressed == 1

    def test_cooldown_expires_at_exact_boundary(self, image: np.ndarray) -> None:
        clock = FakeClock()
        events = FakeEventRepository(clock=clock)
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            events=events,
            clock=clock,
        )
        emit(pipeline, image, clock)
        recorded_at = clock.now()
        pipeline.reset_tracking()

        clock.set(recorded_at + timedelta(seconds=4.95))
        run_frame(pipeline, image, clock, frame_id=2)  # tentative
        clock.set(recorded_at + timedelta(seconds=5.0))
        assert clock.now() - recorded_at == timedelta(seconds=5)
        result = run_frame(pipeline, image, clock, frame_id=3)
        assert len(result.events_emitted) == 1
        assert result.events_emitted[0].id == "evt-2"
        assert result.events_suppressed == 0
        assert len(events.records) == 2

    def test_zero_cooldown_disables_suppression(self, image: np.ndarray) -> None:
        clock = FakeClock()
        events = FakeEventRepository(clock=clock)
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            events=events,
            clock=clock,
            params=make_params(cooldown_seconds=0.0),
        )
        emit(pipeline, image, clock)
        pipeline.reset_tracking()
        clock.advance(0.01)
        second = emit(pipeline, image, clock)
        assert len(second.events_emitted) == 1
        assert len(events.records) == 2

    def test_stranger_event_and_global_cooldown(self, image: np.ndarray) -> None:
        clock = FakeClock()
        events = FakeEventRepository(clock=clock)
        actuator = FakeActuator()
        renderer = RecordingRenderer()
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            embedder=FakeFaceEmbedder(dim=DIM, default_vector=VEC_STRANGER),
            events=events,
            actuator=actuator,
            clock=clock,
            snapshot_renderer=renderer,
        )
        result = emit(pipeline, image, clock)
        assert len(result.events_emitted) == 1
        record = result.events_emitted[0]
        assert record.decision == "denied"
        assert record.decision_reason == "stranger"
        assert record.person_id is None
        assert record.person_no_snapshot is None
        assert record.person_name_snapshot is None
        assert record.similarity == pytest.approx(0.0, abs=1e-6)
        assert record.snapshot_status == "stored"
        assert actuator.calls == 0
        assert renderer.calls[0][0].label == "stranger | stranger"
        assert renderer.calls[0][0].allowed is False
        assert renderer.calls[0][0].highlight is True

        pipeline.reset_tracking()
        clock.advance(1.0)
        second = emit(pipeline, image, clock)
        assert second.events_emitted == ()
        assert second.events_suppressed == 1
        assert len(events.records) == 1

    def test_ambiguous_match_event_and_global_cooldown(self, image: np.ndarray) -> None:
        clock = FakeClock()
        events = FakeEventRepository(clock=clock)
        actuator = FakeActuator()
        renderer = RecordingRenderer()
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            embedder=FakeFaceEmbedder(dim=DIM, default_vector=VEC_MID),
            events=events,
            actuator=actuator,
            clock=clock,
            params=make_params(ambiguity_margin=0.1),
            snapshot_renderer=renderer,
        )
        result = emit(pipeline, image, clock)
        assert len(result.events_emitted) == 1
        record = result.events_emitted[0]
        assert record.decision == "denied"
        assert record.decision_reason == "ambiguous_match"
        assert record.person_id is None
        # VEC_MID=[0.7, 0.7, 0, 0] 归一化后与两个模板的余弦相似度均为 1/sqrt(2)
        assert record.similarity == pytest.approx(2**-0.5, abs=1e-6)
        assert actuator.calls == 0
        assert renderer.calls[0][0].label == "ambiguous | ambiguous_match"

        pipeline.reset_tracking()
        clock.advance(1.0)
        second = emit(pipeline, image, clock)
        assert second.events_emitted == ()
        assert second.events_suppressed == 1
        assert len(events.records) == 1


# --------------------------------------------------------------------------- 通行决策


class TestDecisions:
    @pytest.mark.parametrize(
        ("record_kwargs", "expected_reason", "expected_allowed"),
        [
            ({}, "allowed", True),
            ({"person_status": "disabled"}, "person_disabled", False),
            ({"valid_from": date(2026, 1, 16)}, "permission_not_yet_valid", False),
            ({"valid_until": date(2026, 1, 14)}, "permission_expired", False),
            (
                {"schedules": (ScheduleData(weekdays_mask=1, start_minute=0, end_minute=600),)},
                "out_of_schedule",
                False,
            ),
            (
                {"schedules": (ScheduleData(weekdays_mask=8, start_minute=0, end_minute=600),)},
                "allowed",
                True,
            ),
        ],
    )
    def test_permission_matrix(
        self,
        image: np.ndarray,
        record_kwargs: dict[str, Any],
        expected_reason: str,
        expected_allowed: bool,
    ) -> None:
        clock = FakeClock()
        record = make_template_record(
            "p1",
            person_no="E001",
            person_name="Alice",
            vector=VEC_A,
            **record_kwargs,
        )
        actuator = FakeActuator()
        renderer = RecordingRenderer()
        events = FakeEventRepository(clock=clock)
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            gallery=make_gallery(records=[record]),
            actuator=actuator,
            events=events,
            clock=clock,
            snapshot_renderer=renderer,
        )
        result = emit(pipeline, image, clock)
        assert len(result.events_emitted) == 1
        emitted = result.events_emitted[0]
        assert emitted.person_id == "p1"
        assert emitted.person_no_snapshot == "E001"
        assert emitted.person_name_snapshot == "Alice"
        assert emitted.decision == ("allowed" if expected_allowed else "denied")
        assert emitted.decision_reason == expected_reason
        assert actuator.calls == (1 if expected_allowed else 0)
        annotation = renderer.calls[0][0]
        assert annotation.label == f"Alice | {expected_reason}"
        assert annotation.allowed is expected_allowed
        assert annotation.highlight is True

    @pytest.mark.parametrize(
        ("passed", "expected_reason", "expected_decision"),
        [(True, "allowed", "allowed"), (False, "liveness_failed", "denied")],
    )
    def test_liveness_result_participates_in_decision(
        self,
        image: np.ndarray,
        passed: bool,
        expected_reason: str,
        expected_decision: str,
    ) -> None:
        clock = FakeClock()
        liveness = FixedLiveness(passed)
        actuator = FakeActuator()
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            liveness=liveness,
            actuator=actuator,
            clock=clock,
        )
        result = emit(pipeline, image, clock)
        assert len(result.events_emitted) == 1
        emitted = result.events_emitted[0]
        assert emitted.decision == expected_decision
        assert emitted.decision_reason == expected_reason
        assert len(liveness.calls) == 1
        assert actuator.calls == (1 if passed else 0)

    def test_multiple_faces_denied_and_snapshot_rendered_once(
        self, image: np.ndarray
    ) -> None:
        clock = FakeClock()
        detector = FakeFaceDetector(default=[det(BBOX), det(BBOX2)])
        embedder = FakeFaceEmbedder(vectors=[VEC_A, VEC_B], dim=DIM)
        renderer = RecordingRenderer()
        actuator = FakeActuator()
        events = FakeEventRepository(clock=clock)
        media = FakeMediaStore()
        pipeline = make_pipeline(
            detector=detector,
            embedder=embedder,
            events=events,
            media=media,
            actuator=actuator,
            clock=clock,
            snapshot_renderer=renderer,
        )
        result = emit(pipeline, image, clock)
        assert result.face_count == 2
        assert result.detections_count == 2
        assert len(result.events_emitted) == 2

        first, second = result.events_emitted
        assert first.id == "evt-1"
        assert first.track_id == 1
        assert first.person_id == "p1"
        assert first.decision == "denied"
        assert first.decision_reason == "multiple_faces"
        assert first.face_count == 2
        assert first.snapshot_path == "snapshots/2026/01/15/evt-1.jpg"
        assert second.id == "evt-2"
        assert second.track_id == 2
        assert second.person_id == "p2"
        assert second.decision == "denied"
        assert second.decision_reason == "multiple_faces"
        assert second.face_count == 2
        assert second.snapshot_path == "snapshots/2026/01/15/evt-2.jpg"
        assert set(media.files) == {
            "snapshots/2026/01/15/evt-1.jpg",
            "snapshots/2026/01/15/evt-2.jpg",
        }
        assert actuator.calls == 0
        assert len(embedder.calls) == 2
        # 同帧两条事件只渲染一次抓拍
        assert len(renderer.calls) == 1
        annotations = renderer.calls[0]
        assert [ann.track_id for ann in annotations] == [1, 2]
        assert [ann.label for ann in annotations] == [
            "Alice | multiple_faces",
            "Bob | multiple_faces",
        ]
        assert all(ann.allowed is False for ann in annotations)
        assert all(ann.highlight is True for ann in annotations)


# --------------------------------------------------------------------------- 身份标签


class TestAnnotations:
    @pytest.mark.parametrize(
        ("name", "person_no", "expected_label"),
        [
            ("Alice", "E001", "Alice | allowed"),
            ("张三", "E001", "E001 | allowed"),
            ("李四", "工号-1", "person#p1 | allowed"),
        ],
    )
    def test_identity_label_ascii_fallbacks(
        self,
        image: np.ndarray,
        name: str,
        person_no: str,
        expected_label: str,
    ) -> None:
        clock = FakeClock()
        renderer = RecordingRenderer()
        gallery = make_gallery(
            records=[
                make_template_record(
                    "p1", person_no=person_no, person_name=name, vector=VEC_A
                )
            ]
        )
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            gallery=gallery,
            clock=clock,
            snapshot_renderer=renderer,
        )
        result = emit(pipeline, image, clock)
        assert len(result.events_emitted) == 1
        assert len(renderer.calls) == 1
        annotations = renderer.calls[0]
        assert len(annotations) == 1
        annotation = annotations[0]
        assert isinstance(annotation, BoxAnnotation)
        assert annotation.label == expected_label
        assert annotation.allowed is True
        assert annotation.highlight is True
        assert annotation.track_id == 1
        assert annotation.bbox == pytest.approx(BBOX)

    def test_low_quality_and_recognized_tracks_annotated_together(
        self, image: np.ndarray
    ) -> None:
        clock = FakeClock()
        small = det((100.0, 100.0, 160.0, 160.0))
        normal = det(BBOX2)
        embeds = FakeFaceEmbedder(dim=DIM, default_vector=VEC_A)
        renderer = RecordingRenderer()
        events = FakeEventRepository(clock=clock)
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[small, normal]),
            embedder=embeds,
            events=events,
            clock=clock,
            snapshot_renderer=renderer,
        )
        result = emit(pipeline, image, clock)
        assert result.face_count == 2
        assert result.detections_count == 2
        assert len(result.events_emitted) == 1
        emitted = result.events_emitted[0]
        assert emitted.track_id == 2
        assert emitted.decision_reason == "multiple_faces"
        assert emitted.face_count == 2

        stats = pipeline.stats()
        assert stats.recognition_attempts == 2
        assert stats.recognition_rejected == 1
        assert len(embeds.calls) == 1

        assert len(renderer.calls) == 1
        by_track = {ann.track_id: ann for ann in renderer.calls[0]}
        assert by_track[1].label == "face#1 | low_quality:face_too_small"
        assert by_track[1].allowed is None
        assert by_track[1].highlight is False
        assert by_track[2].label == "Alice | multiple_faces"
        assert by_track[2].allowed is False
        assert by_track[2].highlight is True


# --------------------------------------------------------------------------- 质量门槛


def run_rejected(
    pipeline: FramePipeline,
    image: np.ndarray,
    clock: FakeClock,
    caplog: pytest.LogCaptureFixture,
    expected_reason: str,
) -> tuple[FrameResult, Any]:
    result = emit(pipeline, image, clock)
    assert result.processed is True
    assert result.face_count == 1
    assert result.events_emitted == ()
    stats = pipeline.stats()
    assert stats.recognition_rejected == 1
    assert stats.recognition_attempts == 1
    assert stats.events_emitted == 0
    logs = find_logs(caplog, "recognition_quality_rejected")
    assert [rec.reason for rec in logs] == [expected_reason]
    return result, logs[0]


class TestQualityRejections:
    def test_face_too_small(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        clock = FakeClock()
        embeds = FakeFaceEmbedder(dim=DIM, default_vector=VEC_A)
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det((100.0, 100.0, 160.0, 160.0))]),
            embedder=embeds,
            clock=clock,
        )
        _, log = run_rejected(pipeline, image, clock, caplog, "face_too_small")
        assert embeds.calls == []
        assert log.track_id == 1
        assert log.det_score == pytest.approx(0.9)
        assert log.face_size_px == pytest.approx(60.0)
        assert log.face_ratio == pytest.approx(60.0 / 480.0)
        assert log.blur_score is None

    def test_face_ratio_too_small(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        clock = FakeClock()
        embeds = FakeFaceEmbedder(dim=DIM, default_vector=VEC_A)
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            embedder=embeds,
            clock=clock,
            params=make_params(quality=QualityThresholds(min_face_ratio=0.5)),
        )
        _, log = run_rejected(pipeline, image, clock, caplog, "face_ratio_too_small")
        assert embeds.calls == []
        assert log.face_size_px == pytest.approx(200.0)
        assert log.face_ratio == pytest.approx(200.0 / 480.0)
        assert log.blur_score is None

    def test_low_det_score(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        clock = FakeClock()
        embeds = FakeFaceEmbedder(dim=DIM, default_vector=VEC_A)
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det(score=0.9)]),
            embedder=embeds,
            clock=clock,
            params=make_params(quality=QualityThresholds(min_det_score=0.95)),
        )
        _, log = run_rejected(pipeline, image, clock, caplog, "low_det_score")
        assert embeds.calls == []
        assert log.det_score == pytest.approx(0.9)
        assert log.blur_score is None

    def test_blurry_aligned_face(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        clock = FakeClock()
        aligner = ConstantAligner(128)
        embeds = FakeFaceEmbedder(dim=DIM, default_vector=VEC_A)
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            aligner=aligner,
            embedder=embeds,
            clock=clock,
        )
        _, log = run_rejected(pipeline, image, clock, caplog, "blurry")
        assert aligner.calls == 1
        assert embeds.calls == []
        assert log.det_score == pytest.approx(0.9)
        assert log.face_size_px == pytest.approx(200.0)
        assert log.face_ratio == pytest.approx(200.0 / 480.0)
        assert log.blur_score == pytest.approx(0.0)

    def test_landmarks_missing(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        clock = FakeClock()
        embeds = FakeFaceEmbedder(dim=DIM, default_vector=VEC_A)
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det(landmarks=None)]),
            embedder=embeds,
            clock=clock,
        )
        _, log = run_rejected(pipeline, image, clock, caplog, "landmarks_missing")
        assert embeds.calls == []
        assert log.det_score is None
        assert log.face_size_px is None
        assert log.blur_score is None

    def test_landmarks_invalid(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        clock = FakeClock()
        outside = (
            (700.0, 100.0),
            (720.0, 100.0),
            (710.0, 200.0),
            (705.0, 250.0),
            (715.0, 250.0),
        )
        embeds = FakeFaceEmbedder(dim=DIM, default_vector=VEC_A)
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det(landmarks=outside)]),
            embedder=embeds,
            clock=clock,
        )
        run_rejected(pipeline, image, clock, caplog, "landmarks_invalid")
        assert embeds.calls == []

    @pytest.mark.parametrize(
        "aligned",
        [None, np.zeros((64, 64, 3), dtype=np.uint8), np.ones((112, 112, 3), dtype=np.float32)],
        ids=["none", "wrong-shape", "wrong-dtype"],
    )
    def test_alignment_failed(
        self,
        image: np.ndarray,
        caplog: pytest.LogCaptureFixture,
        aligned: Any,
    ) -> None:
        caplog.set_level(logging.INFO)
        clock = FakeClock()
        aligner = FixedAligner(aligned)
        embeds = FakeFaceEmbedder(dim=DIM, default_vector=VEC_A)
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            aligner=aligner,
            embedder=embeds,
            clock=clock,
        )
        run_rejected(pipeline, image, clock, caplog, "alignment_failed")
        assert aligner.calls == 1
        assert embeds.calls == []


# --------------------------------------------------------------------------- 抓拍与落库失败


class TestSnapshotAndPersistence:
    def test_media_write_failure_marks_snapshot_missing(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        clock = FakeClock()
        media = FakeMediaStore()
        media.fail_writes_remaining = 1
        actuator = FakeActuator()
        events = FakeEventRepository(clock=clock)
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            events=events,
            media=media,
            actuator=actuator,
            clock=clock,
            snapshot_renderer=RecordingRenderer(b"SNAP-JPEG"),
        )
        result = emit(pipeline, image, clock)
        assert len(result.events_emitted) == 1
        record = result.events_emitted[0]
        assert record.snapshot_path is None
        assert record.snapshot_status == "missing"
        assert media.files == {}
        assert actuator.calls == 1
        assert pipeline.stats().snapshot_failures == 1
        logs = find_logs(caplog, "snapshot_write_failed")
        assert len(logs) == 1
        log = logs[0]
        assert log.levelno == logging.WARNING
        assert log.event_id == "evt-1"
        assert log.track_id == 1
        assert log.path == SNAPSHOT_PATH
        assert log.error == "磁盘写入失败"
        assert log.error_type == "MediaStoreError"

    def test_renderer_exception_redacts_error_and_marks_missing(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        clock = FakeClock()
        events = FakeEventRepository(clock=clock)
        renderer = RecordingRenderer(error=RuntimeError("渲染 rtsp://admin:secret@host 失败"))
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            events=events,
            clock=clock,
            snapshot_renderer=renderer,
        )
        result = emit(pipeline, image, clock)
        assert len(result.events_emitted) == 1
        record = result.events_emitted[0]
        assert record.snapshot_path is None
        assert record.snapshot_status == "missing"
        assert record.decision_reason == "allowed"
        assert pipeline.stats().snapshot_failures == 1
        logs = find_logs(caplog, "snapshot_write_failed")
        assert len(logs) == 1
        log = logs[0]
        assert "secret" not in log.error
        assert "admin:secret" not in log.error
        assert log.error == "渲染 rtsp://host 失败"
        assert getattr(log, "error_type", None) is None

    def test_renderer_non_bytes_result_reported_as_error(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        clock = FakeClock()
        events = FakeEventRepository(clock=clock)
        renderer = RecordingRenderer(result="not-bytes")
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            events=events,
            clock=clock,
            snapshot_renderer=renderer,
        )
        result = emit(pipeline, image, clock)
        record = result.events_emitted[0]
        assert record.snapshot_path is None
        assert record.snapshot_status == "missing"
        logs = find_logs(caplog, "snapshot_write_failed")
        assert len(logs) == 1
        assert "bytes" in logs[0].error
        assert "str" in logs[0].error

    def test_event_write_failure_retries_next_frame(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.ERROR)
        clock = FakeClock()
        events = FakeEventRepository(clock=clock)
        events.fail_remaining = 1
        actuator = FakeActuator()
        renderer = RecordingRenderer()
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            events=events,
            actuator=actuator,
            clock=clock,
            snapshot_renderer=renderer,
        )
        second = emit(pipeline, image, clock)
        assert second.processed is True
        assert second.events_emitted == ()
        assert second.events_failed == 1
        assert second.events_suppressed == 0
        assert events.records == []
        assert actuator.calls == 0
        logs = find_logs(caplog, "event_write_failed")
        assert len(logs) == 1
        log = logs[0]
        assert log.levelno == logging.ERROR
        assert log.event_id == "evt-1"
        assert log.track_id == 1
        assert log.person_id == "p1"
        assert log.decision == "allowed"
        assert log.decision_reason == "allowed"
        assert log.similarity == pytest.approx(1.0, abs=1e-6)
        assert log.face_count == 1
        assert log.snapshot_path == SNAPSHOT_PATH
        assert log.snapshot_status == "stored"
        assert log.error == "事件写入失败"
        assert log.error_type == "RepositoryError"
        assert pipeline.stats().events_failed == 1
        assert pipeline.stats().events_emitted == 0

        # 下一帧复用识别结果，冷却未记录 → 重试成功
        clock.advance(0.05)
        third = run_frame(pipeline, image, clock, frame_id=2)
        assert len(third.events_emitted) == 1
        assert third.events_emitted[0].id == "evt-2"
        assert third.events_suppressed == 0
        assert len(events.records) == 1
        assert actuator.calls == 1
        stats = pipeline.stats()
        assert stats.events_emitted == 1
        assert stats.events_failed == 1
        assert stats.recognition_attempts == 1
        assert stats.recognition_reuses == 1


# --------------------------------------------------------------------------- 执行器


class TestActuator:
    def test_actuator_failure_logged_and_counted(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.ERROR)
        clock = FakeClock()
        events = FakeEventRepository(clock=clock)
        media = FakeMediaStore()
        actuator = FakeActuator(fail=True)
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            events=events,
            media=media,
            actuator=actuator,
            clock=clock,
            snapshot_renderer=RecordingRenderer(),
        )
        result = emit(pipeline, image, clock)
        assert len(result.events_emitted) == 1
        assert len(events.records) == 1
        assert actuator.calls == 1
        assert SNAPSHOT_PATH in media.files
        assert pipeline.stats().actuator_failures == 1
        logs = find_logs(caplog, "actuator_failed")
        assert len(logs) == 1
        log = logs[0]
        assert log.levelno == logging.ERROR
        assert log.event_id == "evt-1"
        assert log.person_id == "p1"
        assert log.error == "执行器故障"
        assert log.error_type == "RuntimeError"


# --------------------------------------------------------------------------- 帧校验


class TestFrameValidation:
    @pytest.mark.parametrize(
        "bad_image",
        [
            None,
            b"not-an-image",
            np.zeros((10, 10), dtype=np.uint8),
            np.zeros((10, 10, 3), dtype=np.float32),
            np.zeros((10, 10, 4), dtype=np.uint8),
            np.zeros((0, 10, 3), dtype=np.uint8),
        ],
        ids=["none", "bytes", "2d", "float32", "4ch", "empty"],
    )
    def test_invalid_image_skipped(
        self, bad_image: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        clock = FakeClock()
        detector = FakeFaceDetector(default=[det()])
        pipeline = make_pipeline(detector=detector, clock=clock)
        result = pipeline.process_frame(
            Frame(image=bad_image, captured_at=clock.now(), frame_id=5)
        )
        assert result.processed is False
        assert result.frame_id == 5
        assert result.skipped_reason == "invalid_image"
        assert result.error is None
        assert detector.calls == []
        stats = pipeline.stats()
        assert stats.frames_skipped_invalid == 1
        assert stats.frames_processed == 0
        assert stats.last_frame_ms is None
        logs = find_logs(caplog, "frame_dropped")
        assert len(logs) == 1
        assert logs[0].reason == "invalid_image"
        assert logs[0].frame_id == 5

    @pytest.mark.parametrize(
        "bad_ts",
        [datetime(2026, 1, 15, 4, 0, 0), None, "2026-01-15T04:00:00+00:00"],
        ids=["naive", "none", "str"],
    )
    def test_invalid_timestamp_skipped(
        self, image: np.ndarray, bad_ts: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        clock = FakeClock()
        detector = FakeFaceDetector(default=[det()])
        pipeline = make_pipeline(detector=detector, clock=clock)
        result = pipeline.process_frame(Frame(image=image, captured_at=bad_ts, frame_id=6))
        assert result.processed is False
        assert result.frame_id == 6
        assert result.skipped_reason == "invalid_frame"
        assert detector.calls == []
        assert pipeline.stats().frames_skipped_invalid == 1
        logs = find_logs(caplog, "frame_dropped")
        assert [rec.reason for rec in logs] == ["invalid_frame"]
        assert logs[0].frame_id == 6

    def test_stale_frame_boundary(self, image: np.ndarray) -> None:
        clock = FakeClock()
        detector = FakeFaceDetector(default=[])
        pipeline = make_pipeline(detector=detector, clock=clock)
        newest_allowed = clock.now() - timedelta(milliseconds=1500)
        ok = pipeline.process_frame(Frame(image=image, captured_at=newest_allowed))
        assert ok.processed is True
        assert detector.calls == [image]

        stale = pipeline.process_frame(
            Frame(
                image=image,
                captured_at=clock.now() - timedelta(milliseconds=1501),
                frame_id=9,
            )
        )
        assert stale.processed is False
        assert stale.frame_id == 9
        assert stale.skipped_reason == "stale_frame"
        assert len(detector.calls) == 1
        stats = pipeline.stats()
        assert stats.frames_skipped_stale == 1
        assert stats.frames_processed == 1

    def test_stale_frame_logs_age(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        clock = FakeClock()
        pipeline = make_pipeline(clock=clock)
        result = pipeline.process_frame(
            Frame(image=image, captured_at=clock.now() - timedelta(milliseconds=2000), frame_id=3)
        )
        assert result.skipped_reason == "stale_frame"
        logs = find_logs(caplog, "frame_dropped")
        assert len(logs) == 1
        log = logs[0]
        assert log.reason == "stale_frame"
        assert log.age_ms == pytest.approx(2000.0)
        assert log.max_frame_age_ms == 1500
        assert log.frame_id == 3

    def test_future_timestamp_processed(self, image: np.ndarray) -> None:
        clock = FakeClock()
        pipeline = make_pipeline(clock=clock)
        result = pipeline.process_frame(
            Frame(image=image, captured_at=clock.now() + timedelta(seconds=10))
        )
        assert result.processed is True
        assert pipeline.stats().frames_skipped_stale == 0

    def test_naive_now_utc_rejected_before_processing(self, image: np.ndarray) -> None:
        clock = FakeClock()
        detector = FakeFaceDetector(default=[det()])
        pipeline = make_pipeline(detector=detector, clock=clock)
        naive = datetime(2026, 1, 15, 4, 0, 0)
        with pytest.raises(ValueError, match="时区"):
            pipeline.process_frame(Frame(image=image, captured_at=clock.now()), now_utc=naive)
        assert detector.calls == []
        stats = pipeline.stats()
        assert stats.frames_skipped_invalid == 0
        assert stats.frames_processed == 0

    def test_explicit_now_utc_overrides_clock(self, image: np.ndarray) -> None:
        clock = FakeClock()
        detector = FakeFaceDetector(default=[det()])
        pipeline = make_pipeline(detector=detector, clock=clock)
        later = clock.now() + timedelta(seconds=2)
        result = pipeline.process_frame(
            Frame(image=image, captured_at=clock.now()), now_utc=later
        )
        assert result.processed is False
        assert result.skipped_reason == "stale_frame"
        assert detector.calls == []


# --------------------------------------------------------------------------- 非法检测结果


class TestInvalidDetection:
    def test_filters_invalid_detections_with_warnings(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        clock = FakeClock()
        bad_bbox = FaceDetection(bbox=(1.0, 2.0, 3.0), score=0.9, landmarks=None)  # type: ignore[arg-type]
        nan_score = FaceDetection(bbox=BBOX, score=float("nan"), landmarks=None)
        reversed_box = FaceDetection(
            bbox=(100.0, 100.0, 50.0, 50.0), score=0.9, landmarks=None
        )
        detector = FakeFaceDetector(default=[bad_bbox, nan_score, reversed_box])
        pipeline = make_pipeline(detector=detector, clock=clock)
        result = run_frame(pipeline, image, clock)
        assert result.processed is True
        assert result.detections_count == 0
        assert result.face_count == 0
        assert pipeline.stats().detections_total == 0
        logs = find_logs(caplog, "invalid_detection")
        assert len(logs) == 3
        assert all(log.levelno == logging.WARNING for log in logs)
        assert "bbox" in logs[0].error
        assert logs[0].error_type == "ValueError"
        assert "score" in logs[1].error
        assert logs[1].error_type == "ValidationError"
        assert "bbox" in logs[2].error
        assert logs[2].error_type == "ValidationError"

    def test_keeps_valid_detection_when_others_invalid(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        clock = FakeClock()
        detector = FakeFaceDetector(
            default=[FaceDetection(bbox=(1.0, 2.0, 3.0), score=0.9), det()]
        )
        pipeline = make_pipeline(detector=detector, clock=clock)
        first = run_frame(pipeline, image, clock)
        assert first.detections_count == 1
        clock.advance(0.05)
        second = run_frame(pipeline, image, clock)
        assert len(second.events_emitted) == 1
        assert pipeline.stats().detections_total == 2
        assert len(find_logs(caplog, "invalid_detection")) == 2


# --------------------------------------------------------------------------- 单帧异常与降级


class TestErrorsAndDegradation:
    def test_detector_exception_redacts_credentials(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.ERROR)
        clock = FakeClock()
        detector = FakeFaceDetector(
            [RuntimeError("连接 rtsp://admin:secret@host 失败")],
            default=[],
        )
        pipeline = make_pipeline(detector=detector, clock=clock)
        result = run_frame(pipeline, image, clock, frame_id=4)
        assert result.processed is False
        assert result.frame_id == 4
        assert result.skipped_reason == "error"
        assert result.error == "连接 rtsp://host 失败"
        assert "secret" not in result.error
        assert "admin:secret" not in result.error
        assert pipeline.consecutive_errors == 1
        assert pipeline.degraded is False
        stats = pipeline.stats()
        assert stats.frames_errored == 1
        assert stats.frames_processed == 0
        assert stats.consecutive_errors == 1
        assert stats.last_frame_ms is not None
        logs = find_logs(caplog, "unhandled_exception")
        assert len(logs) == 1
        log = logs[0]
        assert log.levelno == logging.ERROR
        assert log.frame_id == 4
        assert log.error == "连接 rtsp://host 失败"
        assert log.error_type == "RuntimeError"
        assert log.consecutive_errors == 1
        assert log.exc_info is not None

    def test_embedder_exception_reported(self, image: np.ndarray) -> None:
        clock = FakeClock()
        embedder = FakeFaceEmbedder(
            vectors=[EmbeddingError("特征提取失败")],
            dim=DIM,
            default_vector=VEC_A,
        )
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            embedder=embedder,
            clock=clock,
        )
        result = emit(pipeline, image, clock)
        assert result.processed is False
        assert result.skipped_reason == "error"
        assert result.error == "特征提取失败"
        stats = pipeline.stats()
        assert stats.frames_processed == 1
        assert stats.frames_errored == 1
        assert stats.consecutive_errors == 1
        assert pipeline.consecutive_errors == 1

    @pytest.mark.parametrize(
        ("vector", "match"),
        [
            (np.full(DIM, np.nan, dtype=np.float32), "NaN"),
            (np.zeros(DIM, dtype=np.float32), "模长过小"),
            (np.ones((DIM, 1), dtype=np.float32), "维度不符"),
        ],
        ids=["nan", "zero", "wrong-dim"],
    )
    def test_invalid_embedding_rejected(
        self, image: np.ndarray, vector: np.ndarray, match: str
    ) -> None:
        clock = FakeClock()
        embedder = StubEmbedder(vector)
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            embedder=embedder,
            clock=clock,
        )
        result = emit(pipeline, image, clock)
        assert result.processed is False
        assert result.skipped_reason == "error"
        assert result.error is not None
        assert match in result.error
        assert pipeline.stats().frames_errored == 1

    def test_not_degraded_until_threshold_exceeded(self, image: np.ndarray) -> None:
        clock = FakeClock()
        detector = FakeFaceDetector([RuntimeError("boom"), RuntimeError("boom")], default=[])
        pipeline = make_pipeline(
            detector=detector,
            clock=clock,
            params=make_params(max_consecutive_errors=2),
        )
        first = run_frame(pipeline, image, clock)
        assert pipeline.consecutive_errors == 1
        assert pipeline.degraded is False
        assert first.skipped_reason == "error"
        second = run_frame(pipeline, image, clock)
        assert pipeline.consecutive_errors == 2
        assert pipeline.degraded is False
        assert second.skipped_reason == "error"
        assert pipeline.stats().degraded is False
        assert pipeline.stats().as_dict()["status"] == "ok"

    def test_degraded_warning_logged_once_and_recovers(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        clock = FakeClock()
        detector = FakeFaceDetector([RuntimeError("boom")] * 4, default=[])
        pipeline = make_pipeline(
            detector=detector,
            clock=clock,
            params=make_params(max_consecutive_errors=2),
        )
        results = [run_frame(pipeline, image, clock, frame_id=i) for i in range(4)]
        assert [result.processed for result in results] == [False] * 4
        assert [result.skipped_reason for result in results] == ["error"] * 4
        assert [result.frame_id for result in results] == [0, 1, 2, 3]
        assert all(result.error == "boom" for result in results)
        assert pipeline.consecutive_errors == 4
        assert pipeline.degraded is True

        degraded_logs = find_logs(caplog, "pipeline_degraded")
        assert len(degraded_logs) == 1
        log = degraded_logs[0]
        assert log.levelno == logging.WARNING
        assert log.consecutive_errors == 3
        assert log.max_consecutive_errors == 2
        assert log.frame_id == 2
        assert log.last_error == "boom"

        stats = pipeline.stats()
        assert stats.frames_errored == 4
        assert stats.consecutive_errors == 4
        assert stats.degraded is True
        assert stats.as_dict()["status"] == "degraded"

        recovered = run_frame(pipeline, image, clock, frame_id=4)
        assert recovered.processed is True
        assert pipeline.consecutive_errors == 0
        assert pipeline.degraded is False
        stats = pipeline.stats()
        assert stats.frames_processed == 1
        assert stats.degraded is False
        assert stats.consecutive_errors == 0
        assert stats.as_dict()["status"] == "ok"
        assert len(find_logs(caplog, "unhandled_exception")) == 4


# --------------------------------------------------------------------------- 识别节流


class TestRecognitionThrottle:
    def test_reuses_analysis_within_interval(self, image: np.ndarray) -> None:
        clock = FakeClock()
        t0 = clock.now()
        embeds = FakeFaceEmbedder(dim=DIM, default_vector=VEC_A)
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            embedder=embeds,
            clock=clock,
        )
        pipeline.process_frame(Frame(image=image, captured_at=t0, frame_id=0))
        assert pipeline.stats().recognition_attempts == 0

        clock.set(t0 + timedelta(seconds=0.05))
        second = run_frame(pipeline, image, clock, frame_id=1)
        assert len(second.events_emitted) == 1
        assert pipeline.stats().recognition_attempts == 1
        assert len(embeds.calls) == 1

        clock.set(t0 + timedelta(seconds=0.25))  # 距上次识别 0.2s < 0.5s
        third = run_frame(pipeline, image, clock, frame_id=2)
        assert third.events_suppressed == 1
        assert pipeline.stats().recognition_attempts == 1
        assert pipeline.stats().recognition_reuses == 1
        assert len(embeds.calls) == 1

        clock.set(t0 + timedelta(seconds=0.55))  # 距上次识别恰好 0.5s
        fourth = run_frame(pipeline, image, clock, frame_id=3)
        assert fourth.events_suppressed == 1
        assert pipeline.stats().recognition_attempts == 2
        assert pipeline.stats().recognition_reuses == 1
        assert len(embeds.calls) == 2

        clock.set(t0 + timedelta(seconds=0.15))  # 时钟回拨视为未到期
        fifth = run_frame(pipeline, image, clock, frame_id=4)
        assert fifth.events_suppressed == 1
        assert pipeline.stats().recognition_attempts == 2
        assert pipeline.stats().recognition_reuses == 2
        assert len(embeds.calls) == 2

    def test_zero_interval_recognizes_every_frame(self, image: np.ndarray) -> None:
        clock = FakeClock()
        embeds = FakeFaceEmbedder(dim=DIM, default_vector=VEC_A)
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            embedder=embeds,
            clock=clock,
            params=make_params(recognition_interval_ms=0),
        )
        first = run_frame(pipeline, image, clock, frame_id=0)
        assert first.face_count == 0
        assert pipeline.stats().recognition_attempts == 0
        clock.advance(0.05)
        second = run_frame(pipeline, image, clock, frame_id=1)
        assert len(second.events_emitted) == 1
        third = run_frame(pipeline, image, clock, frame_id=2)
        assert third.events_suppressed == 1
        stats = pipeline.stats()
        assert stats.recognition_attempts == 2
        assert stats.recognition_reuses == 0
        assert len(embeds.calls) == 2


# --------------------------------------------------------------------------- 预览发布


class TestPreview:
    def test_first_frame_published_even_without_faces(self, image: np.ndarray) -> None:
        clock = FakeClock()
        publisher = FakePreviewPublisher()
        pipeline = make_pipeline(clock=clock, preview_publisher=publisher)
        result = run_frame(pipeline, image, clock, frame_id=2)
        assert result.processed is True
        assert len(publisher.published) == 1
        jpeg, captured_at = publisher.published[0]
        assert captured_at == clock.now()
        assert jpeg[:2] == b"\xff\xd8"
        stats = pipeline.stats()
        assert stats.preview_published == 1
        assert stats.preview_failures == 0

    def test_publish_throttled_by_preview_fps(self, image: np.ndarray) -> None:
        clock = FakeClock()
        t0 = clock.now()
        publisher = FakePreviewPublisher()
        pipeline = make_pipeline(clock=clock, preview_publisher=publisher)
        run_frame(pipeline, image, clock)
        assert publisher.calls == 1

        clock.set(t0 + timedelta(seconds=0.05))
        run_frame(pipeline, image, clock)
        assert publisher.calls == 1

        clock.set(t0 + timedelta(seconds=0.1))
        run_frame(pipeline, image, clock)
        assert publisher.calls == 2
        assert [ts for _, ts in publisher.published] == [
            t0,
            t0 + timedelta(seconds=0.1),
        ]
        assert pipeline.stats().preview_published == 2

    def test_publish_failure_logged_and_retried_immediately(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        clock = FakeClock()
        t0 = clock.now()
        publisher = FakePreviewPublisher()
        pipeline = make_pipeline(clock=clock, preview_publisher=publisher)
        run_frame(pipeline, image, clock)
        assert len(publisher.published) == 1

        publisher.fail = True
        clock.set(t0 + timedelta(seconds=0.1))
        failed = run_frame(pipeline, image, clock, frame_id=3)
        assert failed.processed is True
        assert publisher.calls == 2
        assert len(publisher.published) == 1
        stats = pipeline.stats()
        assert stats.preview_failures == 1
        assert stats.preview_published == 1
        logs = find_logs(caplog, "preview_publish_failed")
        assert len(logs) == 1
        log = logs[0]
        assert log.levelno == logging.WARNING
        assert log.frame_id == 3
        assert log.error == "预览发布失败"
        assert log.error_type == "RuntimeError"

        # 失败不更新上次发布时间：同一时刻即可重试成功
        publisher.fail = False
        retried = run_frame(pipeline, image, clock, frame_id=4)
        assert retried.processed is True
        assert publisher.calls == 3
        assert len(publisher.published) == 2
        stats = pipeline.stats()
        assert stats.preview_published == 2
        assert stats.preview_failures == 1


# --------------------------------------------------------------------------- 统计与健康检查


class TestStatsAndLogging:
    def test_initial_stats_and_health(self) -> None:
        pipeline = make_pipeline()
        stats = pipeline.stats()
        assert isinstance(stats, PipelineStats)
        assert stats.frames_processed == 0
        assert stats.frames_skipped_stale == 0
        assert stats.frames_skipped_invalid == 0
        assert stats.frames_errored == 0
        assert stats.detections_total == 0
        assert stats.recognition_attempts == 0
        assert stats.recognition_reuses == 0
        assert stats.recognition_rejected == 0
        assert stats.events_emitted == 0
        assert stats.events_failed == 0
        assert stats.events_suppressed == 0
        assert stats.snapshot_failures == 0
        assert stats.actuator_failures == 0
        assert stats.preview_published == 0
        assert stats.preview_failures == 0
        assert stats.consecutive_errors == 0
        assert stats.max_consecutive_errors == 20
        assert stats.degraded is False
        assert stats.last_frame_ms is None
        assert stats.gallery_version == 1
        assert stats.gallery_stale is False
        health = pipeline.health()
        assert health == stats.as_dict()
        assert set(health) == HEALTH_KEYS
        assert health["status"] == "ok"

    def test_health_reflects_processing_counters(self, image: np.ndarray) -> None:
        clock = FakeClock()
        pipeline = make_pipeline(
            detector=FakeFaceDetector(default=[det()]),
            clock=clock,
        )
        emit(pipeline, image, clock)
        health = pipeline.health()
        assert health["status"] == "ok"
        assert health["frames_processed"] == 2
        assert health["detections_total"] == 2
        assert health["recognition_attempts"] == 1
        assert health["events_emitted"] == 1
        assert health["events_suppressed"] == 0
        assert health["gallery_version"] == 1
        assert health["last_frame_ms"] is not None
        assert health["last_frame_ms"] >= 0.0

    def test_periodic_stats_logged_by_interval(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        clock = FakeClock()
        mono = {"now": 0.0}

        def perf_counter() -> float:
            return mono["now"]

        pipeline = make_pipeline(
            clock=clock,
            perf_counter=perf_counter,
            params=make_params(stats_log_interval_seconds=60.0),
        )
        run_frame(pipeline, image, clock, frame_id=0)
        assert find_logs(caplog, "pipeline_stats") == []

        mono["now"] = 60.0
        run_frame(pipeline, image, clock, frame_id=1)
        logs = find_logs(caplog, "pipeline_stats")
        assert len(logs) == 1
        log = logs[0]
        assert log.levelno == logging.INFO
        assert log.status == "ok"
        assert log.degraded is False
        assert log.frames_processed == 2
        assert log.detections_total == 0
        assert log.events_emitted == 0
        assert log.gallery_version == 1
        assert log.last_frame_ms == pytest.approx(0.0)

        mono["now"] = 100.0  # 距上次记录日志仅 40s，不再记录
        run_frame(pipeline, image, clock, frame_id=2)
        assert len(find_logs(caplog, "pipeline_stats")) == 1

    def test_stats_log_disabled_when_interval_zero(
        self, image: np.ndarray, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        clock = FakeClock()
        mono = {"now": 0.0}
        pipeline = make_pipeline(
            clock=clock,
            perf_counter=lambda: mono["now"],
            params=make_params(stats_log_interval_seconds=0.0),
        )
        run_frame(pipeline, image, clock)
        mono["now"] = 1_000_000.0
        run_frame(pipeline, image, clock)
        assert find_logs(caplog, "pipeline_stats") == []
