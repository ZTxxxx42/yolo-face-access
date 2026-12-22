"""底库快照构建、开放集匹配与版本化重载单元测试。"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pytest
from _helpers import (
    DEFAULT_NOW,
    DIM,
    EMBEDDER_VERSION,
    VEC_A,
    VEC_B,
    VEC_MID,
    VEC_STRANGER,
    FakeClock,
    FakeGalleryStateRepository,
    FakeTemplateRepository,
    make_gallery,
    make_template_record,
)

from face_access.application.ports import ScheduleData
from face_access.domain.enums import MatchOutcome, PersonStatus
from face_access.domain.permission import AccessSchedule
from face_access.inference.gallery import (
    GalleryBuildError,
    GalleryManager,
    GalleryReloadError,
    GallerySnapshot,
)

NAIVE_NOW = datetime(2026, 1, 15, 4, 0, 0)


def build(
    records: list[Any],
    *,
    version: int = 1,
    embedder_version: str = EMBEDDER_VERSION,
    embedding_dim: int = DIM,
    now: datetime = DEFAULT_NOW,
    logger: logging.Logger | None = None,
) -> GallerySnapshot:
    return GallerySnapshot.build(
        records,
        version=version,
        embedder_version=embedder_version,
        embedding_dim=embedding_dim,
        now=now,
        logger=logger,
    )


def skip_records(caplog: pytest.LogCaptureFixture) -> list[Any]:
    return [
        r for r in caplog.records if getattr(r, "event", None) == "gallery_template_skipped"
    ]


# --------------------------------------------------------------------------- GallerySnapshot.build


class TestGallerySnapshotBuild:
    def test_builds_readonly_normalized_matrix(self) -> None:
        records = [
            make_template_record("p1", raw_embedding=None, vector=np.array([3.0, 4.0, 0, 0])),
            make_template_record("p2", vector=np.array([0, 0, 0, 2.0])),
        ]
        snapshot = build(records, version=3)
        assert snapshot.version == 3
        assert snapshot.loaded_at == DEFAULT_NOW
        assert snapshot.embedder_version == EMBEDDER_VERSION
        assert snapshot.embedding_dim == DIM
        assert snapshot.template_matrix.shape == (2, DIM)
        assert snapshot.template_matrix.dtype == np.float32
        assert snapshot.template_matrix.flags.writeable is False
        with pytest.raises(ValueError):
            snapshot.template_matrix[0, 0] = 1.0
        np.testing.assert_allclose(snapshot.template_matrix[0], [0.6, 0.8, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(snapshot.template_matrix[1], [0.0, 0.0, 0.0, 1.0], atol=1e-6)
        assert snapshot.template_person_ids == ("p1", "p2")
        assert set(snapshot.persons) == {"p1", "p2"}
        assert snapshot.template_count == 2
        assert snapshot.usable_template_count == 2
        assert snapshot.skipped_model_mismatch == 0
        assert snapshot.skipped_invalid == 0
        with pytest.raises(TypeError):
            snapshot.persons["x"] = None  # type: ignore[index]

    def test_empty_gallery_matrix_shape(self) -> None:
        snapshot = build([], version=0, embedding_dim=8)
        assert snapshot.template_matrix.shape == (0, 8)
        assert snapshot.template_matrix.dtype == np.float32
        assert snapshot.template_person_ids == ()
        assert snapshot.persons == {}
        assert snapshot.template_count == 0
        assert snapshot.usable_template_count == 0

    def test_disabled_person_is_kept_in_persons(self) -> None:
        record = make_template_record("p3", person_status="disabled", vector=VEC_A)
        snapshot = build([record])
        person = snapshot.persons["p3"]
        assert person.status is PersonStatus.DISABLED
        assert person.person_no == "NO-p3"
        assert person.name == "Person-p3"
        assert snapshot.usable_template_count == 1

    def test_person_snapshot_fields_and_schedules(self) -> None:
        valid_from = datetime(2026, 1, 1, tzinfo=UTC).date()
        valid_until = datetime(2026, 12, 31, tzinfo=UTC).date()
        schedule = ScheduleData(weekdays_mask=0b0011111, start_minute=480, end_minute=1080)
        record = make_template_record(
            "p1",
            person_no="E001",
            person_name="张三",
            valid_from=valid_from,
            valid_until=valid_until,
            schedules=(schedule,),
        )
        snapshot = build([record])
        person = snapshot.persons["p1"]
        assert person.person_id == "p1"
        assert person.person_no == "E001"
        assert person.name == "张三"
        assert person.valid_from == valid_from
        assert person.valid_until == valid_until
        assert person.schedules == (
            AccessSchedule(weekdays_mask=0b0011111, start_minute=480, end_minute=1080),
        )

    def test_same_person_multiple_templates(self) -> None:
        normalized_mid = VEC_MID / np.linalg.norm(VEC_MID)
        records = [
            make_template_record("p1", template_id="t1", vector=VEC_A),
            make_template_record("p1", template_id="t2", vector=normalized_mid),
        ]
        snapshot = build(records)
        assert snapshot.template_person_ids == ("p1", "p1")
        assert len(snapshot.persons) == 1
        assert snapshot.usable_template_count == 2
        assert snapshot.template_count == 2
        result = snapshot.match_embedding(VEC_A, threshold=0.5)
        assert result.outcome is MatchOutcome.MATCHED
        assert result.person_id == "p1"
        assert result.similarity == pytest.approx(1.0, abs=1e-6)

    def test_model_version_mismatch_skipped(self, caplog: pytest.LogCaptureFixture) -> None:
        records = [
            make_template_record("p1", vector=VEC_A, embedder_version="old-model:111111111111"),
            make_template_record("p2", vector=VEC_B),
        ]
        with caplog.at_level(logging.WARNING):
            snapshot = build(records)
        assert snapshot.skipped_model_mismatch == 1
        assert snapshot.skipped_invalid == 0
        assert snapshot.template_count == 1
        assert snapshot.usable_template_count == 1
        assert snapshot.template_person_ids == ("p2",)
        assert "p1" not in snapshot.persons

        skipped = skip_records(caplog)
        assert len(skipped) == 1
        assert skipped[0].reason == "embedder_version_mismatch"
        assert skipped[0].person_id == "p1"
        assert skipped[0].template_embedder_version == "old-model:111111111111"
        assert skipped[0].current_embedder_version == EMBEDDER_VERSION

    def test_embedding_dim_mismatch_skipped(self, caplog: pytest.LogCaptureFixture) -> None:
        record = make_template_record(
            "p1", vector=VEC_A, raw_embedding=b"\x00" * 32, embedding_dim=8
        )
        with caplog.at_level(logging.WARNING):
            snapshot = build([record])
        assert snapshot.skipped_invalid == 1
        assert snapshot.template_count == 1
        assert snapshot.usable_template_count == 0
        assert snapshot.template_matrix.shape == (0, DIM)
        skipped = skip_records(caplog)
        assert skipped[0].reason == "embedding_dim_mismatch"
        assert skipped[0].template_embedding_dim == 8
        assert skipped[0].current_embedding_dim == DIM

    def test_corrupt_embedding_bytes_skipped(self, caplog: pytest.LogCaptureFixture) -> None:
        record = make_template_record("p1", raw_embedding=b"\x00\x01", embedding_dim=DIM)
        with caplog.at_level(logging.WARNING):
            snapshot = build([record])
        assert snapshot.skipped_invalid == 1
        assert snapshot.usable_template_count == 0
        assert snapshot.template_count == 1
        assert skip_records(caplog)[0].reason == "embedding_decode_failed"

    def test_non_finite_embedding_skipped(self, caplog: pytest.LogCaptureFixture) -> None:
        record = make_template_record("p1", vector=np.array([float("nan"), 0.0, 0.0, 0.0]))
        with caplog.at_level(logging.WARNING):
            snapshot = build([record])
        assert snapshot.skipped_invalid == 1
        assert snapshot.usable_template_count == 0
        assert skip_records(caplog)[0].reason == "embedding_non_finite"

    def test_zero_norm_embedding_skipped(self, caplog: pytest.LogCaptureFixture) -> None:
        record = make_template_record("p1", vector=np.zeros(4))
        with caplog.at_level(logging.WARNING):
            snapshot = build([record])
        assert snapshot.skipped_invalid == 1
        assert snapshot.usable_template_count == 0
        assert skip_records(caplog)[0].reason == "embedding_zero_norm"

    def test_inconsistent_person_info_raises(self) -> None:
        records = [
            make_template_record("p1", person_name="Alice", vector=VEC_A),
            make_template_record("p1", person_name="Alicia", vector=VEC_B),
        ]
        with pytest.raises(GalleryBuildError, match="不一致"):
            build(records)

    def test_invalid_status_raises(self) -> None:
        record = make_template_record("p1", person_status="frozen")
        with pytest.raises(GalleryBuildError, match="状态非法"):
            build([record])

    def test_invalid_schedule_raises(self) -> None:
        record = make_template_record(
            "p1", schedules=(ScheduleData(weekdays_mask=0, start_minute=0, end_minute=60),)
        )
        with pytest.raises(GalleryBuildError, match="快照数据非法"):
            build([record])

    def test_invalid_person_fields_raise(self) -> None:
        record = make_template_record("p1", person_name="   ")
        with pytest.raises(GalleryBuildError, match="快照数据非法"):
            build([record])

    @pytest.mark.parametrize("version", [-1, True, "1", 1.5, None])
    def test_invalid_version(self, version: Any) -> None:
        with pytest.raises(GalleryBuildError, match="版本"):
            GallerySnapshot.build(
                [],
                version=version,
                embedder_version=EMBEDDER_VERSION,
                embedding_dim=DIM,
                now=DEFAULT_NOW,
            )

    @pytest.mark.parametrize("embedder_version", ["", "   ", 123, None])
    def test_invalid_embedder_version(self, embedder_version: Any) -> None:
        with pytest.raises(GalleryBuildError, match="embedder_version"):
            GallerySnapshot.build(
                [],
                version=1,
                embedder_version=embedder_version,
                embedding_dim=DIM,
                now=DEFAULT_NOW,
            )

    @pytest.mark.parametrize("embedding_dim", [0, -4, True, 4.0, "4"])
    def test_invalid_embedding_dim(self, embedding_dim: Any) -> None:
        with pytest.raises(GalleryBuildError, match="embedding_dim"):
            GallerySnapshot.build(
                [],
                version=1,
                embedder_version=EMBEDDER_VERSION,
                embedding_dim=embedding_dim,
                now=DEFAULT_NOW,
            )

    def test_naive_now_rejected(self) -> None:
        with pytest.raises(GalleryBuildError, match="时区"):
            build([], now=NAIVE_NOW)


# --------------------------------------------------------------------------- 匹配与查询


class TestGallerySnapshotMatch:
    def test_matched(self) -> None:
        snapshot = make_gallery()
        result = snapshot.match_embedding(VEC_A, threshold=0.5)
        assert result.outcome is MatchOutcome.MATCHED
        assert result.person_id == "p1"
        assert result.similarity == pytest.approx(1.0)
        assert result.second_similarity == pytest.approx(0.0)

    def test_threshold_equality_matches(self) -> None:
        snapshot = make_gallery()
        result = snapshot.match_embedding(VEC_B, threshold=1.0)
        assert result.outcome is MatchOutcome.MATCHED
        assert result.person_id == "p2"

    def test_stranger_with_non_empty_gallery_keeps_top_similarity(self) -> None:
        snapshot = make_gallery()
        result = snapshot.match_embedding(VEC_STRANGER, threshold=0.5)
        assert result.outcome is MatchOutcome.STRANGER
        assert result.person_id is None
        assert result.similarity == pytest.approx(0.0)

    def test_empty_gallery_always_stranger(self) -> None:
        snapshot = make_gallery(records=[])
        result = snapshot.match_embedding(VEC_A, threshold=-1.0)
        assert result.outcome is MatchOutcome.STRANGER
        assert result.person_id is None
        assert result.similarity is None

    def test_ambiguous_with_margin(self) -> None:
        snapshot = make_gallery()
        result = snapshot.match_embedding(VEC_MID, threshold=0.5, ambiguity_margin=0.1)
        assert result.outcome is MatchOutcome.AMBIGUOUS
        assert result.person_id is None
        assert result.similarity == pytest.approx(0.7)
        assert result.second_similarity == pytest.approx(0.7)

    def test_zero_margin_picks_best(self) -> None:
        snapshot = make_gallery()
        result = snapshot.match_embedding(VEC_MID, threshold=0.5, ambiguity_margin=0.0)
        assert result.outcome is MatchOutcome.MATCHED
        assert result.person_id in {"p1", "p2"}

    def test_dimension_mismatch_raises(self) -> None:
        snapshot = make_gallery()
        with pytest.raises(GalleryBuildError, match="维度"):
            snapshot.match_embedding([1.0, 0.0, 0.0], threshold=0.5)
        with pytest.raises(GalleryBuildError, match="维度"):
            snapshot.match_embedding([[1.0, 0.0, 0.0, 0.0]], threshold=0.5)

    def test_non_finite_query_raises(self) -> None:
        snapshot = make_gallery()
        with pytest.raises(ValueError, match="非有限"):
            snapshot.match_embedding([float("nan"), 0.0, 0.0, 0.0], threshold=0.5)

    def test_person_lookup(self) -> None:
        snapshot = make_gallery()
        assert snapshot.person(None) is None
        assert snapshot.person("missing") is None
        person = snapshot.person("p1")
        assert person is not None
        assert person.name == "Alice"
        assert person.person_no == "E001"

    def test_summary(self) -> None:
        snapshot = make_gallery()
        summary = snapshot.summary()
        assert summary == {
            "version": 1,
            "embedder_version": EMBEDDER_VERSION,
            "loaded_at": DEFAULT_NOW.isoformat(),
            "persons": 2,
            "template_count": 2,
            "usable_template_count": 2,
            "skipped_model_mismatch": 0,
            "skipped_invalid": 0,
        }


# --------------------------------------------------------------------------- GalleryManager


class StopEventFake:
    """模拟 threading.Event 的轮询退出控制。"""

    def __init__(self, wait_results: list[bool]) -> None:
        self.wait_results = list(wait_results)
        self.waits: list[float] = []
        self._set = False

    def is_set(self) -> bool:
        return self._set

    def set(self) -> None:
        self._set = True

    def wait(self, timeout: float) -> bool:
        self.waits.append(timeout)
        result = self.wait_results.pop(0) if self.wait_results else True
        self._set = result
        return result


def make_manager(
    *,
    records: list[Any] | None = None,
    state_version: int = 0,
    clock: FakeClock | None = None,
    templates: FakeTemplateRepository | None = None,
    state: FakeGalleryStateRepository | None = None,
    poll_interval_seconds: float = 2.0,
    sleep: Any = None,
    perf_counter: Any = None,
) -> tuple[GalleryManager, FakeTemplateRepository, FakeGalleryStateRepository, FakeClock]:
    clock = clock or FakeClock()
    if records is None:
        records = [
            make_template_record("p1", person_no="E001", person_name="Alice", vector=VEC_A),
            make_template_record("p2", person_no="E002", person_name="Bob", vector=VEC_B),
        ]
    templates = templates or FakeTemplateRepository(records)
    state = state or FakeGalleryStateRepository(state_version, clock=clock)
    kwargs: dict[str, Any] = {}
    if sleep is not None:
        kwargs["sleep"] = sleep
    if perf_counter is not None:
        kwargs["perf_counter"] = perf_counter
    manager = GalleryManager(
        templates,
        state,
        embedder_version=f"  {EMBEDDER_VERSION}  ",
        embedding_dim=DIM,
        clock=clock,
        poll_interval_seconds=poll_interval_seconds,
        **kwargs,
    )
    return manager, templates, state, clock


class TestGalleryManagerConstruction:
    def test_initial_state(self) -> None:
        manager, _, _, clock = make_manager()
        assert manager.initialized is False
        assert manager.stale is False
        assert manager.last_error is None
        assert manager.embedder_version == EMBEDDER_VERSION
        assert manager.embedding_dim == DIM
        assert manager.poll_interval_seconds == 2.0
        snapshot = manager.current()
        assert snapshot.version == 0
        assert snapshot.template_matrix.shape == (0, DIM)
        assert snapshot.loaded_at == clock.now()

        status = manager.status()
        assert status.version == 0
        assert status.initialized is False
        assert status.stale is False
        assert status.persons == 0
        assert status.template_count == 0
        assert status.usable_template_count == 0
        assert status.skipped_model_mismatch == 0
        assert status.skipped_invalid == 0
        assert status.loaded_at == DEFAULT_NOW
        assert status.embedder_version == EMBEDDER_VERSION
        assert status.embedding_dim == DIM
        assert status.last_error is None
        assert status.last_reload_duration_ms is None
        assert status.reload_count == 0

        encoded = status.to_dict()
        assert encoded["initialized"] is False
        assert encoded["loaded_at"] == DEFAULT_NOW.isoformat()
        assert encoded["last_error"] is None
        assert encoded["reload_count"] == 0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"embedder_version": ""},
            {"embedder_version": "  "},
            {"embedding_dim": 0},
            {"embedding_dim": True},
            {"embedding_dim": 4.0},
            {"poll_interval_seconds": 0},
            {"poll_interval_seconds": -1.0},
        ],
    )
    def test_constructor_validation(self, kwargs: dict[str, Any]) -> None:
        params: dict[str, Any] = {
            "embedder_version": EMBEDDER_VERSION,
            "embedding_dim": DIM,
            "clock": FakeClock(),
        }
        params.update(kwargs)
        with pytest.raises(ValueError):
            GalleryManager(FakeTemplateRepository(), FakeGalleryStateRepository(), **params)


class TestGalleryManagerReload:
    def test_first_reload_builds_snapshot(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        ticks = iter([10.0, 10.25])
        manager, templates, state, _ = make_manager(
            state_version=3, perf_counter=lambda: next(ticks)
        )
        with caplog.at_level(logging.INFO):
            outcome = manager.reload()
        assert outcome.reloaded is True
        assert outcome.error is None
        assert outcome.stale is False
        assert outcome.snapshot.version == 3
        assert outcome.snapshot.template_person_ids == ("p1", "p2")
        assert outcome.duration_ms == pytest.approx(250.0)
        assert manager.current() is outcome.snapshot
        assert manager.initialized is True
        assert manager.stale is False
        assert manager.last_error is None
        assert templates.calls == 1
        assert state.version_calls == 1

        status = manager.status()
        assert status.initialized is True
        assert status.reload_count == 1
        assert status.last_reload_duration_ms == pytest.approx(250.0)
        assert status.version == 3

        records = [
            r for r in caplog.records if getattr(r, "event", None) == "gallery_reloaded"
        ]
        assert len(records) == 1
        record = records[0]
        assert record.levelno == logging.INFO
        assert record.version == 3
        assert record.persons == 2
        assert record.templates == 2
        assert record.usable_templates == 2
        assert record.skipped_model_mismatch == 0
        assert record.skipped_invalid == 0
        assert record.embedder_version == EMBEDDER_VERSION
        assert record.duration_ms == pytest.approx(250.0)

    def test_same_version_skips_rebuild(self) -> None:
        manager, templates, state, _ = make_manager(state_version=2)
        first = manager.reload()
        assert first.reloaded is True
        second = manager.reload()
        assert second.reloaded is False
        assert second.error is None
        assert second.stale is False
        assert second.snapshot is first.snapshot
        assert templates.calls == 1
        assert manager.status().reload_count == 1

        # 版本变化触发重建
        state.version = 5
        templates.records.append(make_template_record("p3", vector=VEC_STRANGER))
        third = manager.reload()
        assert third.reloaded is True
        assert third.snapshot.version == 5
        assert third.snapshot.usable_template_count == 3
        assert templates.calls == 2
        assert manager.status().reload_count == 2

    def test_force_reload_rebuilds_same_version(self) -> None:
        manager, templates, _, _ = make_manager(state_version=2)
        manager.reload()
        outcome = manager.reload(force=True)
        assert outcome.reloaded is True
        assert outcome.snapshot.version == 2
        assert templates.calls == 2
        assert manager.status().reload_count == 2

    def test_reload_failure_keeps_old_snapshot_and_marks_stale(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        manager, templates, state, _ = make_manager(state_version=2)
        good = manager.reload()
        assert good.reloaded is True

        state.version = 4
        templates.error = RuntimeError("数据库锁定 rtsp://admin:secret123@10.0.0.1/live")
        with caplog.at_level(logging.INFO):
            outcome = manager.reload()
        assert outcome.reloaded is False
        assert outcome.stale is True
        assert outcome.snapshot is good.snapshot
        assert outcome.error is not None
        assert "secret123" not in outcome.error
        assert "数据库锁定" in outcome.error
        assert manager.current() is good.snapshot
        assert manager.stale is True
        assert manager.initialized is True
        assert manager.last_error == outcome.error
        assert manager.status().reload_count == 1
        assert manager.status().version == 2
        assert manager.status().stale is True

        failed = [
            r for r in caplog.records if getattr(r, "event", None) == "gallery_reload_failed"
        ]
        assert len(failed) == 1
        record = failed[0]
        assert record.levelno == logging.ERROR
        assert record.error == outcome.error
        assert record.error_type == "RuntimeError"
        assert record.previous_version == 2
        assert record.attempted_version == 4
        assert record.stale is True
        assert record.initialized is True

    def test_reload_recovers_after_failure(self) -> None:
        manager, templates, state, _ = make_manager(state_version=2)
        manager.reload()
        state.version = 4
        templates.error = RuntimeError("暂时不可用")
        failed = manager.reload()
        assert failed.stale is True

        # stale 状态下即使版本号未变也会重试
        templates.error = None
        recovered = manager.reload()
        assert recovered.reloaded is True
        assert recovered.stale is False
        assert recovered.error is None
        assert recovered.snapshot.version == 4
        assert manager.stale is False
        assert manager.last_error is None
        assert manager.status().reload_count == 2

    def test_version_query_failure(self) -> None:
        manager, _, state, _ = make_manager(state_version=2)
        manager.reload()
        state.get_version_error = RuntimeError("无法读取底库版本")
        outcome = manager.reload()
        assert outcome.reloaded is False
        assert outcome.stale is True
        assert outcome.error == "无法读取底库版本"
        assert outcome.snapshot.version == 2
        assert manager.stale is True

    def test_error_without_message_uses_exception_type(self) -> None:
        manager, templates, _, _ = make_manager(state_version=2)
        templates.error = RuntimeError()
        outcome = manager.reload()
        assert outcome.stale is True
        assert outcome.error == "RuntimeError"

    def test_perf_counter_duration_on_failure(self) -> None:
        ticks = iter([1.0, 1.5])
        manager, templates, _, _ = make_manager(
            state_version=2, perf_counter=lambda: next(ticks)
        )
        templates.error = RuntimeError("坏了")
        outcome = manager.reload()
        assert outcome.duration_ms == pytest.approx(500.0)
        assert manager.status().last_reload_duration_ms == pytest.approx(500.0)


class TestGalleryManagerInitialize:
    def test_initialize_success_first_attempt(self) -> None:
        sleeps: list[float] = []
        manager, templates, _, _ = make_manager(state_version=1, sleep=sleeps.append)
        snapshot = manager.initialize(max_attempts=3, retry_delay_s=0.5)
        assert snapshot.version == 1
        assert manager.initialized is True
        assert templates.calls == 1
        assert sleeps == []

    def test_initialize_retries_then_succeeds(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        sleeps: list[float] = []
        manager, templates, _, _ = make_manager(
            state_version=1,
            sleep=lambda sec: (sleeps.append(sec), setattr(templates, "error", None)),
        )
        templates.error = RuntimeError("首次失败")
        with caplog.at_level(logging.WARNING):
            snapshot = manager.initialize(max_attempts=3, retry_delay_s=0.25)
        assert snapshot.version == 1
        assert sleeps == [0.25]
        assert templates.calls == 2
        retries = [
            r for r in caplog.records if getattr(r, "event", None) == "gallery_init_retry"
        ]
        assert len(retries) == 1
        assert retries[0].attempt == 1
        assert retries[0].max_attempts == 3
        assert retries[0].retry_delay_s == 0.25
        assert retries[0].error == "首次失败"

    def test_initialize_exhausts_attempts(self) -> None:
        sleeps: list[float] = []
        manager, templates, _, _ = make_manager(state_version=1, sleep=sleeps.append)
        templates.error = RuntimeError("一直失败")
        with pytest.raises(GalleryReloadError) as exc_info:
            manager.initialize(max_attempts=3, retry_delay_s=0.0)
        message = str(exc_info.value)
        assert "已尝试 3 次" in message
        assert "一直失败" in message
        assert sleeps == [0.0, 0.0]
        assert templates.calls == 3
        assert manager.initialized is False
        assert manager.stale is True

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_attempts": 0},
            {"max_attempts": -1},
            {"max_attempts": True},
            {"max_attempts": 1.5},
            {"retry_delay_s": -0.1},
        ],
    )
    def test_initialize_validation(self, kwargs: dict[str, Any]) -> None:
        manager, _, _, _ = make_manager()
        with pytest.raises(ValueError):
            manager.initialize(**kwargs)


class TestGalleryManagerPollForever:
    def test_poll_loop_uses_interval_and_reloads(self) -> None:
        manager, templates, state, _ = make_manager(state_version=1)
        manager.initialize()
        stop = StopEventFake([False, False, True])
        state.version = 2
        manager.poll_forever(stop, interval_seconds=0.1)  # type: ignore[arg-type]
        assert stop.waits == [0.1, 0.1, 0.1]
        # initialize 1 次 + 轮询首次重建 1 次；第二次轮询版本未变，跳过重建
        assert templates.calls == 2
        assert manager.current().version == 2

    def test_poll_loop_default_interval(self) -> None:
        manager, _, _, _ = make_manager(state_version=1, poll_interval_seconds=2.5)
        stop = StopEventFake([True])
        manager.poll_forever(stop)  # type: ignore[arg-type]
        assert stop.waits == [2.5]

    def test_poll_loop_stops_when_already_set(self) -> None:
        manager, templates, _, _ = make_manager(state_version=1)
        stop = StopEventFake([False])
        stop.set()
        manager.poll_forever(stop, interval_seconds=0.1)  # type: ignore[arg-type]
        assert stop.waits == []
        assert templates.calls == 0

    def test_poll_loop_logs_unexpected_exception_and_continues(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        manager, _, _, _ = make_manager(state_version=1)

        def raising_reload(*, force: bool = False) -> Any:
            raise RuntimeError("轮询炸了 secret=abc")

        monkeypatch.setattr(manager, "reload", raising_reload)
        stop = StopEventFake([False, False, True])
        with caplog.at_level(logging.ERROR):
            manager.poll_forever(stop, interval_seconds=0.1)  # type: ignore[arg-type]
        assert len(stop.waits) == 3
        failed = [
            r for r in caplog.records if getattr(r, "event", None) == "gallery_poll_failed"
        ]
        assert len(failed) == 2
        assert failed[0].error_type == "RuntimeError"
        assert "轮询炸了" in failed[0].error

    def test_poll_interval_validation(self) -> None:
        manager, _, _, _ = make_manager()
        stop = StopEventFake([True])
        with pytest.raises(ValueError, match="interval_seconds"):
            manager.poll_forever(stop, interval_seconds=0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="interval_seconds"):
            manager.poll_forever(stop, interval_seconds=-1.0)  # type: ignore[arg-type]
