"""事件去重领域测试（轨迹级标志 + 身份级冷却表，DESIGN 5.2 / 10.2）。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from face_access.domain.dedup import (
    AMBIGUOUS_KEY,
    STRANGER_KEY,
    CooldownTable,
    dedup_key_for_match,
    is_in_cooldown,
    person_dedup_key,
    should_emit_event,
)
from face_access.domain.enums import MatchOutcome
from face_access.domain.errors import ValidationError
from face_access.domain.recognition import RecognitionResult

T0 = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)


def _at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


# --- 纯函数 ---


def test_should_emit_requires_track_flag_false() -> None:
    assert should_emit_event(False, None, T0, 5.0) is True
    assert should_emit_event(True, None, T0, 5.0) is False


def test_cooldown_boundary_is_strictly_less_than() -> None:
    assert is_in_cooldown(None, T0, 5.0) is False
    assert is_in_cooldown(T0, _at(4.999), 5.0) is True
    assert is_in_cooldown(T0, _at(5.0), 5.0) is False
    assert is_in_cooldown(T0, _at(6.0), 5.0) is False
    # 时钟回拨：now 早于上次事件仍视为冷却中
    assert is_in_cooldown(T0, T0 - timedelta(seconds=1), 5.0) is True


def test_should_emit_event_applies_cooldown() -> None:
    assert should_emit_event(False, T0, _at(4.9), 5.0) is False
    assert should_emit_event(False, T0, _at(5.0), 5.0) is True
    assert should_emit_event(True, T0, _at(10.0), 5.0) is False


def test_zero_cooldown_disables_suppression() -> None:
    assert is_in_cooldown(T0, T0, 0.0) is False
    assert should_emit_event(False, T0, T0, 0.0) is True


def test_invalid_inputs_rejected() -> None:
    with pytest.raises(ValueError):
        is_in_cooldown(T0, T0, -1.0)
    with pytest.raises(ValueError):
        is_in_cooldown(T0, datetime(2026, 3, 1, 12, 0), 5.0)
    with pytest.raises(ValueError):
        is_in_cooldown(T0, T0, float("nan"))
    with pytest.raises(ValueError):
        CooldownTable(-0.5)
    with pytest.raises(ValueError):
        CooldownTable().should_trigger(False, STRANGER_KEY, datetime(2026, 3, 1, 12, 0))


# --- 去重键 ---


def test_dedup_keys_for_recognition_results() -> None:
    matched = RecognitionResult(
        outcome=MatchOutcome.MATCHED,
        person_id="p-001",
        similarity=0.9,
        second_similarity=None,
    )
    stranger = RecognitionResult(
        outcome=MatchOutcome.STRANGER, person_id=None, similarity=0.1, second_similarity=None
    )
    ambiguous = RecognitionResult(
        outcome=MatchOutcome.AMBIGUOUS, person_id=None, similarity=0.8, second_similarity=0.79
    )
    assert person_dedup_key("p-001") == ("person", "p-001")
    assert dedup_key_for_match(matched) == ("person", "p-001")
    assert dedup_key_for_match(stranger) == STRANGER_KEY == ("stranger", None)
    assert dedup_key_for_match(ambiguous) == AMBIGUOUS_KEY == ("ambiguous", None)


def test_matched_result_without_person_id_cannot_build_key() -> None:
    bad = RecognitionResult(
        outcome=MatchOutcome.MATCHED, person_id=None, similarity=0.9, second_similarity=None
    )
    with pytest.raises(ValidationError):
        dedup_key_for_match(bad)


# --- 冷却表 ---


def test_table_trigger_and_record_flow() -> None:
    table = CooldownTable(cooldown_seconds=5.0)
    key = person_dedup_key("p-001")
    assert table.should_trigger(event_emitted=False, key=key, now=T0) is True
    table.record(key, T0)
    assert table.is_cooling(key, T0) is True
    # 同一轨迹已触发 → 不再触发
    assert table.should_trigger(event_emitted=True, key=key, now=_at(10.0)) is False
    # 新轨迹、同一人员仍在冷却期 → 抑制
    assert table.should_trigger(event_emitted=False, key=key, now=_at(4.9)) is False
    # 冷却期结束 → 可再次触发
    assert table.should_trigger(event_emitted=False, key=key, now=_at(5.0)) is True
    assert table.last_triggered(key) == T0
    assert table.last_triggered(person_dedup_key("unknown")) is None


def test_stranger_key_is_global_across_tracks() -> None:
    table = CooldownTable(cooldown_seconds=5.0)
    # 轨迹 A 触发陌生人事件
    assert table.should_trigger(event_emitted=False, key=STRANGER_KEY, now=T0) is True
    table.record(STRANGER_KEY, T0)

    # 轨迹 B（新轨迹，event_emitted=False）在冷却期内也触发同一陌生人键 → 抑制
    assert table.should_trigger(event_emitted=False, key=STRANGER_KEY, now=_at(2.0)) is False

    # 冷却期后可触发
    assert table.should_trigger(event_emitted=False, key=STRANGER_KEY, now=_at(5.0)) is True

    # 歧义键与陌生人键互不干扰
    assert table.should_trigger(event_emitted=False, key=AMBIGUOUS_KEY, now=_at(2.0)) is True


def test_person_keys_are_independent() -> None:
    table = CooldownTable(cooldown_seconds=5.0)
    table.record(person_dedup_key("p-001"), T0)
    assert table.should_trigger(False, person_dedup_key("p-001"), _at(1.0)) is False
    assert table.should_trigger(False, person_dedup_key("p-002"), _at(1.0)) is True
    assert table.should_trigger(False, STRANGER_KEY, _at(1.0)) is True


def test_prune_removes_only_expired_entries() -> None:
    table = CooldownTable(cooldown_seconds=5.0)
    older = person_dedup_key("p-001")
    newer = STRANGER_KEY
    table.record(older, T0)
    table.record(newer, _at(4.0))
    assert len(table) == 2

    # T0+6：older 已过期（6s >= 5s），newer 仍在冷却（2s < 5s）
    removed = table.prune(_at(6.0))
    assert removed == 1
    assert len(table) == 1
    assert table.last_triggered(older) is None
    assert table.last_triggered(newer) == _at(4.0)

    # T0+9：newer 恰好满 5s → 不再冷却，被清理
    assert table.prune(_at(9.0)) == 1
    assert len(table) == 0


def test_record_auto_prunes_expired_entries() -> None:
    table = CooldownTable(cooldown_seconds=5.0)
    table.record(person_dedup_key("p-001"), T0)
    table.record(person_dedup_key("p-002"), _at(6.0))
    assert len(table) == 1
    assert table.last_triggered(person_dedup_key("p-001")) is None
    assert table.last_triggered(person_dedup_key("p-002")) == _at(6.0)


def test_zero_cooldown_table_never_cools_down() -> None:
    table = CooldownTable(cooldown_seconds=0.0)
    key = STRANGER_KEY
    assert table.should_trigger(False, key, T0) is True
    table.record(key, T0)
    assert table.is_cooling(key, T0) is False
    assert table.should_trigger(False, key, T0) is True
    assert len(table) == 0


def test_clear_empties_table() -> None:
    table = CooldownTable(cooldown_seconds=5.0)
    table.record(STRANGER_KEY, T0)
    assert len(table) == 1
    table.clear()
    assert len(table) == 0
    assert table.should_trigger(False, STRANGER_KEY, T0) is True
