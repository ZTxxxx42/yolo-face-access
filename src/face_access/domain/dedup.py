"""事件去重（DESIGN 5.2）：轨迹级 ``event_emitted`` 标志 + 身份级冷却表。

- 同一条轨迹只上报一次事件（``Track.event_emitted`` 由调用方在事件落库后置 True）；
- 不同轨迹在同一冷却窗口内命中同一去重键时只上报一次；
- 去重键：人员为 ``("person", person_id)``，陌生人为 ``("stranger", None)``（全局共享），
  歧义为 ``("ambiguous", None)``（全局共享）；
- 冷却判定：``now - last_triggered < cooldown_seconds``（等于冷却时长即可再次触发）；
  ``cooldown_seconds == 0`` 表示关闭冷却抑制；
- 所有时间由调用方传入（带时区 datetime），本模块不读取系统时钟。
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

from face_access.domain.enums import MatchOutcome
from face_access.domain.errors import ValidationError
from face_access.domain.recognition import RecognitionResult

DedupKey = tuple[str, str | None]
STRANGER_KEY: DedupKey = ("stranger", None)
AMBIGUOUS_KEY: DedupKey = ("ambiguous", None)


def _require_aware(value: datetime, name: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} 必须是带时区的 datetime")


def _normalize_cooldown(cooldown_seconds: float) -> float:
    if isinstance(cooldown_seconds, bool) or not isinstance(cooldown_seconds, (int, float)):
        raise ValueError(f"cooldown_seconds 必须是数值，收到 {cooldown_seconds!r}")
    cooldown = float(cooldown_seconds)
    if not math.isfinite(cooldown):
        raise ValueError(f"cooldown_seconds 必须是有限数值，收到 {cooldown_seconds!r}")
    if cooldown < 0:
        raise ValueError(f"cooldown_seconds 不能为负数，收到 {cooldown_seconds!r}")
    return cooldown


def person_dedup_key(person_id: str) -> DedupKey:
    """构造人员级去重键。"""
    if not isinstance(person_id, str) or not person_id:
        raise ValidationError("人员 ID 不能为空", field="person_id")
    return ("person", person_id)


def dedup_key_for_match(match: RecognitionResult) -> DedupKey:
    """由开放集识别结果得到去重键。"""
    if match.outcome is MatchOutcome.MATCHED:
        if not isinstance(match.person_id, str) or not match.person_id:
            raise ValidationError(
                "识别结果为 matched 时必须携带 person_id", field="person_id"
            )
        return person_dedup_key(match.person_id)
    if match.outcome is MatchOutcome.STRANGER:
        return STRANGER_KEY
    if match.outcome is MatchOutcome.AMBIGUOUS:
        return AMBIGUOUS_KEY
    raise ValidationError(f"未知的识别结果类型：{match.outcome!r}", field="match")


def is_in_cooldown(
    last_triggered: datetime | None,
    now: datetime,
    cooldown_seconds: float,
) -> bool:
    """判断在 ``now`` 时刻是否仍处于冷却期（纯函数）。"""
    cooldown = _normalize_cooldown(cooldown_seconds)
    _require_aware(now, "now")
    if last_triggered is None:
        return False
    _require_aware(last_triggered, "last_triggered")
    if cooldown == 0:
        return False
    # 时钟回拨（now 早于 last_triggered）时差值为负，仍视为冷却中
    return (now - last_triggered) < timedelta(seconds=cooldown)


def should_emit_event(
    event_emitted: bool,
    last_triggered: datetime | None,
    now: datetime,
    cooldown_seconds: float,
) -> bool:
    """组合轨迹级标志与身份级冷却，判断是否应上报事件（纯函数）。"""
    if event_emitted:
        # 仍校验输入，便于尽早暴露调用方错误
        _normalize_cooldown(cooldown_seconds)
        _require_aware(now, "now")
        if last_triggered is not None:
            _require_aware(last_triggered, "last_triggered")
        return False
    return not is_in_cooldown(last_triggered, now, cooldown_seconds)


class CooldownTable:
    """身份级冷却表：记录每个去重键最近一次触发事件的时间。

    调用方流程：``if table.should_trigger(track.event_emitted, key, now):`` 上报事件后
    ``table.record(key, now)`` 并把 ``track.event_emitted = True``。
    """

    __slots__ = ("_cooldown_seconds", "_entries")

    def __init__(self, cooldown_seconds: float = 5.0) -> None:
        self._cooldown_seconds = _normalize_cooldown(cooldown_seconds)
        self._entries: dict[DedupKey, datetime] = {}

    @property
    def cooldown_seconds(self) -> float:
        return self._cooldown_seconds

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()

    def last_triggered(self, key: DedupKey) -> datetime | None:
        return self._entries.get(key)

    def is_cooling(self, key: DedupKey, now: datetime) -> bool:
        return is_in_cooldown(self._entries.get(key), now, self._cooldown_seconds)

    def should_trigger(self, event_emitted: bool, key: DedupKey, now: datetime) -> bool:
        """该轨迹的该身份在当前时刻是否应触发事件。"""
        _require_aware(now, "now")
        if event_emitted:
            return False
        return not self.is_cooling(key, now)

    def record(self, key: DedupKey, now: datetime) -> None:
        """记录一次事件触发时间，并顺带清理已过期条目。"""
        _require_aware(now, "now")
        if self._cooldown_seconds <= 0:
            return
        self._entries[key] = now
        self.prune(now)

    def prune(self, now: datetime) -> int:
        """移除所有已脱离冷却期的条目，返回移除数量。"""
        _require_aware(now, "now")
        expired = [
            key
            for key, last in self._entries.items()
            if not is_in_cooldown(last, now, self._cooldown_seconds)
        ]
        for key in expired:
            del self._entries[key]
        return len(expired)


__all__ = [
    "AMBIGUOUS_KEY",
    "STRANGER_KEY",
    "CooldownTable",
    "DedupKey",
    "dedup_key_for_match",
    "is_in_cooldown",
    "person_dedup_key",
    "should_emit_event",
]
