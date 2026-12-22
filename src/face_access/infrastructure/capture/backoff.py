"""断线重连指数退避（DESIGN 5.7：1s/2s/4s… 上限 30s，±20% 抖动）。"""

from __future__ import annotations

import random
from collections.abc import Callable


class ReconnectBackoff:
    """指数退避计算器。

    每次 ``next_delay()`` 返回当前基准延迟叠加 ``±jitter`` 比例的均匀抖动，
    然后把基准延迟翻倍（不超过 ``max_delay_s``）；``reset()`` 恢复到初始值。
    抖动作用在基准值之上，因此极端情况下返回值可略高于 ``max_delay_s``
    （上限为 ``max_delay_s * (1 + jitter)``），但不会为负。
    """

    def __init__(
        self,
        min_delay_s: float = 1.0,
        max_delay_s: float = 30.0,
        *,
        jitter: float = 0.2,
        random_fn: Callable[[], float] | None = None,
    ) -> None:
        if min_delay_s <= 0:
            raise ValueError("min_delay_s 必须大于 0")
        if max_delay_s < min_delay_s:
            raise ValueError("max_delay_s 不能小于 min_delay_s")
        if not 0.0 <= jitter <= 1.0:
            raise ValueError("jitter 必须在 0..1 之间")
        self._min_delay_s = float(min_delay_s)
        self._max_delay_s = float(max_delay_s)
        self._jitter = float(jitter)
        self._random = random_fn if random_fn is not None else random.random
        self._current = self._min_delay_s

    @property
    def min_delay_s(self) -> float:
        return self._min_delay_s

    @property
    def max_delay_s(self) -> float:
        return self._max_delay_s

    @property
    def jitter(self) -> float:
        return self._jitter

    @property
    def current_delay_s(self) -> float:
        return self._current

    def reset(self) -> None:
        self._current = self._min_delay_s

    def next_delay(self) -> float:
        base = min(self._current, self._max_delay_s)
        factor = 1.0 + self._jitter * (2.0 * float(self._random()) - 1.0)
        delay = max(0.0, base * factor)
        self._current = min(self._current * 2.0, self._max_delay_s)
        return delay


__all__ = ["ReconnectBackoff"]
