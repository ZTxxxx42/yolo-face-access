"""IoU 代价矩阵与贪心/匈牙利匹配单元测试。"""

from __future__ import annotations

import importlib.util
import itertools
from collections.abc import Iterator

import numpy as np
import pytest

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

HAS_SCIPY = importlib.util.find_spec("scipy") is not None


def _total_cost(cost: np.ndarray, matches: tuple[tuple[int, int], ...]) -> float:
    return float(sum(float(cost[row, col]) for row, col in matches))


def _brute_force_optimal(cost: np.ndarray, threshold: float) -> tuple[tuple[int, int], ...]:
    """枚举全部部分匹配：优先匹配数最多，其次总代价最小。"""
    rows, cols = cost.shape
    best: tuple[tuple[int, int], ...] = ()
    best_key = (0, 0.0)
    for count in range(min(rows, cols) + 1):
        for row_subset in itertools.combinations(range(rows), count):
            for col_subset in itertools.permutations(range(cols), count):
                pairs = tuple(zip(row_subset, col_subset, strict=True))
                if any(cost[row, col] > threshold for row, col in pairs):
                    continue
                total = _total_cost(cost, pairs)
                key = (count, -total)
                if key > best_key:
                    best_key = key
                    best = pairs
    return tuple(sorted(best))


def _all_matchings(cost: np.ndarray) -> Iterator[tuple[tuple[int, int], ...]]:
    rows, cols = cost.shape
    for count in range(min(rows, cols) + 1):
        for row_subset in itertools.combinations(range(rows), count):
            for col_subset in itertools.permutations(range(cols), count):
                yield tuple(zip(row_subset, col_subset, strict=True))


# --- IoU / 代价矩阵 ---


def test_iou_basic_cases() -> None:
    box = (0.0, 0.0, 10.0, 10.0)
    assert iou(box, box) == pytest.approx(1.0)
    assert iou(box, (20.0, 20.0, 30.0, 30.0)) == 0.0
    # 仅边界接触 → 交集面积为 0
    assert iou(box, (10.0, 0.0, 20.0, 10.0)) == 0.0
    # 部分重叠：交集 50，并集 150
    assert iou(box, (5.0, 0.0, 15.0, 10.0)) == pytest.approx(50.0 / 150.0)
    # 完全包含：交集 25，并集 100
    assert iou(box, (0.0, 0.0, 5.0, 5.0)) == pytest.approx(0.25)


def test_iou_matrix_shape_and_values() -> None:
    boxes_a = np.array([[0.0, 0.0, 10.0, 10.0], [100.0, 100.0, 120.0, 120.0]])
    boxes_b = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0]])
    matrix = iou_matrix(boxes_a, boxes_b)
    assert matrix.shape == (2, 2)
    assert matrix[0, 0] == pytest.approx(1.0)
    assert matrix[0, 1] == pytest.approx(1.0 / 3.0)
    assert matrix[1, 0] == 0.0
    assert matrix[1, 1] == 0.0


def test_iou_matrix_empty_inputs() -> None:
    boxes = np.array([[0.0, 0.0, 10.0, 10.0]])
    empty = np.zeros((0, 4), dtype=np.float64)
    assert iou_matrix(empty, boxes).shape == (0, 1)
    assert iou_matrix(boxes, empty).shape == (1, 0)
    assert iou_matrix(empty, empty).shape == (0, 0)


def test_cost_matrix_is_one_minus_iou() -> None:
    boxes_a = np.array([[0.0, 0.0, 10.0, 10.0]])
    boxes_b = np.array([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 2.0]])
    cost = cost_matrix(boxes_a, boxes_b)
    assert cost.shape == (1, 2)
    assert cost[0, 0] == pytest.approx(0.0)
    assert cost[0, 1] == pytest.approx(0.8)


# --- 贪心匹配 ---


def test_greedy_picks_lowest_cost_non_conflicting_pairs() -> None:
    cost = np.array([[0.2, 0.05], [0.1, 0.3]], dtype=np.float64)
    result = greedy_match(cost, threshold=0.8)
    # 最低代价 (0,1)=0.05；随后 row1 只能选 col0=0.1
    assert result.matches == ((0, 1), (1, 0))
    assert result.unmatched_a == ()
    assert result.unmatched_b == ()


def test_greedy_respects_threshold_and_reports_unmatched() -> None:
    cost = np.array([[0.1, 0.9], [0.95, 0.85]], dtype=np.float64)
    result = greedy_match(cost, threshold=0.8)
    assert result.matches == ((0, 0),)
    assert result.unmatched_a == (1,)
    assert result.unmatched_b == (1,)


def test_greedy_on_empty_cost_matrix() -> None:
    result = greedy_match(np.zeros((0, 3)), threshold=0.8)
    assert result == MatchResult(matches=(), unmatched_a=(), unmatched_b=(0, 1, 2))
    result_empty = greedy_match(np.zeros((2, 0)), threshold=0.8)
    assert result_empty == MatchResult(matches=(), unmatched_a=(0, 1), unmatched_b=())


def test_greedy_equals_brute_force_optimum_on_3x3() -> None:
    cost = np.array(
        [
            [0.05, 0.40, 0.60],
            [0.50, 0.10, 0.40],
            [0.60, 0.50, 0.20],
        ],
        dtype=np.float64,
    )
    threshold = 0.8
    greedy = greedy_match(cost, threshold=threshold)
    optimal = _brute_force_optimal(cost, threshold)

    assert len(greedy.matches) == 3
    assert greedy.matches == optimal
    assert _total_cost(cost, greedy.matches) == pytest.approx(_total_cost(cost, optimal))

    # 有拒绝项的 3×3：贪心与暴力最优仍一致
    cost_with_reject = np.array(
        [
            [0.10, 0.90, 0.85],
            [0.95, 0.20, 0.90],
            [0.90, 0.85, 0.95],
        ],
        dtype=np.float64,
    )
    greedy_b = greedy_match(cost_with_reject, threshold=threshold)
    optimal_b = _brute_force_optimal(cost_with_reject, threshold)
    assert greedy_b.matches == optimal_b == ((0, 0), (1, 1))
    assert greedy_b.unmatched_a == (2,)
    assert greedy_b.unmatched_b == (2,)


def test_greedy_optimality_checked_against_all_matchings() -> None:
    """额外校验：暴力枚举工具函数与最优匹配定义一致。"""
    cost = np.array(
        [
            [0.05, 0.40, 0.60],
            [0.50, 0.10, 0.40],
            [0.60, 0.50, 0.20],
        ],
        dtype=np.float64,
    )
    optimal = _brute_force_optimal(cost, 0.8)
    for candidate in _all_matchings(cost):
        assert len(candidate) <= len(optimal)
        if len(candidate) == len(optimal):
            assert _total_cost(cost, candidate) >= _total_cost(cost, optimal) - 1e-12


# --- 阈值与匹配入口 ---


def test_match_iou_threshold_boundary_is_inclusive() -> None:
    # IoU 恰为 0.2（交集 20 / 并集 100），代价恰为 0.8 → 可匹配
    boxes_a = np.array([[0.0, 0.0, 10.0, 10.0]])
    boxes_b = np.array([[0.0, 0.0, 10.0, 2.0]])
    accepted = match_iou(boxes_a, boxes_b, match_iou_threshold=0.8)
    assert accepted.matches == ((0, 0),)

    # IoU = 0.1 < 0.2 → 拒绝
    boxes_low = np.array([[0.0, 0.0, 10.0, 1.0]])
    rejected = match_iou(boxes_a, boxes_low, match_iou_threshold=0.8)
    assert rejected.matches == ()
    assert rejected.unmatched_a == (0,)
    assert rejected.unmatched_b == (0,)


def test_match_iou_custom_threshold() -> None:
    boxes_a = np.array([[0.0, 0.0, 10.0, 10.0]])
    boxes_ok = np.array([[0.0, 0.0, 10.0, 5.0]])  # IoU = 0.5
    boxes_bad = np.array([[0.0, 0.0, 10.0, 4.0]])  # IoU = 0.4
    assert match_iou(boxes_a, boxes_ok, match_iou_threshold=0.5).matches == ((0, 0),)
    assert match_iou(boxes_a, boxes_bad, match_iou_threshold=0.5).matches == ()


def test_match_cost_unknown_matcher_and_invalid_inputs() -> None:
    cost = np.array([[0.1]], dtype=np.float64)
    with pytest.raises(ValueError):
        match_cost(cost, 0.8, matcher="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        match_cost(np.array([0.1]), 0.8)
    with pytest.raises(ValueError):
        match_cost(np.array([[np.nan]]), 0.8)
    with pytest.raises(ValueError):
        match_cost(cost, float("nan"))
    with pytest.raises(ValueError):
        match_cost(cost, -0.1)


# --- 匈牙利匹配（scipy 可选依赖） ---


def test_hungarian_without_scipy_raises_actionable_import_error() -> None:
    if HAS_SCIPY:
        pytest.skip("当前环境已安装 scipy（hungarian extra）")
    cost = np.array([[0.1, 0.2], [0.3, 0.1]], dtype=np.float64)
    with pytest.raises(ImportError, match=r"uv sync --extra hungarian"):
        hungarian_match(cost, threshold=0.8)
    with pytest.raises(ImportError, match=r"uv sync --extra hungarian"):
        match_cost(cost, 0.8, matcher="hungarian")


def test_hungarian_with_scipy_solves_assignment() -> None:
    if not HAS_SCIPY:
        pytest.skip("未安装 scipy（hungarian extra）")
    cost = np.array([[0.05, 0.40, 0.60], [0.50, 0.10, 0.40], [0.60, 0.50, 0.20]])
    result = hungarian_match(cost, threshold=0.8)
    assert result.matches == ((0, 0), (1, 1), (2, 2))
    assert result.unmatched_a == ()
    assert result.unmatched_b == ()
    assert match_cost(cost, 0.8, matcher="greedy") == result


def test_greedy_filters_pairs_above_threshold() -> None:
    cost = np.array([[0.1, 0.2], [0.3, 0.1]], dtype=np.float64)
    result = greedy_match(cost, threshold=0.15)
    assert result.matches == ((0, 0), (1, 1))
    assert result.unmatched_a == ()
    assert result.unmatched_b == ()
