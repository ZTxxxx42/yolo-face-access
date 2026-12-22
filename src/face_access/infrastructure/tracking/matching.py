"""IoU 代价矩阵与关联匹配工具（纯 NumPy 贪心；SciPy 匈牙利为可选依赖）。

约定：代价 ``cost = 1 - IoU``，代价越低越相似；仅当 ``cost <= threshold`` 时才允许匹配
（即 ``IoU >= 1 - threshold``，边界取等号）。``threshold`` 取值需在 ``[0, 1]`` 之外也允许
更大值（如代价直接传 0.8 阈值），只要求非负有限。
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MatchResult:
    """匹配结果：已匹配索引对与两侧未匹配索引。"""

    matches: tuple[tuple[int, int], ...]
    unmatched_a: tuple[int, ...]
    unmatched_b: tuple[int, ...]


def _as_box_array(boxes: Any, name: str) -> np.ndarray:
    try:
        array = np.asarray(boxes, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 无法转换为数值数组：{exc}") from exc
    if array.size == 0 and array.ndim <= 2:
        return np.zeros((0, 4), dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError(f"{name} 形状必须为 (N, 4)，收到 {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} 包含非有限值（NaN/Inf）")
    return array


def _as_single_box(box: Any, name: str) -> np.ndarray:
    try:
        array = np.asarray(box, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 无法转换为数值数组：{exc}") from exc
    if array.ndim != 1 or array.shape[0] != 4:
        raise ValueError(f"{name} 必须是一维长度 4 的数组，收到形状 {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} 包含非有限值（NaN/Inf）")
    return array


def _box_area(box: np.ndarray) -> float:
    return max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))


def iou(box_a: Sequence[float] | np.ndarray, box_b: Sequence[float] | np.ndarray) -> float:
    """计算两个 ``(x1, y1, x2, y2)`` 框的 IoU，无重叠或并集为 0 时返回 0.0。"""
    a = _as_single_box(box_a, "box_a")
    b = _as_single_box(box_b, "box_b")
    inter_w = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
    inter_h = max(0.0, min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1])))
    inter = inter_w * inter_h
    union = _box_area(a) + _box_area(b) - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def iou_matrix(
    boxes_a: Sequence[Sequence[float]] | np.ndarray,
    boxes_b: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """计算两组框的 IoU 矩阵，形状 ``(len(boxes_a), len(boxes_b))``。"""
    a = _as_box_array(boxes_a, "boxes_a")
    b = _as_box_array(boxes_b, "boxes_b")
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)

    inter_x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    inter_y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    inter_x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    inter_y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter_w = np.clip(inter_x2 - inter_x1, 0.0, None)
    inter_h = np.clip(inter_y2 - inter_y1, 0.0, None)
    inter = inter_w * inter_h

    area_a = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(a[:, 3] - a[:, 1], 0.0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(union > 0.0, inter / union, 0.0)
    return np.asarray(result, dtype=np.float64)


def cost_matrix(
    boxes_a: Sequence[Sequence[float]] | np.ndarray,
    boxes_b: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """IoU 代价矩阵 ``1 - IoU``，形状 ``(len(boxes_a), len(boxes_b))``。"""
    return 1.0 - iou_matrix(boxes_a, boxes_b)


def _validate_cost_and_threshold(cost: Any, threshold: Any) -> tuple[np.ndarray, float]:
    try:
        array = np.asarray(cost, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"cost 无法转换为数值数组：{exc}") from exc
    if array.ndim != 2:
        raise ValueError(f"cost 必须是二维矩阵，收到形状 {array.shape}")
    if array.size and not np.all(np.isfinite(array)):
        raise ValueError("cost 包含非有限值（NaN/Inf）")
    if isinstance(threshold, bool):
        raise ValueError("threshold 必须是非负有限数值")
    try:
        threshold_value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"threshold 必须是非负有限数值，收到 {threshold!r}") from exc
    if not math.isfinite(threshold_value) or threshold_value < 0.0:
        raise ValueError(f"threshold 必须是非负有限数值，收到 {threshold!r}")
    return array, threshold_value


def _build_result(
    rows: int,
    cols: int,
    matches: list[tuple[int, int]],
) -> MatchResult:
    matches.sort()
    matched_rows = {row for row, _ in matches}
    matched_cols = {col for _, col in matches}
    return MatchResult(
        matches=tuple(matches),
        unmatched_a=tuple(row for row in range(rows) if row not in matched_rows),
        unmatched_b=tuple(col for col in range(cols) if col not in matched_cols),
    )


def greedy_match(cost: Any, threshold: float) -> MatchResult:
    """贪心匹配：按代价升序取互不冲突的 ``cost <= threshold`` 对。"""
    array, threshold_value = _validate_cost_and_threshold(cost, threshold)
    rows, cols = array.shape
    candidates = [
        (float(array[row, col]), row, col)
        for row in range(rows)
        for col in range(cols)
        if float(array[row, col]) <= threshold_value
    ]
    candidates.sort()
    used_rows: set[int] = set()
    used_cols: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _, row, col in candidates:
        if row in used_rows or col in used_cols:
            continue
        used_rows.add(row)
        used_cols.add(col)
        matches.append((row, col))
    return _build_result(rows, cols, matches)


def hungarian_match(cost: Any, threshold: float) -> MatchResult:
    """匈牙利匹配（需可选依赖 scipy）；结果中仅保留 ``cost <= threshold`` 的配对。"""
    array, threshold_value = _validate_cost_and_threshold(cost, threshold)
    rows, cols = array.shape
    if rows == 0 or cols == 0:
        return _build_result(rows, cols, [])
    try:
        scipy_optimize = importlib.import_module("scipy.optimize")
    except ImportError as exc:
        raise ImportError(
            "Hungarian 匹配需要可选依赖 scipy，请先执行 `uv sync --extra hungarian` 安装"
        ) from exc
    row_ind, col_ind = scipy_optimize.linear_sum_assignment(array)
    matches = [
        (int(row), int(col))
        for row, col in zip(row_ind, col_ind, strict=True)
        if float(array[int(row), int(col)]) <= threshold_value
    ]
    return _build_result(rows, cols, matches)


def match_cost(cost: Any, threshold: float, matcher: str = "greedy") -> MatchResult:
    """按 ``matcher`` 分派到贪心或匈牙利匹配。"""
    if matcher not in ("greedy", "hungarian"):
        raise ValueError(f"未知的 matcher：{matcher!r}（可选 'greedy' 或 'hungarian'）")
    if matcher == "greedy":
        return greedy_match(cost, threshold)
    return hungarian_match(cost, threshold)


def match_iou(
    boxes_a: Sequence[Sequence[float]] | np.ndarray,
    boxes_b: Sequence[Sequence[float]] | np.ndarray,
    *,
    match_iou_threshold: float = 0.8,
    matcher: str = "greedy",
) -> MatchResult:
    """按 IoU 阈值匹配两组框。

    ``match_iou_threshold`` 作为代价阈值传入（代价 = ``1 - IoU``），即要求
    ``IoU >= 1 - match_iou_threshold``。
    """
    costs = cost_matrix(boxes_a, boxes_b)
    return match_cost(costs, match_iou_threshold, matcher=matcher)


__all__ = [
    "MatchResult",
    "cost_matrix",
    "greedy_match",
    "hungarian_match",
    "iou",
    "iou_matrix",
    "match_cost",
    "match_iou",
]
