"""开放集 1:N 人脸匹配（DESIGN 5.1）。

约定：
- 输入查询向量与模板向量均已 L2 归一化，余弦相似度 = 点积；
- 同一人员多条模板取最高分作为该人员分数；
- ``top1 >= threshold`` 视为命中（等号匹配），否则为陌生人；
- ``ambiguity_margin > 0`` 且存在第二名可比人员、且 ``top1 - top2 < ambiguity_margin``
  （严格小于，等号不算歧义）时判为歧义；
- 名次第一低于阈值时优先判陌生人，不再判歧义；
- 只有一名人员（无第二名）时不判歧义；
- 空底库返回陌生人且 ``similarity=None``；
- 查询向量与模板向量维度不一致、包含非有限值时抛出 ``ValueError``（不静默跳过）。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from face_access.domain.enums import MatchOutcome


@dataclass(frozen=True)
class FaceTemplate:
    """单条人脸模板（归一化特征向量）。"""

    person_id: str
    embedding: np.ndarray


@dataclass(frozen=True)
class RecognitionResult:
    """开放集识别结果。

    - matched：``person_id`` 为命中人员，``similarity`` 为该人员最高分；
    - stranger：``person_id=None``；底库非空时 ``similarity`` 记录最高分（便于事件留痕），
      空底库时为 ``None``；
    - ambiguous_match：``person_id=None``，``similarity``/``second_similarity`` 记录前两名分数。

    ``second_similarity`` 为第二名人员的最高分；不足两名人员时为 ``None``。
    """

    outcome: MatchOutcome
    person_id: str | None
    similarity: float | None
    second_similarity: float | None = None

    @property
    def matched(self) -> bool:
        return self.outcome is MatchOutcome.MATCHED

    @property
    def margin(self) -> float | None:
        """第一名与第二名的分差；缺少任一分数时为 None。"""
        if self.similarity is None or self.second_similarity is None:
            return None
        return self.similarity - self.second_similarity


def _validate_query(query: object) -> np.ndarray:
    try:
        vector = np.asarray(query, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"查询向量无法转换为数值数组：{exc}") from exc
    if vector.ndim != 1:
        raise ValueError(f"查询向量必须是一维，实际形状为 {vector.shape}")
    if vector.shape[0] == 0:
        raise ValueError("查询向量不能为空")
    if not np.all(np.isfinite(vector)):
        raise ValueError("查询向量包含非有限值（NaN/Inf）")
    return vector


def _validate_params(threshold: float, ambiguity_margin: float) -> None:
    if not math.isfinite(threshold):
        raise ValueError(f"threshold 必须是有限数值，收到 {threshold!r}")
    if not math.isfinite(ambiguity_margin):
        raise ValueError(f"ambiguity_margin 必须是有限数值，收到 {ambiguity_margin!r}")
    if ambiguity_margin < 0:
        raise ValueError(f"ambiguity_margin 不能为负数，收到 {ambiguity_margin!r}")


def _validate_person_ids(person_ids: Sequence[str]) -> None:
    for index, person_id in enumerate(person_ids):
        if not isinstance(person_id, str) or not person_id:
            raise ValueError(f"第 {index} 个模板的人员 ID 无效：{person_id!r}")


def _empty_gallery_result() -> RecognitionResult:
    return RecognitionResult(
        outcome=MatchOutcome.STRANGER,
        person_id=None,
        similarity=None,
        second_similarity=None,
    )


def _match_core(
    query: np.ndarray,
    template_matrix: np.ndarray,
    person_ids: Sequence[str],
    *,
    threshold: float,
    ambiguity_margin: float,
) -> RecognitionResult:
    """已完成校验的核心匹配（矩阵形状 N×D，与查询维度一致）。"""
    similarities = template_matrix @ query  # (N,)

    ids_array = np.asarray(person_ids, dtype=str)
    unique_ids, inverse = np.unique(ids_array, return_inverse=True)
    person_best = np.full(unique_ids.shape[0], -np.inf, dtype=np.float64)
    # 同一人员多条模板取最高分
    np.maximum.at(person_best, inverse, similarities)

    order = np.argsort(-person_best, kind="stable")
    top1_index = int(order[0])
    top1 = float(person_best[top1_index])
    top1_person = str(unique_ids[top1_index])
    second = float(person_best[int(order[1])]) if unique_ids.shape[0] > 1 else None

    if top1 < threshold:
        return RecognitionResult(
            outcome=MatchOutcome.STRANGER,
            person_id=None,
            similarity=top1,
            second_similarity=second,
        )
    if (
        ambiguity_margin > 0
        and second is not None
        and (top1 - second) < ambiguity_margin
    ):
        return RecognitionResult(
            outcome=MatchOutcome.AMBIGUOUS,
            person_id=None,
            similarity=top1,
            second_similarity=second,
        )
    return RecognitionResult(
        outcome=MatchOutcome.MATCHED,
        person_id=top1_person,
        similarity=top1,
        second_similarity=second,
    )


def match_embedding(
    query: np.ndarray,
    templates: Sequence[FaceTemplate],
    *,
    threshold: float,
    ambiguity_margin: float = 0.0,
) -> RecognitionResult:
    """对模板列表执行开放集 1:N 匹配。"""
    query_vector = _validate_query(query)
    _validate_params(threshold, ambiguity_margin)

    if not templates:
        return _empty_gallery_result()

    query_dim = int(query_vector.shape[0])
    embeddings: list[np.ndarray] = []
    person_ids: list[str] = []
    for index, template in enumerate(templates):
        vector = np.asarray(template.embedding, dtype=np.float64)
        if vector.ndim != 1:
            raise ValueError(
                f"第 {index} 个模板向量必须是一维，实际形状为 {vector.shape}"
            )
        if int(vector.shape[0]) != query_dim:
            raise ValueError(
                f"第 {index} 个模板向量维度 {vector.shape[0]} 与查询向量维度 {query_dim} 不一致"
            )
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"第 {index} 个模板向量包含非有限值（NaN/Inf）")
        embeddings.append(vector)
        person_ids.append(template.person_id)

    _validate_person_ids(person_ids)
    matrix = np.stack(embeddings, axis=0)
    return _match_core(
        query_vector,
        matrix,
        person_ids,
        threshold=threshold,
        ambiguity_margin=ambiguity_margin,
    )


def match_embedding_matrix(
    query: np.ndarray,
    template_matrix: np.ndarray,
    template_person_ids: Sequence[str],
    *,
    threshold: float,
    ambiguity_margin: float = 0.0,
) -> RecognitionResult:
    """对预构建的模板矩阵（N×D）执行开放集 1:N 匹配（推理热路径使用）。"""
    query_vector = _validate_query(query)
    _validate_params(threshold, ambiguity_margin)

    matrix = np.asarray(template_matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"模板矩阵必须是二维，实际形状为 {matrix.shape}")
    person_ids = list(template_person_ids)
    if int(matrix.shape[0]) != len(person_ids):
        raise ValueError(
            f"模板矩阵行数 {matrix.shape[0]} 与人员 ID 数量 {len(person_ids)} 不一致"
        )
    if int(matrix.shape[0]) == 0:
        return _empty_gallery_result()
    if int(matrix.shape[1]) != int(query_vector.shape[0]):
        raise ValueError(
            f"模板矩阵维度 {matrix.shape[1]} 与查询向量维度 {query_vector.shape[0]} 不一致"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("模板矩阵包含非有限值（NaN/Inf）")
    _validate_person_ids(person_ids)

    return _match_core(
        query_vector,
        matrix,
        person_ids,
        threshold=threshold,
        ambiguity_margin=ambiguity_margin,
    )


__all__ = [
    "FaceTemplate",
    "RecognitionResult",
    "match_embedding",
    "match_embedding_matrix",
]
