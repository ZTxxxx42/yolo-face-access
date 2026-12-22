"""开放集 1:N 人脸匹配领域测试（DESIGN 5.1 / 10.2）。"""

from __future__ import annotations

import numpy as np
import pytest

from face_access.domain.enums import MatchOutcome
from face_access.domain.recognition import (
    FaceTemplate,
    RecognitionResult,
    match_embedding,
    match_embedding_matrix,
)


def _query() -> np.ndarray:
    return np.array([1.0, 0.0], dtype=np.float64)


def _unit(x: float) -> np.ndarray:
    """构造与 [1, 0] 点积恰好为 x 的二维单位向量（x in [-1, 1]）。"""
    return np.array([x, float(np.sqrt(max(0.0, 1.0 - x * x)))], dtype=np.float64)


def test_matched_returns_best_person_and_similarity() -> None:
    templates = [
        FaceTemplate(person_id="p-a", embedding=_unit(0.6)),
        FaceTemplate(person_id="p-b", embedding=_unit(0.0)),
    ]
    result = match_embedding(_query(), templates, threshold=0.45)
    assert result.outcome is MatchOutcome.MATCHED
    assert result.person_id == "p-a"
    assert result.similarity == pytest.approx(0.6)
    assert result.second_similarity == pytest.approx(0.0)
    assert result.margin == pytest.approx(0.6)
    assert result.matched is True


def test_same_person_multiple_templates_takes_max() -> None:
    templates = [
        FaceTemplate(person_id="p-a", embedding=_unit(0.5)),
        FaceTemplate(person_id="p-a", embedding=_unit(0.8)),
        FaceTemplate(person_id="p-b", embedding=_unit(0.1)),
    ]
    result = match_embedding(_query(), templates, threshold=0.45)
    assert result.person_id == "p-a"
    assert result.similarity == pytest.approx(0.8)
    assert result.second_similarity == pytest.approx(0.1)


def test_threshold_equality_matches() -> None:
    templates = [FaceTemplate(person_id="p-a", embedding=_unit(0.6))]
    result = match_embedding(_query(), templates, threshold=0.6)
    assert result.outcome is MatchOutcome.MATCHED
    assert result.person_id == "p-a"
    assert result.similarity == 0.6


def test_below_threshold_is_stranger_with_similarity_recorded() -> None:
    templates = [FaceTemplate(person_id="p-a", embedding=_unit(0.44))]
    result = match_embedding(_query(), templates, threshold=0.45)
    assert result.outcome is MatchOutcome.STRANGER
    assert result.person_id is None
    assert result.similarity == pytest.approx(0.44)
    assert result.second_similarity is None
    assert result.matched is False


def test_empty_gallery_is_stranger_with_none_similarity() -> None:
    result = match_embedding(_query(), [], threshold=0.45)
    assert result.outcome is MatchOutcome.STRANGER
    assert result.person_id is None
    assert result.similarity is None
    assert result.second_similarity is None
    assert result.margin is None

    matrix_result = match_embedding_matrix(
        _query(), np.zeros((0, 2), dtype=np.float64), [], threshold=0.45
    )
    assert matrix_result == result


def test_ambiguity_when_gap_below_margin() -> None:
    templates = [
        FaceTemplate(person_id="p-a", embedding=_unit(0.8)),
        FaceTemplate(person_id="p-b", embedding=_unit(0.6)),
    ]
    result = match_embedding(_query(), templates, threshold=0.45, ambiguity_margin=0.25)
    assert result.outcome is MatchOutcome.AMBIGUOUS
    assert result.person_id is None
    assert result.similarity == pytest.approx(0.8)
    assert result.second_similarity == pytest.approx(0.6)
    assert result.margin == pytest.approx(0.2)


def test_ambiguity_gap_equal_to_margin_is_not_ambiguous() -> None:
    templates = [
        FaceTemplate(person_id="p-a", embedding=_unit(0.8)),
        FaceTemplate(person_id="p-b", embedding=_unit(0.6)),
    ]
    result = match_embedding(_query(), templates, threshold=0.45, ambiguity_margin=0.2)
    assert result.outcome is MatchOutcome.MATCHED
    assert result.person_id == "p-a"


def test_zero_margin_disables_ambiguity() -> None:
    templates = [
        FaceTemplate(person_id="p-a", embedding=_unit(0.8)),
        FaceTemplate(person_id="p-b", embedding=_unit(0.8)),
    ]
    result = match_embedding(_query(), templates, threshold=0.45, ambiguity_margin=0.0)
    assert result.outcome is MatchOutcome.MATCHED
    assert result.person_id is not None


def test_threshold_failure_takes_precedence_over_ambiguity() -> None:
    templates = [
        FaceTemplate(person_id="p-a", embedding=_unit(0.8)),
        FaceTemplate(person_id="p-b", embedding=_unit(0.79)),
    ]
    result = match_embedding(_query(), templates, threshold=0.85, ambiguity_margin=0.5)
    assert result.outcome is MatchOutcome.STRANGER
    assert result.person_id is None
    assert result.similarity == pytest.approx(0.8)
    assert result.second_similarity == pytest.approx(0.79)


def test_single_person_is_never_ambiguous() -> None:
    templates = [FaceTemplate(person_id="p-a", embedding=_unit(0.9))]
    result = match_embedding(_query(), templates, threshold=0.45, ambiguity_margin=1.0)
    assert result.outcome is MatchOutcome.MATCHED
    assert result.person_id == "p-a"
    assert result.second_similarity is None
    assert result.margin is None


def test_multiple_templates_of_same_person_do_not_create_ambiguity() -> None:
    templates = [
        FaceTemplate(person_id="p-a", embedding=_unit(1.0)),
        FaceTemplate(person_id="p-a", embedding=_unit(0.9)),
    ]
    result = match_embedding(_query(), templates, threshold=0.45, ambiguity_margin=0.5)
    assert result.outcome is MatchOutcome.MATCHED
    assert result.person_id == "p-a"
    assert result.second_similarity is None


def test_recognition_result_margin_requires_second_similarity() -> None:
    result = RecognitionResult(
        outcome=MatchOutcome.MATCHED,
        person_id="p-a",
        similarity=0.9,
        second_similarity=None,
    )
    assert result.margin is None


# --- 维度与输入校验 ---


def test_dimension_mismatch_between_query_and_template_raises() -> None:
    templates = [FaceTemplate(person_id="p-a", embedding=np.array([0.6, 0.8, 0.0]))]
    with pytest.raises(ValueError, match="维度"):
        match_embedding(_query(), templates, threshold=0.45)


def test_mixed_template_dimensions_raise() -> None:
    templates = [
        FaceTemplate(person_id="p-a", embedding=np.array([1.0, 0.0])),
        FaceTemplate(person_id="p-b", embedding=np.array([1.0, 0.0, 0.0])),
    ]
    with pytest.raises(ValueError, match="维度"):
        match_embedding(_query(), templates, threshold=0.45)


def test_matrix_dimension_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="维度"):
        match_embedding_matrix(
            _query(),
            np.array([[0.6, 0.8, 0.0]], dtype=np.float64),
            ["p-a"],
            threshold=0.45,
        )


def test_matrix_person_ids_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        match_embedding_matrix(
            _query(),
            np.eye(2, dtype=np.float64),
            ["p-a"],
            threshold=0.45,
        )


def test_query_must_be_one_dimensional_non_empty_and_finite() -> None:
    templates = [FaceTemplate(person_id="p-a", embedding=_unit(0.6))]
    with pytest.raises(ValueError):
        match_embedding(np.zeros((1, 2)), templates, threshold=0.45)
    with pytest.raises(ValueError):
        match_embedding(np.zeros((0,)), [], threshold=0.45)
    with pytest.raises(ValueError):
        match_embedding(np.array([np.nan, 1.0]), templates, threshold=0.45)


def test_non_finite_template_raises() -> None:
    templates = [FaceTemplate(person_id="p-a", embedding=np.array([np.inf, 0.0]))]
    with pytest.raises(ValueError):
        match_embedding(_query(), templates, threshold=0.45)


def test_negative_ambiguity_margin_raises() -> None:
    with pytest.raises(ValueError):
        match_embedding(_query(), [], threshold=0.45, ambiguity_margin=-0.1)


def test_non_finite_threshold_raises() -> None:
    with pytest.raises(ValueError):
        match_embedding(_query(), [], threshold=float("nan"))


def test_matrix_and_sequence_paths_agree() -> None:
    query = np.array([0.6, 0.8], dtype=np.float64)
    templates = [
        FaceTemplate(person_id="p-a", embedding=np.array([0.6, 0.8])),
        FaceTemplate(person_id="p-b", embedding=np.array([1.0, 0.0])),
        FaceTemplate(person_id="p-a", embedding=np.array([0.0, 1.0])),
    ]
    seq_result = match_embedding(query, templates, threshold=0.45, ambiguity_margin=0.05)
    matrix = np.stack([t.embedding for t in templates])
    ids = [t.person_id for t in templates]
    mat_result = match_embedding_matrix(
        query, matrix, ids, threshold=0.45, ambiguity_margin=0.05
    )
    assert seq_result == mat_result
