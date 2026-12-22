"""人脸质量校验测试（DESIGN 5.6 / 10.2）。"""

from __future__ import annotations

import pytest

from face_access.domain.enums import FaceQualityRejection
from face_access.domain.errors import ValidationError
from face_access.domain.quality import (
    FaceQualityMetrics,
    QualityResult,
    QualityThresholds,
    bbox_short_side,
    build_metrics,
    check_face_quality,
    evaluate_recognition_quality,
    evaluate_registration_quality,
    face_ratio_from_bbox,
)


def _metrics(
    *,
    det_score: float = 0.9,
    face_size_px: float = 100.0,
    face_ratio: float = 0.1,
    blur_score: float = 100.0,
) -> FaceQualityMetrics:
    return FaceQualityMetrics(
        det_score=det_score,
        face_size_px=face_size_px,
        face_ratio=face_ratio,
        blur_score=blur_score,
    )


def test_default_thresholds_match_design() -> None:
    thresholds = QualityThresholds()
    assert thresholds.min_face_size_px == 80.0
    assert thresholds.min_face_ratio == 0.03
    assert thresholds.min_det_score == 0.6
    assert thresholds.min_blur_score == 60.0


def test_valid_metrics_pass_registration_and_recognition() -> None:
    thresholds = QualityThresholds()
    metrics = _metrics()
    assert check_face_quality(metrics, thresholds) == QualityResult(passed=True, reason=None)
    assert evaluate_recognition_quality(metrics, thresholds).passed is True
    assert evaluate_registration_quality(1, metrics, thresholds).passed is True


# --- 人脸数量 ---


def test_no_face_rejected() -> None:
    thresholds = QualityThresholds()
    result = evaluate_registration_quality(0, None, thresholds)
    assert result.passed is False
    assert result.reason is FaceQualityRejection.NO_FACE
    # 即使传入了指标，0 张脸仍为 no_face
    assert evaluate_registration_quality(0, _metrics(), thresholds).reason is (
        FaceQualityRejection.NO_FACE
    )


def test_multiple_faces_rejected_before_metrics() -> None:
    thresholds = QualityThresholds()
    result = evaluate_registration_quality(2, _metrics(), thresholds)
    assert result.passed is False
    assert result.reason is FaceQualityRejection.MULTIPLE_FACES
    assert evaluate_registration_quality(3, None, thresholds).reason is (
        FaceQualityRejection.MULTIPLE_FACES
    )


def test_single_face_requires_metrics() -> None:
    with pytest.raises(ValidationError) as excinfo:
        evaluate_registration_quality(1, None, QualityThresholds())
    assert excinfo.value.field == "metrics"


def test_negative_face_count_rejected() -> None:
    with pytest.raises(ValidationError) as excinfo:
        evaluate_registration_quality(-1, None, QualityThresholds())
    assert excinfo.value.field == "face_count"


# --- 阈值边界（等号通过） ---


@pytest.mark.parametrize(
    ("metrics", "expected"),
    [
        (_metrics(face_size_px=80.0), None),
        (_metrics(face_size_px=79.999), FaceQualityRejection.FACE_TOO_SMALL),
        (_metrics(face_ratio=0.03), None),
        (_metrics(face_ratio=0.0299), FaceQualityRejection.FACE_RATIO_TOO_SMALL),
        (_metrics(det_score=0.6), None),
        (_metrics(det_score=0.5999), FaceQualityRejection.LOW_DET_SCORE),
        (_metrics(blur_score=60.0), None),
        (_metrics(blur_score=59.999), FaceQualityRejection.BLURRY),
    ],
)
def test_threshold_boundaries(
    metrics: FaceQualityMetrics, expected: FaceQualityRejection | None
) -> None:
    thresholds = QualityThresholds()
    result = check_face_quality(metrics, thresholds)
    if expected is None:
        assert result.passed is True
        assert result.reason is None
    else:
        assert result.passed is False
        assert result.reason is expected
    # 识别级复用同一套阈值
    rec_result = evaluate_recognition_quality(metrics, thresholds)
    assert rec_result.reason is expected


def test_rejection_priority_order() -> None:
    thresholds = QualityThresholds()
    all_bad = _metrics(det_score=0.1, face_size_px=10, face_ratio=0.001, blur_score=1)
    assert check_face_quality(all_bad, thresholds).reason is (
        FaceQualityRejection.FACE_TOO_SMALL
    )

    ratio_det_blur_bad = _metrics(det_score=0.1, face_size_px=80, face_ratio=0.001, blur_score=1)
    assert check_face_quality(ratio_det_blur_bad, thresholds).reason is (
        FaceQualityRejection.FACE_RATIO_TOO_SMALL
    )

    det_blur_bad = _metrics(det_score=0.1, face_size_px=80, face_ratio=0.03, blur_score=1)
    assert check_face_quality(det_blur_bad, thresholds).reason is (
        FaceQualityRejection.LOW_DET_SCORE
    )

    blur_bad = _metrics(blur_score=1, face_size_px=80, face_ratio=0.03, det_score=0.6)
    assert check_face_quality(blur_bad, thresholds).reason is FaceQualityRejection.BLURRY


# --- 参数化阈值 ---


def test_custom_thresholds_are_honored() -> None:
    strict = QualityThresholds(
        min_face_size_px=200.0,
        min_face_ratio=0.2,
        min_det_score=0.95,
        min_blur_score=500.0,
    )
    metrics = _metrics(det_score=0.9, face_size_px=100, face_ratio=0.1, blur_score=100)
    assert check_face_quality(metrics, strict).reason is FaceQualityRejection.FACE_TOO_SMALL

    loose = QualityThresholds(
        min_face_size_px=40.0,
        min_face_ratio=0.01,
        min_det_score=0.4,
        min_blur_score=20.0,
    )
    assert check_face_quality(metrics, loose).passed is True


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"min_face_size_px": -1.0}, "min_face_size_px"),
        ({"min_face_ratio": -0.01}, "min_face_ratio"),
        ({"min_face_ratio": 1.01}, "min_face_ratio"),
        ({"min_det_score": -0.1}, "min_det_score"),
        ({"min_det_score": 1.1}, "min_det_score"),
        ({"min_blur_score": -1.0}, "min_blur_score"),
        ({"min_blur_score": float("nan")}, "min_blur_score"),
    ],
)
def test_invalid_thresholds_rejected(kwargs: dict[str, float], field: str) -> None:
    with pytest.raises(ValidationError) as excinfo:
        QualityThresholds(**kwargs)
    assert excinfo.value.field == field


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"det_score": 1.2}, "det_score"),
        ({"det_score": -0.1}, "det_score"),
        ({"face_size_px": -1.0}, "face_size_px"),
        ({"face_ratio": -0.01}, "face_ratio"),
        ({"face_ratio": 1.2}, "face_ratio"),
        ({"blur_score": -1.0}, "blur_score"),
        ({"blur_score": float("inf")}, "blur_score"),
    ],
)
def test_invalid_metrics_rejected(kwargs: dict[str, float], field: str) -> None:
    with pytest.raises(ValidationError) as excinfo:
        _metrics(**kwargs)
    assert excinfo.value.field == field


# --- 几何辅助 ---


def test_bbox_short_side() -> None:
    assert bbox_short_side((0.0, 0.0, 100.0, 200.0)) == 100.0
    assert bbox_short_side((10.0, 10.0, 20.0, 15.0)) == 5.0
    assert bbox_short_side((0.0, 0.0, 80.0, 80.0)) == 80.0


def test_bbox_short_side_rejects_invalid_box() -> None:
    with pytest.raises(ValidationError):
        bbox_short_side((100.0, 0.0, 50.0, 100.0))
    with pytest.raises(ValidationError):
        bbox_short_side((0.0, 0.0, float("nan"), 100.0))


def test_face_ratio_uses_frame_short_side() -> None:
    # 画面 1920x1080，短边 1080；人脸框短边 108 → 0.1
    assert face_ratio_from_bbox((0.0, 0.0, 108.0, 200.0), 1920.0, 1080.0) == pytest.approx(0.1)
    with pytest.raises(ValidationError):
        face_ratio_from_bbox((0.0, 0.0, 108.0, 200.0), 0.0, 1080.0)
    with pytest.raises(ValidationError):
        face_ratio_from_bbox((0.0, 0.0, 108.0, 200.0), float("nan"), 1080.0)


def test_build_metrics_and_registration_flow() -> None:
    thresholds = QualityThresholds()
    # 画面短边 1080，人脸短边 80 → 比例 80/1080 ≈ 0.074 >= 0.03
    metrics = build_metrics(
        bbox=(100.0, 100.0, 180.0, 260.0),
        frame_width=1920.0,
        frame_height=1080.0,
        det_score=0.6,
        blur_score=60.0,
    )
    assert metrics.face_size_px == 80.0
    assert metrics.face_ratio == pytest.approx(80.0 / 1080.0)
    assert evaluate_registration_quality(1, metrics, thresholds).passed is True

    # 大画面下比例门槛先于尺寸触发：画面短边 4000，人脸短边 80 → 比例 0.02 < 0.03
    big_frame_metrics = build_metrics(
        bbox=(0.0, 0.0, 80.0, 80.0),
        frame_width=6000.0,
        frame_height=4000.0,
        det_score=0.9,
        blur_score=100.0,
    )
    assert evaluate_registration_quality(1, big_frame_metrics, thresholds).reason is (
        FaceQualityRejection.FACE_RATIO_TOO_SMALL
    )


def test_quality_result_allowed_property() -> None:
    assert QualityResult(passed=True, reason=None).passed is True
    with pytest.raises(ValidationError):
        QualityResult(passed=True, reason=FaceQualityRejection.BLURRY)
    with pytest.raises(ValidationError):
        QualityResult(passed=False, reason=None)
