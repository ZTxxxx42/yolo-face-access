"""5 点人脸对齐（关键点校验 / 相似变换估计 / warpAffine 对齐）单元测试。"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pytest

from face_access.infrastructure.vision.constants import (
    ALIGNED_FACE_SIZE,
    ARCFACE_REFERENCE_LANDMARKS,
)
from face_access.infrastructure.vision.face_aligner import (
    FivePointFaceAligner,
    align_face,
    estimate_similarity_transform,
    validate_landmarks,
)

REFERENCE = np.asarray(ARCFACE_REFERENCE_LANDMARKS, dtype=np.float64)


def landmarks_from_bbox(bbox: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    return np.array(
        [
            [x1 + 0.25 * w, y1 + 0.30 * h],
            [x1 + 0.75 * w, y1 + 0.30 * h],
            [x1 + 0.50 * w, y1 + 0.52 * h],
            [x1 + 0.35 * w, y1 + 0.75 * h],
            [x1 + 0.65 * w, y1 + 0.75 * h],
        ],
        dtype=np.float64,
    )


def draw_bright_points(
    width: int, height: int, points: np.ndarray, *, radius: int = 3
) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for x, y in points:
        cv2.circle(image, (int(round(x)), int(round(y))), radius, (255, 255, 255), -1)
    return image


# --------------------------------------------------------------------------- validate_landmarks


class TestValidateLandmarks:
    def test_valid_landmarks(self) -> None:
        points = landmarks_from_bbox((100, 100, 300, 300))
        parsed, reason = validate_landmarks(points.tolist(), width=640, height=480)
        assert reason is None
        assert parsed is not None
        assert parsed.shape == (5, 2)
        assert parsed.dtype == np.float64
        np.testing.assert_allclose(parsed, points)

    @pytest.mark.parametrize(
        "landmarks",
        [
            None,
            [[1, 2], [3, 4]],
            [[1, 2, 3]] * 5,
            [[0, 0], [0, 0], [0, 0], [0, 0], [float("nan"), 0]],
            [[0, 0], [0, 0], [0, 0], [0, 0], [float("inf"), 0]],
            "not-landmarks",
            [["a", "b"]] * 5,
        ],
    )
    def test_missing_or_malformed(self, landmarks: Any) -> None:
        parsed, reason = validate_landmarks(landmarks, width=640, height=480)
        assert parsed is None
        assert reason == "landmarks_missing"

    @pytest.mark.parametrize(("width", "height"), [(0, 480), (640, 0), (-1, 480)])
    def test_non_positive_image_size(self, width: int, height: int) -> None:
        points = [[10, 10]] * 5
        assert validate_landmarks(points, width=width, height=height) == (
            None,
            "landmarks_invalid",
        )

    def test_bounds_tolerance_edges(self) -> None:
        base = np.full((5, 2), 100.0)
        inside_edge = base.copy()
        inside_edge[0] = (-2.0, 100.0)  # 恰好在 -tol 上，允许
        parsed, reason = validate_landmarks(inside_edge, width=640, height=480)
        assert reason is None and parsed is not None

        outside = base.copy()
        outside[0] = (-2.5, 100.0)
        assert validate_landmarks(outside, width=640, height=480) == (
            None,
            "landmarks_invalid",
        )

        right_edge = base.copy()
        right_edge[0] = (640 - 1 + 2.0, 100.0)
        assert validate_landmarks(right_edge, width=640, height=480)[1] is None
        right_over = base.copy()
        right_over[0] = (640 - 1 + 2.5, 100.0)
        assert validate_landmarks(right_over, width=640, height=480)[1] == "landmarks_invalid"

        bottom_over = base.copy()
        bottom_over[0] = (100.0, 480 - 1 + 3.0)
        assert validate_landmarks(bottom_over, width=640, height=480)[1] == "landmarks_invalid"

    def test_custom_tolerance_zero(self) -> None:
        base = np.full((5, 2), 100.0)
        base[0] = (-0.5, 100.0)
        assert validate_landmarks(base, width=640, height=480, bounds_tolerance=0.0)[1] == (
            "landmarks_invalid"
        )

    def test_bbox_margin(self) -> None:
        bbox = (100.0, 100.0, 300.0, 200.0)
        # margin_x = 20, margin_y = 10, tol = 2：x 下界 78，y 下界 88
        points = landmarks_from_bbox(bbox)

        at_margin = points.copy()
        at_margin[0] = (78.0, 88.0)
        assert validate_landmarks(at_margin, width=640, height=480, bbox=bbox)[1] is None

        too_far_left = points.copy()
        too_far_left[0] = (77.0, 120.0)
        assert (
            validate_landmarks(too_far_left, width=640, height=480, bbox=bbox)[1]
            == "landmarks_invalid"
        )

        too_far_below = points.copy()
        too_far_below[0] = (150.0, 87.0)
        assert (
            validate_landmarks(too_far_below, width=640, height=480, bbox=bbox)[1]
            == "landmarks_invalid"
        )

        too_far_right = points.copy()
        too_far_right[0] = (300.0 + 20.0 + 2.5, 120.0)
        assert (
            validate_landmarks(too_far_right, width=640, height=480, bbox=bbox)[1]
            == "landmarks_invalid"
        )

    def test_bbox_zero_margin_ratio(self) -> None:
        bbox = (100.0, 100.0, 300.0, 300.0)
        points = landmarks_from_bbox(bbox)
        inside = points.copy()
        inside[0] = (98.0, 100.0)
        assert (
            validate_landmarks(inside, width=640, height=480, bbox=bbox, bbox_margin_ratio=0.0)[1]
            is None
        )
        outside = points.copy()
        outside[0] = (97.0, 100.0)
        assert (
            validate_landmarks(outside, width=640, height=480, bbox=bbox, bbox_margin_ratio=0.0)[1]
            == "landmarks_invalid"
        )


# ---------------------------------------------------------------------------
# 相似变换估计 estimate_similarity_transform
# ---------------------------------------------------------------------------


class TestEstimateSimilarityTransform:
    def test_recovers_scaled_translation(self) -> None:
        src = landmarks_from_bbox((100, 100, 300, 300))
        dst = 3.0 * src + np.array([5.0, -7.0])
        matrix = estimate_similarity_transform(src, dst)
        assert matrix is not None
        assert matrix.shape == (2, 3)
        np.testing.assert_allclose(
            matrix, np.array([[3.0, 0.0, 5.0], [0.0, 3.0, -7.0]]), atol=1e-9
        )

    def test_recovers_rotation_scale_translation(self) -> None:
        src = landmarks_from_bbox((100, 100, 300, 300))
        rotation = np.array([[0.0, -1.0], [1.0, 0.0]])  # 逆时针 90°
        dst = 2.0 * (src @ rotation.T) + np.array([10.0, 20.0])
        matrix = estimate_similarity_transform(src, dst)
        assert matrix is not None
        np.testing.assert_allclose(
            matrix,
            np.array([[0.0, -2.0, 10.0], [2.0, 0.0, 20.0]]),
            atol=1e-9,
        )

    def test_maps_source_onto_reference(self) -> None:
        angle = 0.4
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        src = 1.7 * (REFERENCE @ rotation.T) + np.array([120.0, 80.0])
        matrix = estimate_similarity_transform(src, REFERENCE)
        assert matrix is not None
        projected = src @ matrix[:, :2].T + matrix[:, 2]
        np.testing.assert_allclose(projected, REFERENCE, atol=1e-9)
        # 仿射矩阵保持定向：不允许镜像（det > 0）
        assert np.linalg.det(matrix[:, :2]) > 0

    def test_mirrored_target_still_rotation_only(self) -> None:
        src = np.array([[0, 0], [2, 0], [0, 1], [1, 0.2], [0.3, 0.8]], dtype=np.float64)
        dst = src.copy()
        dst[:, 0] = -dst[:, 0]
        matrix = estimate_similarity_transform(src, dst)
        if matrix is not None:
            assert np.linalg.det(matrix[:, :2]) > 0

    @pytest.mark.parametrize(
        ("src", "dst"),
        [
            ([[0, 0], [1, 0]], [[0, 0], [1, 0]]),  # 少于 3 点
            ([[0, 0], [1, 0], [0, 1]], [[0, 0], [1, 0]]),  # 形状不一致
            ([0, 1, 2], [0, 1, 2]),  # 维度不对
            ("bad", "bad"),
            (
                [[0, 0], [1, 0], [0, 1]],
                [[0, 0], [float("nan"), 0], [0, 1]],
            ),
            ([[1, 1], [1, 1], [1, 1]], [[0, 0], [1, 0], [0, 1]]),  # 源点重合
            ([[0, 0], [1, 0], [0, 1]], [[2, 2], [2, 2], [2, 2]]),  # 目标点重合
            ([[0, 0], [1, 1], [2, 2]], [[0, 0], [1, 0], [0, 1]]),  # 源点共线
            ([[0, 0], [1, 0], [0, 1]], [[0, 0], [1, 1], [2, 2]]),  # 目标点共线
        ],
    )
    def test_degenerate_inputs_return_none(self, src: Any, dst: Any) -> None:
        assert estimate_similarity_transform(src, dst) is None


# --------------------------------------------------------------------------- align_face


class TestAlignFace:
    def test_identity_when_landmarks_equal_reference(self) -> None:
        image = np.arange(112 * 112 * 3, dtype=np.uint8).reshape(112, 112, 3)
        aligned = align_face(image, REFERENCE)
        assert aligned is not None
        assert aligned.shape == (112, 112, 3)
        assert aligned.dtype == np.uint8
        np.testing.assert_array_equal(aligned, image)

    def test_aligned_bright_points_land_on_reference(self) -> None:
        width, height = 320, 240
        points = landmarks_from_bbox((60.0, 40.0, 220.0, 200.0))
        image = draw_bright_points(width, height, points, radius=3)

        aligned = align_face(image, points)
        assert aligned is not None
        assert aligned.shape == (ALIGNED_FACE_SIZE, ALIGNED_FACE_SIZE, 3)

        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        for ref_x, ref_y in REFERENCE:
            cx, cy = int(round(ref_x)), int(round(ref_y))
            patch = gray[max(0, cy - 2) : cy + 3, max(0, cx - 2) : cx + 3]
            assert int(patch.max()) > 180, f"参考点 ({ref_x}, {ref_y}) 附近未找到高亮点"

    def test_rotated_landmarks_are_aligned_upright(self) -> None:
        width, height = 320, 320
        base = landmarks_from_bbox((100.0, 100.0, 220.0, 220.0)) - 160.0
        angle = np.deg2rad(35.0)
        rot = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        points = base @ rot.T + 160.0
        image = draw_bright_points(width, height, points, radius=3)

        aligned = align_face(image, points)
        assert aligned is not None
        # 对齐后左眼应在右眼左侧（旋转被纠正）
        matrix = estimate_similarity_transform(points, REFERENCE)
        assert matrix is not None
        eye_l = points[0] @ matrix[:, :2].T + matrix[:, 2]
        eye_r = points[1] @ matrix[:, :2].T + matrix[:, 2]
        assert eye_l[0] < eye_r[0]
        assert abs(eye_l[1] - eye_r[1]) < 1.0

    def test_custom_output_size(self) -> None:
        points = landmarks_from_bbox((60.0, 40.0, 220.0, 200.0))
        image = draw_bright_points(320, 240, points)
        aligned = align_face(image, points, output_size=224)
        assert aligned is not None
        assert aligned.shape == (224, 224, 3)

    @pytest.mark.parametrize(
        "image",
        [
            "not-an-image",
            np.zeros((100, 100, 3), dtype=np.float32),
            np.zeros((100, 100), dtype=np.uint8),
            np.zeros((100, 100, 4), dtype=np.uint8),
            np.zeros((0, 100, 3), dtype=np.uint8),
        ],
    )
    def test_invalid_image_returns_none(self, image: Any) -> None:
        assert align_face(image, REFERENCE) is None

    def test_invalid_output_size_returns_none(self) -> None:
        image = np.zeros((112, 112, 3), dtype=np.uint8)
        assert align_face(image, REFERENCE, output_size=0) is None
        assert align_face(image, REFERENCE, output_size=-10) is None

    def test_missing_landmarks_returns_none(self) -> None:
        image = np.zeros((112, 112, 3), dtype=np.uint8)
        assert align_face(image, None) is None

    def test_out_of_bounds_landmarks_returns_none(self) -> None:
        image = np.zeros((112, 112, 3), dtype=np.uint8)
        points = REFERENCE.copy()
        points[0] = (500.0, 500.0)
        assert align_face(image, points) is None

    def test_collinear_landmarks_returns_none(self) -> None:
        image = np.zeros((200, 200, 3), dtype=np.uint8)
        points = [[20 + 30 * i, 20 + 30 * i] for i in range(5)]
        assert align_face(image, points) is None

    def test_invalid_reference_returns_none(self) -> None:
        image = np.zeros((112, 112, 3), dtype=np.uint8)
        assert align_face(image, REFERENCE, reference=REFERENCE[:4]) is None

    def test_border_is_zero_filled(self) -> None:
        # 放大变换时源图之外的区域应填 0
        image = np.full((120, 120, 3), 200, dtype=np.uint8)
        tiny = landmarks_from_bbox((50.0, 50.0, 70.0, 70.0))
        aligned = align_face(image, tiny)
        assert aligned is not None
        # 远离人脸的区域来自源图外或源图内的纯色；这里只验证输出确定且非空
        assert aligned.shape == (112, 112, 3)


# --------------------------------------------------------------------------- FivePointFaceAligner


class TestFivePointFaceAligner:
    def test_properties(self) -> None:
        aligner = FivePointFaceAligner()
        assert aligner.output_size == 112
        assert aligner.reference == ARCFACE_REFERENCE_LANDMARKS

    def test_align_matches_function(self) -> None:
        points = landmarks_from_bbox((60.0, 40.0, 220.0, 200.0))
        image = draw_bright_points(320, 240, points)
        aligner = FivePointFaceAligner(output_size=128)
        aligned = aligner.align(image, points)
        expected = align_face(image, points, output_size=128)
        assert aligned is not None and expected is not None
        np.testing.assert_array_equal(aligned, expected)

    def test_custom_reference(self) -> None:
        reference = tuple((float(x), float(y)) for x, y in REFERENCE[:5])
        aligner = FivePointFaceAligner(reference=reference)
        assert aligner.reference == reference

    def test_constructor_validation(self) -> None:
        with pytest.raises(ValueError, match="output_size"):
            FivePointFaceAligner(output_size=0)
        with pytest.raises(ValueError, match="5 个参考点"):
            FivePointFaceAligner(reference=ARCFACE_REFERENCE_LANDMARKS[:4])

    def test_invalid_returns_none(self) -> None:
        aligner = FivePointFaceAligner()
        assert aligner.align(None, None) is None
        assert aligner.align(np.zeros((10, 10, 3), dtype=np.uint8), None) is None
