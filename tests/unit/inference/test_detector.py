"""YOLO 人脸检测器（预处理 / 解码 / NMS / OnnxModel 封装）单元测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from face_access.infrastructure.vision.constants import CANONICAL_KEYPOINT_ORDER
from face_access.infrastructure.vision.errors import ModelInferenceError
from face_access.infrastructure.vision.onnx_session import OnnxModel
from face_access.infrastructure.vision.yolo_face_detector import (
    LetterboxInfo,
    YoloFaceDetector,
    decode_detections,
    letterbox,
    nms_indices,
    parse_output,
    preprocess_detector,
)


class RecordingSession:
    """记录 run 调用并返回固定输出的 ONNX 会话替身。"""

    def __init__(self, outputs: Any, *, error: BaseException | None = None) -> None:
        self.outputs = outputs
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def run(self, output_names: Any, feeds: dict[str, Any]) -> Any:
        self.calls.append(dict(feeds))
        if self.error is not None:
            raise self.error
        return self.outputs


def make_model(
    outputs: Any,
    *,
    input_names: tuple[str, ...] = ("images",),
    output_names: tuple[str, ...] = ("output0",),
    error: BaseException | None = None,
) -> tuple[OnnxModel, RecordingSession]:
    session = RecordingSession(outputs, error=error)
    model = OnnxModel(
        session,
        providers=("CPUExecutionProvider",),
        model_path=Path("models/detector.onnx"),
        input_names=input_names,
        output_names=output_names,
        input_shapes=((1, 3, 640, 640),),
        output_shapes=((1, 8400, 20),),
    )
    return model, session


def make_row_v8(
    cx: float,
    cy: float,
    w: float,
    h: float,
    score: float,
    kpts: list[tuple[float, float]] | None = None,
    *,
    kpt_conf: float = 0.9,
) -> list[float]:
    row = [cx, cy, w, h, score]
    points = kpts or [(cx, cy)] * 5
    for x, y in points:
        row.extend([x, y, kpt_conf])
    assert len(row) == 20
    return row


def make_row_v5(
    cx: float,
    cy: float,
    w: float,
    h: float,
    obj: float,
    cls: float,
    kpts: list[tuple[float, float]] | None = None,
) -> list[float]:
    row = [cx, cy, w, h, obj, cls]
    points = kpts or [(cx, cy)] * 5
    for x, y in points:
        row.extend([x, y])
    assert len(row) == 16
    return row


def assert_points_close(actual: Any, expected: Any, *, atol: float = 1e-4) -> None:
    assert actual is not None
    got = np.asarray(actual, dtype=np.float64).reshape(-1, 2)
    want = np.asarray(expected, dtype=np.float64).reshape(-1, 2)
    np.testing.assert_allclose(got, want, atol=atol)


def make_info(
    *,
    scale_x: float = 2.0,
    scale_y: float = 2.0,
    pad_left: int = 10,
    pad_top: int = 20,
    orig_width: int = 100,
    orig_height: int = 50,
    input_size: int = 120,
) -> LetterboxInfo:
    return LetterboxInfo(
        scale_x=scale_x,
        scale_y=scale_y,
        pad_left=pad_left,
        pad_top=pad_top,
        orig_width=orig_width,
        orig_height=orig_height,
        input_size=input_size,
    )


# --------------------------------------------------------------------------- letterbox


class TestLetterbox:
    def test_square_image_no_padding(self) -> None:
        image = np.full((640, 640, 3), 77, dtype=np.uint8)
        canvas, info = letterbox(image, 640)
        assert canvas.shape == (640, 640, 3)
        assert canvas.dtype == np.uint8
        assert np.array_equal(canvas, image)
        assert info.scale_x == 1.0
        assert info.scale_y == 1.0
        assert info.pad_left == 0
        assert info.pad_top == 0
        assert info.orig_width == 640
        assert info.orig_height == 640
        assert info.input_size == 640

    def test_landscape_image_padded_top_bottom(self) -> None:
        image = np.full((720, 1280, 3), 50, dtype=np.uint8)
        canvas, info = letterbox(image, 640, pad_value=114)
        assert canvas.shape == (640, 640, 3)
        assert info.scale_x == pytest.approx(0.5)
        assert info.scale_y == pytest.approx(0.5)
        assert info.pad_left == 0
        assert info.pad_top == 140
        assert np.all(canvas[:140] == 114)
        assert np.all(canvas[500:] == 114)
        assert np.all(canvas[140:500] == 50)

    def test_portrait_image_padded_left_right(self) -> None:
        image = np.full((100, 50, 3), 33, dtype=np.uint8)
        canvas, info = letterbox(image, 640, pad_value=10)
        assert info.scale_x == pytest.approx(6.4)
        assert info.scale_y == pytest.approx(6.4)
        assert info.pad_left == 160
        assert info.pad_top == 0
        assert np.all(canvas[:, 0] == 10)
        assert np.all(canvas[:, 160:480] == 33)

    def test_centered_padding_with_floor(self) -> None:
        image = np.full((2, 3, 3), 200, dtype=np.uint8)
        canvas, info = letterbox(image, 10, pad_value=0)
        assert info.scale_x == pytest.approx(10 / 3)
        assert info.scale_y == pytest.approx(7 / 2)
        assert info.pad_left == 0
        assert info.pad_top == 1
        assert info.orig_width == 3
        assert info.orig_height == 2
        assert canvas[0, 0, 0] == 0
        assert canvas[1, 0, 0] == 200

    def test_invalid_arguments(self) -> None:
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="input_size"):
            letterbox(image, 0)
        with pytest.raises(ValueError, match="pad_value"):
            letterbox(image, 32, pad_value=256)
        with pytest.raises(ValueError, match="pad_value"):
            letterbox(image, 32, pad_value=-1)

    @pytest.mark.parametrize(
        "image",
        [
            "not-an-array",
            np.zeros((10, 10, 3), dtype=np.float32),
            np.zeros((10, 10), dtype=np.uint8),
            np.zeros((10, 10, 4), dtype=np.uint8),
            np.zeros((0, 10, 3), dtype=np.uint8),
        ],
    )
    def test_invalid_image(self, image: Any) -> None:
        with pytest.raises(ModelInferenceError):
            letterbox(image, 64)

    def test_map_point_and_box(self) -> None:
        info = make_info()
        assert info.map_point(10.0, 20.0) == pytest.approx((0.0, 0.0))
        assert info.map_point(70.0, 50.0) == pytest.approx((30.0, 15.0))
        # 点不裁剪，可落在原图外
        assert info.map_point(0.0, 0.0) == pytest.approx((-5.0, -10.0))
        # 框裁剪到原图范围
        assert info.map_box(0.0, 0.0, 500.0, 500.0) == pytest.approx((0.0, 0.0, 100.0, 50.0))
        assert info.map_box(50.0, 30.0, 90.0, 70.0) == pytest.approx((20.0, 5.0, 40.0, 25.0))


class TestPreprocessDetector:
    def test_blob_layout_and_rgb_conversion(self) -> None:
        image = np.full((640, 640, 3), (10, 20, 30), dtype=np.uint8)  # BGR
        blob, info = preprocess_detector(image, 640)
        assert blob.shape == (1, 3, 640, 640)
        assert blob.dtype == np.float32
        assert blob.flags["C_CONTIGUOUS"]
        assert blob[0, 0, 0, 0] == pytest.approx(30 / 255)
        assert blob[0, 1, 0, 0] == pytest.approx(20 / 255)
        assert blob[0, 2, 0, 0] == pytest.approx(10 / 255)
        assert info.scale_x == pytest.approx(1.0)

    def test_padding_pixels_normalized(self) -> None:
        image = np.zeros((50, 100, 3), dtype=np.uint8)
        blob, info = preprocess_detector(image, 64, pad_value=114)
        assert info.pad_top == 16
        assert blob[0, 0, 0, 0] == pytest.approx(114 / 255)

    def test_invalid_color(self) -> None:
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="RGB"):
            preprocess_detector(image, 64, color="BGR")

    def test_invalid_image_propagates(self) -> None:
        with pytest.raises(ModelInferenceError):
            preprocess_detector("bad", 64)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- nms_indices


class TestNmsIndices:
    def test_empty_input(self) -> None:
        result = nms_indices(np.zeros((0, 4)), np.zeros((0,)), 0.45)
        assert result.shape == (0,)
        assert result.dtype == np.int64

    def test_mismatched_lengths_return_empty(self) -> None:
        result = nms_indices(np.zeros((2, 4)), np.zeros((3,)), 0.45)
        assert result.shape == (0,)

    def test_suppresses_overlap_above_threshold(self) -> None:
        boxes = np.array([[0, 0, 2, 1], [0, 0, 1, 1]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)
        # IoU = 1 / (2 + 1 - 1) = 0.5；0.45 阈值下抑制，0.5 阈值下保留
        assert nms_indices(boxes, scores, 0.45).tolist() == [0]
        assert nms_indices(boxes, scores, 0.5).tolist() == [0, 1]

    def test_output_sorted_by_score_desc(self) -> None:
        boxes = np.array(
            [[0, 0, 1, 1], [10, 10, 11, 11], [20, 20, 21, 21]], dtype=np.float32
        )
        scores = np.array([0.6, 0.9, 0.7], dtype=np.float32)
        assert nms_indices(boxes, scores, 0.45).tolist() == [1, 2, 0]

    def test_zero_area_boxes_not_suppressed(self) -> None:
        boxes = np.array([[5, 5, 5, 5], [20, 20, 21, 21]], dtype=np.float32)
        scores = np.array([0.8, 0.7], dtype=np.float32)
        assert nms_indices(boxes, scores, 0.45).tolist() == [0, 1]

    def test_iou_threshold_validation(self) -> None:
        boxes = np.zeros((1, 4))
        scores = np.zeros((1,))
        with pytest.raises(ValueError, match="iou_threshold"):
            nms_indices(boxes, scores, 1.5)
        with pytest.raises(ValueError, match="iou_threshold"):
            nms_indices(boxes, scores, -0.1)


# --------------------------------------------------------------------------- parse_output


class TestParseOutput:
    def test_channels_last(self) -> None:
        raw = np.zeros((1, 5, 20), dtype=np.float32)
        parsed = parse_output(raw, "yolov8-face-kpt20")
        assert parsed.shape == (5, 20)

    def test_channels_first_transposed(self) -> None:
        raw = np.arange(1 * 20 * 5, dtype=np.float32).reshape(1, 20, 5)
        parsed = parse_output(raw, "yolov8-face-kpt20")
        assert parsed.shape == (5, 20)
        assert parsed[0, 0] == raw[0, 0, 0]
        assert parsed[0, 19] == raw[0, 19, 0]

    def test_two_dimensional_input(self) -> None:
        parsed = parse_output(np.zeros((7, 16)), "yolov5-face-kpt16")
        assert parsed.shape == (7, 16)

    def test_batch_not_one_rejected(self) -> None:
        with pytest.raises(ModelInferenceError, match="batch"):
            parse_output(np.zeros((2, 5, 20)), "yolov8-face-kpt20")

    def test_wrong_rank_rejected(self) -> None:
        with pytest.raises(ModelInferenceError, match="形状非法"):
            parse_output(np.zeros((5,)), "yolov8-face-kpt20")

    def test_unknown_layout_rejected(self) -> None:
        with pytest.raises(ModelInferenceError, match="不支持的检测输出布局"):
            parse_output(np.zeros((1, 5, 20)), "nope")

    def test_channel_mismatch_rejected(self) -> None:
        with pytest.raises(ModelInferenceError, match="通道数"):
            parse_output(np.zeros((1, 5, 16)), "yolov8-face-kpt20")


# --------------------------------------------------------------------------- decode_detections


class TestDecodeDetectionsV8:
    def test_maps_box_and_landmarks_to_original_image(self) -> None:
        info = make_info()
        kpts = [(50, 30), (90, 30), (70, 45), (58, 62), (82, 62)]
        row = make_row_v8(70, 50, 40, 40, 0.87, kpts)
        raw = np.array([[row]], dtype=np.float32)  # (1, 1, 20)

        detections = decode_detections(
            raw,
            info,
            conf_threshold=0.5,
            nms_iou=0.45,
            max_detections=10,
            layout="yolov8-face-kpt20",
            source="rtsp",
        )
        assert len(detections) == 1
        det = detections[0]
        assert det.bbox == pytest.approx((20.0, 5.0, 40.0, 25.0))
        assert det.score == pytest.approx(0.87)
        assert det.source == "rtsp"
        assert det.landmarks is not None
        assert_points_close(
            det.landmarks,
            ((20.0, 5.0), (40.0, 5.0), (30.0, 12.5), (24.0, 21.0), (36.0, 21.0)),
        )

    def test_score_only_uses_class_channel(self) -> None:
        info = make_info()
        row = make_row_v8(70, 50, 40, 40, 0.3, kpt_conf=1.0)
        dets = decode_detections(
            np.array([row]),
            info,
            conf_threshold=0.5,
            nms_iou=0.45,
            max_detections=10,
            layout="yolov8-face-kpt20",
        )
        assert dets == []

    def test_threshold_equality_passes(self) -> None:
        info = make_info()
        row = make_row_v8(70, 50, 40, 40, 0.5)
        dets = decode_detections(
            np.array([row]),
            info,
            conf_threshold=0.5,
            nms_iou=0.45,
            max_detections=10,
            layout="yolov8-face-kpt20",
        )
        assert len(dets) == 1
        assert dets[0].score == pytest.approx(0.5)

    def test_channels_first_raw(self) -> None:
        info = make_info()
        row = np.array(make_row_v8(70, 50, 40, 40, 0.9), dtype=np.float32)
        raw = row.reshape(20, 1)[np.newaxis, ...]  # (1, 20, 1)
        dets = decode_detections(
            raw,
            info,
            conf_threshold=0.5,
            nms_iou=0.45,
            max_detections=10,
            layout="yolov8-face-kpt20",
        )
        assert len(dets) == 1
        assert dets[0].bbox == pytest.approx((20.0, 5.0, 40.0, 25.0))

    def test_nms_and_max_detections(self) -> None:
        info = make_info()
        r1 = make_row_v8(70, 50, 40, 40, 0.9)
        r2 = make_row_v8(71, 50, 40, 40, 0.8)  # 与 r1 高度重叠
        r3 = make_row_v8(170, 50, 40, 40, 0.7)  # 远端，部分裁剪后仍有效
        dets = decode_detections(
            np.array([r1, r2, r3]),
            info,
            conf_threshold=0.5,
            nms_iou=0.45,
            max_detections=10,
            layout="yolov8-face-kpt20",
        )
        assert len(dets) == 2
        assert dets[0].score == pytest.approx(0.9)
        assert dets[1].score == pytest.approx(0.7)

        top1 = decode_detections(
            np.array([r1, r3]),
            info,
            conf_threshold=0.5,
            nms_iou=0.45,
            max_detections=1,
            layout="yolov8-face-kpt20",
        )
        assert [d.score for d in top1] == [pytest.approx(0.9)]

    def test_zero_max_detections_returns_empty(self) -> None:
        info = make_info()
        row = make_row_v8(70, 50, 40, 40, 0.9)
        assert (
            decode_detections(
                np.array([row]),
                info,
                conf_threshold=0.5,
                nms_iou=0.45,
                max_detections=0,
                layout="yolov8-face-kpt20",
            )
            == []
        )

    def test_negative_max_detections_rejected(self) -> None:
        with pytest.raises(ValueError, match="max_detections"):
            decode_detections(
                np.zeros((0, 20)),
                make_info(),
                conf_threshold=0.5,
                nms_iou=0.45,
                max_detections=-1,
                layout="yolov8-face-kpt20",
            )

    def test_empty_rows(self) -> None:
        assert (
            decode_detections(
                np.zeros((1, 0, 20)),
                make_info(),
                conf_threshold=0.5,
                nms_iou=0.45,
                max_detections=10,
                layout="yolov8-face-kpt20",
            )
            == []
        )

    def test_non_finite_keypoint_yields_none_landmarks(self) -> None:
        info = make_info()
        kpts = [(float("nan"), 30), (90, 30), (70, 45), (58, 62), (82, 62)]
        row = make_row_v8(70, 50, 40, 40, 0.9, kpts)
        dets = decode_detections(
            np.array([row]),
            info,
            conf_threshold=0.5,
            nms_iou=0.45,
            max_detections=10,
            layout="yolov8-face-kpt20",
        )
        assert len(dets) == 1
        assert dets[0].landmarks is None

    def test_keypoints_not_clipped(self) -> None:
        info = make_info()
        kpts = [(-10, -20)] * 5
        row = make_row_v8(70, 50, 40, 40, 0.9, kpts)
        dets = decode_detections(
            np.array([row]),
            info,
            conf_threshold=0.5,
            nms_iou=0.45,
            max_detections=10,
            layout="yolov8-face-kpt20",
        )
        assert dets[0].landmarks is not None
        assert dets[0].landmarks[0] == pytest.approx((-10.0, -20.0))

    def test_box_clipped_to_image(self) -> None:
        info = make_info()
        # 输入 x 范围 2..42 → 原图 (-4..16) → 裁剪为 0..16
        row = make_row_v8(22, 50, 40, 40, 0.9)
        dets = decode_detections(
            np.array([row]),
            info,
            conf_threshold=0.5,
            nms_iou=0.45,
            max_detections=10,
            layout="yolov8-face-kpt20",
        )
        assert len(dets) == 1
        assert dets[0].bbox[0] == pytest.approx(0.0)
        assert dets[0].bbox[2] == pytest.approx(16.0)

    @pytest.mark.parametrize(
        "row",
        [
            make_row_v8(-100, 50, 10, 10, 0.9),  # 完全在原图左侧之外
            make_row_v8(70, 50, 0, 40, 0.9),  # 宽为 0
            make_row_v8(70, 50, 40, -5, 0.9),  # 高为负
            make_row_v8(float("nan"), 50, 40, 40, 0.9),  # 坐标 NaN
            make_row_v8(70, 50, float("inf"), 40, 0.9),  # 坐标 Inf
            make_row_v8(70, 50, 40, 40, float("nan")),  # 分数 NaN
        ],
    )
    def test_invalid_boxes_dropped(self, row: list[float]) -> None:
        dets = decode_detections(
            np.array([row]),
            make_info(),
            conf_threshold=0.5,
            nms_iou=0.45,
            max_detections=10,
            layout="yolov8-face-kpt20",
        )
        assert dets == []

    def test_keypoint_order_is_reordered_to_canonical(self) -> None:
        info = make_info()
        # 原始顺序：right_mouth, left_mouth, nose, right_eye, left_eye
        raw_order = ["right_mouth", "left_mouth", "nose", "right_eye", "left_eye"]
        raw_points = [(10, 20), (30, 40), (50, 60), (70, 80), (90, 100)]
        row = make_row_v8(70, 50, 40, 40, 0.9, raw_points)
        dets = decode_detections(
            np.array([row]),
            info,
            conf_threshold=0.5,
            nms_iou=0.45,
            max_detections=10,
            layout="yolov8-face-kpt20",
            keypoint_order=raw_order,
        )
        assert dets[0].landmarks is not None
        expected_raw = {
            "right_mouth": raw_points[0],
            "left_mouth": raw_points[1],
            "nose": raw_points[2],
            "right_eye": raw_points[3],
            "left_eye": raw_points[4],
        }
        for got, name in zip(dets[0].landmarks, CANONICAL_KEYPOINT_ORDER, strict=True):
            rx, ry = expected_raw[name]
            assert got == pytest.approx(((rx - 10) / 2.0, (ry - 20) / 2.0))

    def test_invalid_keypoint_order_rejected(self) -> None:
        with pytest.raises(ModelInferenceError, match="关键点顺序非法"):
            decode_detections(
                np.zeros((0, 20)),
                make_info(),
                conf_threshold=0.5,
                nms_iou=0.45,
                max_detections=10,
                layout="yolov8-face-kpt20",
                keypoint_order=["left_eye", "left_eye", "nose", "left_mouth", "right_mouth"],
            )
        with pytest.raises(ModelInferenceError, match="关键点顺序非法"):
            decode_detections(
                np.zeros((0, 20)),
                make_info(),
                conf_threshold=0.5,
                nms_iou=0.45,
                max_detections=10,
                layout="yolov8-face-kpt20",
                keypoint_order=["left_eye", "right_eye"],
            )

    def test_unknown_layout_rejected(self) -> None:
        with pytest.raises(ModelInferenceError, match="不支持的检测输出布局"):
            decode_detections(
                np.zeros((0, 20)),
                make_info(),
                conf_threshold=0.5,
                nms_iou=0.45,
                max_detections=10,
                layout="nope",
            )


class TestDecodeDetectionsV5:
    def test_score_is_objectness_times_class(self) -> None:
        info = make_info()
        kpts = [(50, 30), (90, 30), (70, 45), (58, 62), (82, 62)]
        row = make_row_v5(70, 50, 40, 40, 0.8, 0.9, kpts)
        raw = np.array([row], dtype=np.float32)

        dets = decode_detections(
            raw,
            info,
            conf_threshold=0.7,
            nms_iou=0.45,
            max_detections=10,
            layout="yolov5-face-kpt16",
        )
        assert len(dets) == 1
        assert dets[0].score == pytest.approx(0.72)
        assert dets[0].bbox == pytest.approx((20.0, 5.0, 40.0, 25.0))
        assert_points_close(
            dets[0].landmarks,
            ((20.0, 5.0), (40.0, 5.0), (30.0, 12.5), (24.0, 21.0), (36.0, 21.0)),
        )

        rejected = decode_detections(
            raw,
            info,
            conf_threshold=0.75,
            nms_iou=0.45,
            max_detections=10,
            layout="yolov5-face-kpt16",
        )
        assert rejected == []

    def test_v5_keypoint_order_option(self) -> None:
        info = make_info()
        raw_order = ["left_eye", "right_eye", "nose", "left_mouth", "right_mouth"]
        raw_points = [(10, 20), (30, 40), (50, 60), (70, 80), (90, 100)]
        row = make_row_v5(70, 50, 40, 40, 0.9, 0.9, raw_points)
        dets = decode_detections(
            np.array([row]),
            info,
            conf_threshold=0.5,
            nms_iou=0.45,
            max_detections=10,
            layout="yolov5-face-kpt16",
            keypoint_order=raw_order,
        )
        expected = tuple(((x - 10) / 2.0, (y - 20) / 2.0) for x, y in raw_points)
        assert_points_close(dets[0].landmarks, expected)


# --------------------------------------------------------------------------- YoloFaceDetector


class TestYoloFaceDetector:
    def test_properties_and_default_input_name(self) -> None:
        model, _ = make_model([])
        detector = YoloFaceDetector(model, input_size=320, conf_threshold=0.25)
        assert detector.input_size == 320
        assert detector.providers == ("CPUExecutionProvider",)
        assert detector.model is model
        assert detector._input_name == "images"

    def test_explicit_input_name_overrides_metadata(self) -> None:
        model, _ = make_model([])
        detector = YoloFaceDetector(model, input_name="custom")
        assert detector._input_name == "custom"

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"input_size": 0},
            {"input_size": -1},
            {"conf_threshold": -0.1},
            {"conf_threshold": 1.1},
            {"nms_iou": -0.1},
            {"nms_iou": 1.1},
            {"max_detections": 0},
            {"layout": "unknown"},
            {"color": "BGR"},
        ],
    )
    def test_constructor_validation(self, kwargs: dict[str, Any]) -> None:
        model, _ = make_model([])
        with pytest.raises(ValueError):
            YoloFaceDetector(model, **kwargs)

    def test_constructor_invalid_keypoint_order(self) -> None:
        model, _ = make_model([])
        with pytest.raises(ModelInferenceError, match="关键点顺序非法"):
            YoloFaceDetector(model, keypoint_order=["left_eye", "right_eye"])

    def test_detect_feeds_blob_and_decodes(self) -> None:
        # 原图 64x64 在 64 输入下无缩放无填充：直接构造原始输出
        row = make_row_v8(32, 32, 20, 20, 0.9)
        model, session = make_model([np.array([[row]], dtype=np.float32)])
        detector = YoloFaceDetector(model, input_size=64, source="usb")
        image = np.zeros((64, 64, 3), dtype=np.uint8)

        dets = detector.detect(image)
        assert len(session.calls) == 1
        feeds = session.calls[0]
        assert set(feeds) == {"images"}
        blob = feeds["images"]
        assert blob.shape == (1, 3, 64, 64)
        assert blob.dtype == np.float32
        assert np.all(blob == 0.0)
        assert len(dets) == 1
        assert dets[0].bbox == pytest.approx((22.0, 22.0, 42.0, 42.0))
        assert dets[0].source == "usb"

    def test_detect_uses_output_index(self) -> None:
        row = make_row_v8(32, 32, 20, 20, 0.9)
        good = np.array([[row]], dtype=np.float32)
        junk = np.zeros((1, 5, 20), dtype=np.float32)
        model, _ = make_model([junk, good])
        detector = YoloFaceDetector(model, input_size=64, output_index=1)
        dets = detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))
        assert len(dets) == 1

    def test_detect_output_index_out_of_range(self) -> None:
        model, _ = make_model([np.zeros((1, 5, 20), dtype=np.float32)])
        detector = YoloFaceDetector(model, input_size=64, output_index=3)
        with pytest.raises(ModelInferenceError, match="输出数量不足"):
            detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))

    def test_detect_negative_output_index(self) -> None:
        model, _ = make_model([np.zeros((1, 5, 20), dtype=np.float32)])
        detector = YoloFaceDetector(model, input_size=64, output_index=-1)
        with pytest.raises(ModelInferenceError, match="输出数量不足"):
            detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))

    def test_detect_missing_input_name(self) -> None:
        model, _ = make_model([], input_names=())
        detector = YoloFaceDetector(model, input_size=64)
        with pytest.raises(ModelInferenceError, match="缺少输入名"):
            detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))

    def test_detect_invalid_image(self) -> None:
        model, _ = make_model([])
        detector = YoloFaceDetector(model, input_size=64)
        with pytest.raises(ModelInferenceError):
            detector.detect("not-an-image")
        with pytest.raises(ModelInferenceError):
            detector.detect(np.zeros((64, 64, 3), dtype=np.float32))

    def test_detect_wraps_inference_errors(self) -> None:
        model, _ = make_model([], error=RuntimeError("boom"))
        detector = YoloFaceDetector(model, input_size=64)
        with pytest.raises(ModelInferenceError, match="模型推理失败"):
            detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))

    def test_yolov5_layout_detector(self) -> None:
        row = make_row_v5(32, 32, 20, 20, 0.9, 0.9)
        model, _ = make_model([np.array([[row]], dtype=np.float32)])
        detector = YoloFaceDetector(
            model,
            input_size=64,
            layout="yolov5-face-kpt16",
            conf_threshold=0.5,
        )
        dets = detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))
        assert len(dets) == 1
        assert dets[0].score == pytest.approx(0.81)

    def test_warmup_runs_zero_input(self) -> None:
        model, session = make_model(
            [np.zeros((1, 1, 20), dtype=np.float32)]
        )
        detector = YoloFaceDetector(model, input_size=32)
        detector.warmup(repeats=2)
        assert len(session.calls) == 2
        blob = session.calls[0]["images"]
        assert blob.shape == (1, 3, 32, 32)
        assert blob.dtype == np.float32
        assert np.all(blob == 0.0)

    def test_warmup_zero_repeats_and_validation(self) -> None:
        model, session = make_model([])
        detector = YoloFaceDetector(model, input_size=32)
        detector.warmup(repeats=0)
        assert session.calls == []
        with pytest.raises(ValueError, match="repeats"):
            detector.warmup(repeats=-1)

    def test_warmup_missing_input_name(self) -> None:
        model, _ = make_model([], input_names=())
        detector = YoloFaceDetector(model, input_size=32)
        with pytest.raises(ModelInferenceError, match="缺少输入名"):
            detector.warmup()

    def test_landscape_image_end_to_end_mapping(self) -> None:
        # 640x480 → 640 输入：缩放 1.0，pad_top=80；输入 (320, 320) → 原图 (320, 240)
        kpts = [(200, 200), (440, 200), (320, 300), (240, 380), (400, 380)]
        row = make_row_v8(320, 320, 100, 100, 0.95, kpts)
        model, _ = make_model([np.array([[row]], dtype=np.float32)])
        detector = YoloFaceDetector(model, input_size=640)
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        dets = detector.detect(image)
        assert len(dets) == 1
        assert dets[0].bbox == pytest.approx((270.0, 190.0, 370.0, 290.0))
        assert_points_close(
            dets[0].landmarks,
            ((200.0, 120.0), (440.0, 120.0), (320.0, 220.0), (240.0, 300.0), (400.0, 300.0)),
        )

    def test_cv2_interpolation_does_not_break_output(self) -> None:
        # 确认预处理不修改输入图像
        image = np.full((480, 640, 3), 21, dtype=np.uint8)
        snapshot = image.copy()
        model, _ = make_model([np.zeros((1, 0, 20), dtype=np.float32)])
        detector = YoloFaceDetector(model, input_size=640)
        assert detector.detect(image) == []
        assert np.array_equal(image, snapshot)
