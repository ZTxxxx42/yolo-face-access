"""ArcFace 特征提取器（预处理 / L2 归一化 / 推理封装）单元测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from face_access.infrastructure.vision.arcface_embedder import (
    ArcFaceEmbedder,
    l2_normalize,
    preprocess_arcface,
)
from face_access.infrastructure.vision.errors import (
    EmbeddingError,
    ModelInferenceError,
)
from face_access.infrastructure.vision.onnx_session import OnnxModel


class RecordingSession:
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
    input_names: tuple[str, ...] = ("input",),
    error: BaseException | None = None,
) -> tuple[OnnxModel, RecordingSession]:
    session = RecordingSession(outputs, error=error)
    model = OnnxModel(
        session,
        providers=("CPUExecutionProvider",),
        model_path=Path("models/embedder.onnx"),
        input_names=input_names,
        output_names=("output",),
        input_shapes=((1, 3, 112, 112),),
        output_shapes=((1, 512),),
    )
    return model, session


def make_embedder(model: OnnxModel, **kwargs: Any) -> ArcFaceEmbedder:
    params: dict[str, Any] = {"version": "arcface-r50:0123456789ab", "dim": 4}
    params.update(kwargs)
    return ArcFaceEmbedder(model, **params)


def aligned_face(value: int = 0) -> np.ndarray:
    return np.full((112, 112, 3), value, dtype=np.uint8)


# --------------------------------------------------------------------------- preprocess_arcface


class TestPreprocessArcface:
    def test_output_layout_and_rgb_normalization(self) -> None:
        face = np.full((112, 112, 3), (10, 20, 30), dtype=np.uint8)  # BGR
        blob = preprocess_arcface(face)
        assert blob.shape == (1, 3, 112, 112)
        assert blob.dtype == np.float32
        assert blob.flags["C_CONTIGUOUS"]
        assert blob[0, 0, 0, 0] == pytest.approx((30 - 127.5) / 127.5)
        assert blob[0, 1, 0, 0] == pytest.approx((20 - 127.5) / 127.5)
        assert blob[0, 2, 0, 0] == pytest.approx((10 - 127.5) / 127.5)

    def test_mid_gray_maps_near_zero(self) -> None:
        face = np.full((112, 112, 3), 127, dtype=np.uint8)
        blob = preprocess_arcface(face)
        assert blob[0, 0, 0, 0] == pytest.approx((127 - 127.5) / 127.5, abs=1e-6)

    def test_custom_input_size(self) -> None:
        face = np.zeros((32, 32, 3), dtype=np.uint8)
        blob = preprocess_arcface(face, 32)
        assert blob.shape == (1, 3, 32, 32)
        assert blob[0, 0, 0, 0] == pytest.approx(-1.0)

    def test_validation(self) -> None:
        face = np.zeros((112, 112, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="input_size"):
            preprocess_arcface(face, 0)
        with pytest.raises(ValueError, match="RGB"):
            preprocess_arcface(face, color="BGR")
        with pytest.raises(ValueError, match="归一化"):
            preprocess_arcface(face, normalize="imagenet")
        with pytest.raises(ValueError, match="ndarray"):
            preprocess_arcface("not-an-array")
        with pytest.raises(ValueError, match="uint8"):
            preprocess_arcface(face.astype(np.float32))
        with pytest.raises(ValueError, match="形状"):
            preprocess_arcface(np.zeros((112, 112), dtype=np.uint8))
        with pytest.raises(ValueError, match="形状"):
            preprocess_arcface(np.zeros((112, 112, 4), dtype=np.uint8))
        with pytest.raises(ValueError, match="形状"):
            preprocess_arcface(np.zeros((64, 64, 3), dtype=np.uint8))


# --------------------------------------------------------------------------- l2_normalize


class TestL2Normalize:
    def test_normalizes_vector(self) -> None:
        result = l2_normalize([3.0, 4.0])
        assert result.dtype == np.float32
        assert result.shape == (2,)
        np.testing.assert_allclose(result, [0.6, 0.8], atol=1e-6)
        assert float(np.linalg.norm(result)) == pytest.approx(1.0, abs=1e-6)

    def test_accepts_numpy_input(self) -> None:
        result = l2_normalize(np.array([[0.0, 0.0, 1.0]], dtype=np.float64).reshape(3))
        assert result.dtype == np.float32
        np.testing.assert_allclose(result, [0.0, 0.0, 1.0])

    @pytest.mark.parametrize(
        "vector",
        [
            [],
            [[1.0, 0.0], [0.0, 1.0]],
            [float("nan"), 1.0],
            [float("inf"), 1.0],
            [0.0, 0.0, 0.0],
            [1e-20, 0.0],
        ],
    )
    def test_invalid_vectors(self, vector: Any) -> None:
        with pytest.raises(EmbeddingError):
            l2_normalize(vector)


# --------------------------------------------------------------------------- ArcFaceEmbedder


class TestArcFaceEmbedder:
    def test_properties(self) -> None:
        model, _ = make_model([])
        embedder = make_embedder(model, version="  arcface-r50:abc  ", l2_normalized=True)
        assert embedder.version == "arcface-r50:abc"
        assert embedder.dim == 4
        assert embedder.input_size == 112
        assert embedder.providers == ("CPUExecutionProvider",)
        assert embedder.l2_normalized is True
        assert embedder.model is model

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"version": ""},
            {"version": "   "},
            {"version": 123},
            {"dim": 0},
            {"dim": -1},
            {"dim": True},
            {"dim": 1.5},
            {"dim": "4"},
            {"input_size": 0},
            {"color": "BGR"},
            {"normalize": "imagenet"},
        ],
    )
    def test_constructor_validation(self, kwargs: dict[str, Any]) -> None:
        model, _ = make_model([])
        with pytest.raises(ValueError):
            make_embedder(model, **kwargs)

    def test_embed_returns_unit_vector(self) -> None:
        model, session = make_model([np.array([[3.0, 4.0, 0.0, 0.0]], dtype=np.float32)])
        embedder = make_embedder(model)
        face = aligned_face(255)
        vector = embedder.embed(face)
        assert vector.shape == (4,)
        assert vector.dtype == np.float32
        np.testing.assert_allclose(vector, [0.6, 0.8, 0.0, 0.0], atol=1e-6)

        assert len(session.calls) == 1
        feeds = session.calls[0]
        assert set(feeds) == {"input"}
        blob = feeds["input"]
        assert blob.shape == (1, 3, 112, 112)
        assert blob.dtype == np.float32
        np.testing.assert_allclose(blob, 1.0, atol=1e-6)

    def test_embed_accepts_1d_output(self) -> None:
        model, _ = make_model([np.array([0.0, 5.0, 0.0, 0.0], dtype=np.float32)])
        embedder = make_embedder(model)
        vector = embedder.embed(aligned_face())
        np.testing.assert_allclose(vector, [0.0, 1.0, 0.0, 0.0], atol=1e-6)

    def test_embed_uses_output_index(self) -> None:
        junk = np.zeros((1, 4), dtype=np.float32)
        good = np.array([[0.0, 0.0, 0.0, 2.0]], dtype=np.float32)
        model, _ = make_model([junk, good])
        embedder = make_embedder(model, output_index=1)
        vector = embedder.embed(aligned_face())
        np.testing.assert_allclose(vector, [0.0, 0.0, 0.0, 1.0], atol=1e-6)

    def test_embed_output_index_out_of_range(self) -> None:
        model, _ = make_model([np.zeros((1, 4), dtype=np.float32)])
        embedder = make_embedder(model, output_index=2)
        with pytest.raises(EmbeddingError, match="输出数量不足"):
            embedder.embed(aligned_face())
        embedder_negative = make_embedder(model, output_index=-1)
        with pytest.raises(EmbeddingError, match="输出数量不足"):
            embedder_negative.embed(aligned_face())

    def test_embed_dimension_mismatch(self) -> None:
        model, _ = make_model([np.zeros((1, 5), dtype=np.float32)])
        embedder = make_embedder(model, dim=4)
        with pytest.raises(EmbeddingError, match="维度与 manifest 不一致"):
            embedder.embed(aligned_face())

    def test_embed_nan_output_rejected(self) -> None:
        model, _ = make_model(
            [np.array([[float("nan"), 1.0, 0.0, 0.0]], dtype=np.float32)]
        )
        embedder = make_embedder(model)
        with pytest.raises(EmbeddingError, match="NaN"):
            embedder.embed(aligned_face())

    def test_embed_zero_output_rejected(self) -> None:
        model, _ = make_model([np.zeros((1, 4), dtype=np.float32)])
        embedder = make_embedder(model)
        with pytest.raises(EmbeddingError, match="模长过小"):
            embedder.embed(aligned_face())

    def test_embed_missing_input_name(self) -> None:
        model, _ = make_model([], input_names=())
        embedder = make_embedder(model)
        with pytest.raises(EmbeddingError, match="缺少输入名"):
            embedder.embed(aligned_face())

    def test_explicit_input_name(self) -> None:
        model, session = make_model([np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)])
        embedder = make_embedder(model, input_name="custom")
        embedder.embed(aligned_face())
        assert set(session.calls[0]) == {"custom"}

    def test_embed_invalid_input_raises_value_error(self) -> None:
        model, _ = make_model([])
        embedder = make_embedder(model)
        with pytest.raises(ValueError, match="形状"):
            embedder.embed(np.zeros((64, 64, 3), dtype=np.uint8))
        with pytest.raises(ValueError, match="uint8"):
            embedder.embed(np.zeros((112, 112, 3), dtype=np.float32))

    def test_embed_inference_error_propagates(self) -> None:
        model, _ = make_model([], error=RuntimeError("onnx boom"))
        embedder = make_embedder(model)
        with pytest.raises(ModelInferenceError, match="模型推理失败"):
            embedder.embed(aligned_face())

    def test_warmup_runs_zero_input(self) -> None:
        model, session = make_model([np.zeros((1, 4), dtype=np.float32)])
        embedder = make_embedder(model, input_size=112)
        embedder.warmup(repeats=2)
        assert len(session.calls) == 2
        blob = session.calls[0]["input"]
        assert blob.shape == (1, 3, 112, 112)
        assert blob.dtype == np.float32
        assert np.all(blob == 0.0)

    def test_warmup_zero_and_negative(self) -> None:
        model, session = make_model([])
        embedder = make_embedder(model)
        embedder.warmup(repeats=0)
        assert session.calls == []
        with pytest.raises(ValueError, match="repeats"):
            embedder.warmup(repeats=-1)

    def test_warmup_missing_input_name(self) -> None:
        model, _ = make_model([], input_names=())
        embedder = make_embedder(model)
        with pytest.raises(EmbeddingError, match="缺少输入名"):
            embedder.warmup()
