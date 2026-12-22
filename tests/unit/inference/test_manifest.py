"""模型清单读取与校验（manifest schema / 文件校验 / 运行时校验）单元测试。"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from face_access.infrastructure.vision.errors import ModelManifestError
from face_access.infrastructure.vision.model_manifest import (
    read_manifest,
    verify_manifest,
)

DETECTOR_BYTES = b"DETECTOR-WEIGHTS-V1"
EMBEDDER_BYTES = b"EMBEDDER-WEIGHTS-V1"
CPU = "CPUExecutionProvider"


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def valid_manifest_data(
    *,
    detector_bytes: bytes = DETECTOR_BYTES,
    embedder_bytes: bytes = EMBEDDER_BYTES,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "models": {
            "detector": {
                "id": "yolov8-face-kpt20",
                "file": "detector.onnx",
                "sha256": sha256_hex(detector_bytes),
                "size_bytes": len(detector_bytes),
                "input": {
                    "name": "images",
                    "shape": [1, 3, 640, 640],
                    "layout": "NCHW",
                    "color": "RGB",
                    "scale": "0-1",
                    "letterbox_pad_value": 114,
                },
                "output": {
                    "name": "output0",
                    "shape": [1, 8400, 20],
                    "layout": "yolov8-face-kpt20",
                    "keypoint_order": [
                        "left_eye",
                        "right_eye",
                        "nose",
                        "left_mouth",
                        "right_mouth",
                    ],
                },
            },
            "embedder": {
                "id": "arcface-r50",
                "file": "embedder.onnx",
                "sha256": sha256_hex(embedder_bytes),
                "size_bytes": len(embedder_bytes),
                "input": {
                    "name": "input",
                    "shape": [1, 3, 112, 112],
                    "layout": "NCHW",
                    "color": "RGB",
                    "normalize": "minus127.5_div127.5",
                },
                "output": {
                    "name": "output",
                    "shape": [1, 512],
                    "embedding_dim": 512,
                    "l2_normalized": False,
                },
                "preprocess_ref": "arcface-112",
            },
        },
    }


def write_manifest(directory: Path, data: Any, *, name: str = "manifest.json") -> Path:
    path = directory / name
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "models"
    directory.mkdir()
    (directory / "detector.onnx").write_bytes(DETECTOR_BYTES)
    (directory / "embedder.onnx").write_bytes(EMBEDDER_BYTES)
    return directory


@pytest.fixture
def manifest_path(models_dir: Path) -> Path:
    return write_manifest(models_dir, valid_manifest_data())


# --------------------------------------------------------------------------- read_manifest


class TestReadManifest:
    def test_reads_valid_manifest(self, manifest_path: Path, models_dir: Path) -> None:
        manifest = read_manifest(manifest_path)
        assert manifest.schema_version == 1
        assert manifest.manifest_path == manifest_path
        assert manifest.models_dir == models_dir

        det = manifest.detector
        assert det.id == "yolov8-face-kpt20"
        assert det.file == "detector.onnx"
        assert det.sha256 == sha256_hex(DETECTOR_BYTES)
        assert det.size_bytes == len(DETECTOR_BYTES)
        assert det.input.name == "images"
        assert det.input.shape == (1, 3, 640, 640)
        assert det.input.letterbox_pad_value == 114
        assert det.output.name == "output0"
        assert det.output.shape == (1, 8400, 20)
        assert det.output.layout == "yolov8-face-kpt20"
        assert det.output.keypoint_order == (
            "left_eye",
            "right_eye",
            "nose",
            "left_mouth",
            "right_mouth",
        )
        assert det.source_url == ""
        assert det.license_note == ""

        emb = manifest.embedder
        assert emb.id == "arcface-r50"
        assert emb.input.shape == (1, 3, 112, 112)
        assert emb.input.normalize == "minus127.5_div127.5"
        assert emb.output.shape == (1, 512)
        assert emb.output.embedding_dim == 512
        assert emb.output.l2_normalized is False
        assert emb.preprocess_ref == "arcface-112"
        assert manifest.embedder_version == f"arcface-r50:{sha256_hex(EMBEDDER_BYTES)[:12]}"
        assert manifest.detector_model_path == models_dir / "detector.onnx"
        assert manifest.embedder_model_path == models_dir / "embedder.onnx"

    def test_missing_file_mentions_example(
        self, tmp_path: Path, models_dir: Path
    ) -> None:
        with pytest.raises(ModelManifestError) as exc_info:
            read_manifest(models_dir / "nope.json")
        assert "models/manifest.example.json" in str(exc_info.value)

    def test_directory_path_rejected(self, models_dir: Path) -> None:
        with pytest.raises(ModelManifestError, match="不是文件"):
            read_manifest(models_dir)

    def test_bad_json_reports_line_and_column(self, models_dir: Path) -> None:
        path = write_manifest(models_dir, '{\n  "schema_version": ,\n}')
        with pytest.raises(ModelManifestError) as exc_info:
            read_manifest(path)
        text = str(exc_info.value)
        assert "第 2 行" in text
        assert "列" in text

    def test_non_utf8_rejected(self, models_dir: Path) -> None:
        path = models_dir / "bad.json"
        path.write_bytes(b"\xff\xfe\x00\x00")
        with pytest.raises(ModelManifestError, match="UTF-8"):
            read_manifest(path)

    def test_root_must_be_object(self, models_dir: Path) -> None:
        path = write_manifest(models_dir, [1, 2, 3])
        with pytest.raises(ModelManifestError, match="根节点"):
            read_manifest(path)

    @pytest.mark.parametrize("version", [2, 0, True, "1", None])
    def test_schema_version_invalid(self, models_dir: Path, version: Any) -> None:
        data = valid_manifest_data()
        data["schema_version"] = version
        path = write_manifest(models_dir, data)
        with pytest.raises(ModelManifestError, match="schema_version"):
            read_manifest(path)

    def test_models_section_required(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        del data["models"]
        with pytest.raises(ModelManifestError, match="字段 models 无效"):
            read_manifest(write_manifest(models_dir, data))

    def test_detector_and_embedder_required(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        del data["models"]["detector"]
        with pytest.raises(ModelManifestError, match="缺少 detector"):
            read_manifest(write_manifest(models_dir, data))

        data = valid_manifest_data()
        del data["models"]["embedder"]
        with pytest.raises(ModelManifestError, match="缺少 embedder"):
            read_manifest(write_manifest(models_dir, data))

    def test_source_and_license_optional_fields(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["source_url"] = "https://example.invalid/det"
        data["models"]["detector"]["license_note"] = "MIT"
        manifest = read_manifest(write_manifest(models_dir, data))
        assert manifest.detector.source_url == "https://example.invalid/det"
        assert manifest.detector.license_note == "MIT"

    @pytest.mark.parametrize(
        "file_name",
        ["../x.onnx", "/abs/x.onnx", "C:/x.onnx", "dir\\x.onnx", "./x.onnx", "", "  ", 123],
    )
    def test_model_file_name_rejected(self, models_dir: Path, file_name: Any) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["file"] = file_name
        with pytest.raises(ModelManifestError, match="models.detector.file"):
            read_manifest(write_manifest(models_dir, data))

    def test_model_file_name_normalizes_posix(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["file"] = "sub/detector.onnx"
        manifest = read_manifest(write_manifest(models_dir, data))
        assert manifest.detector.file == "sub/detector.onnx"

    @pytest.mark.parametrize(
        "sha",
        ["abc", "A" * 64, "<fill-sha256>", "g" * 64, "0" * 63, 123],
    )
    def test_sha256_rejected(self, models_dir: Path, sha: Any) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["sha256"] = sha
        with pytest.raises(ModelManifestError, match="models.detector.sha256"):
            read_manifest(write_manifest(models_dir, data))

    @pytest.mark.parametrize("size", [0, -1, True, "12", None])
    def test_size_bytes_rejected(self, models_dir: Path, size: Any) -> None:
        data = valid_manifest_data()
        data["models"]["embedder"]["size_bytes"] = size
        with pytest.raises(ModelManifestError, match="models.embedder.size_bytes"):
            read_manifest(write_manifest(models_dir, data))

    def test_required_string_fields_rejected(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["id"] = "   "
        with pytest.raises(ModelManifestError, match="models.detector"):
            read_manifest(write_manifest(models_dir, data))

        data = valid_manifest_data()
        del data["models"]["detector"]["input"]["name"]
        with pytest.raises(ModelManifestError, match="models.detector.input"):
            read_manifest(write_manifest(models_dir, data))

    @pytest.mark.parametrize(
        "shape",
        [[2, 3, 640, 640], [1, 3, 640, 480], [1, 4, 640, 640], [1, 3, 640], "640"],
    )
    def test_detector_input_shape_rejected(self, models_dir: Path, shape: Any) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["input"]["shape"] = shape
        with pytest.raises(ModelManifestError, match="models.detector.input.shape"):
            read_manifest(write_manifest(models_dir, data))

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("layout", "NHWC"),
            ("color", "BGR"),
            ("scale", "0-255"),
            ("letterbox_pad_value", 256),
            ("letterbox_pad_value", -1),
            ("letterbox_pad_value", True),
        ],
    )
    def test_detector_input_fields_rejected(
        self, models_dir: Path, key: str, value: Any
    ) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["input"][key] = value
        with pytest.raises(ModelManifestError, match="models.detector.input"):
            read_manifest(write_manifest(models_dir, data))

    def test_detector_input_pad_value_default(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        del data["models"]["detector"]["input"]["letterbox_pad_value"]
        manifest = read_manifest(write_manifest(models_dir, data))
        assert manifest.detector.input.letterbox_pad_value == 114

    def test_detector_output_batch_must_be_one(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["output"]["shape"] = [2, 8400, 20]
        with pytest.raises(ModelManifestError, match="batch 维必须为 1"):
            read_manifest(write_manifest(models_dir, data))

    def test_detector_output_unknown_layout(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["output"]["layout"] = "unknown-layout"
        with pytest.raises(ModelManifestError) as exc_info:
            read_manifest(write_manifest(models_dir, data))
        assert "不支持的布局" in str(exc_info.value)
        assert "yolov8-face-kpt20" in str(exc_info.value)

    def test_detector_output_channel_mismatch(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["output"]["shape"] = [1, 8400, 16]
        with pytest.raises(ModelManifestError, match="需要 20 个通道"):
            read_manifest(write_manifest(models_dir, data))

    def test_detector_output_channels_first_layout(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["output"]["shape"] = [1, 20, 8400]
        data["models"]["detector"]["output"]["layout"] = "yolov8-face-kpt20"
        manifest = read_manifest(write_manifest(models_dir, data))
        assert manifest.detector.output.shape == (1, 20, 8400)

    def test_yolov5_layout_channels(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["output"]["layout"] = "yolov5-face-kpt16"
        data["models"]["detector"]["output"]["shape"] = [1, 8400, 16]
        manifest = read_manifest(write_manifest(models_dir, data))
        assert manifest.detector.output.layout == "yolov5-face-kpt16"

    @pytest.mark.parametrize(
        "order",
        [
            None,
            ["left_eye", "right_eye", "nose", "left_mouth"],
            ["left_eye", "right_eye", "nose", "left_mouth", "left_mouth"],
            ["a", "b", "c", "d", "e"],
            "left_eye,right_eye,nose,left_mouth,right_mouth",
        ],
    )
    def test_keypoint_order_rejected(self, models_dir: Path, order: Any) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["output"]["keypoint_order"] = order
        with pytest.raises(ModelManifestError, match="keypoint_order"):
            read_manifest(write_manifest(models_dir, data))

    @pytest.mark.parametrize(
        "shape", [[1, 3, 224, 224], [2, 3, 112, 112], [1, 3, 112, 96], [1, 3, 112]]
    )
    def test_embedder_input_shape_rejected(self, models_dir: Path, shape: Any) -> None:
        data = valid_manifest_data()
        data["models"]["embedder"]["input"]["shape"] = shape
        with pytest.raises(ModelManifestError, match="models.embedder.input.shape"):
            read_manifest(write_manifest(models_dir, data))

    @pytest.mark.parametrize(
        ("key", "value", "field"),
        [
            ("layout", "NHWC", "layout"),
            ("color", "BGR", "color"),
            ("normalize", "imagenet", "normalize"),
        ],
    )
    def test_embedder_input_fields_rejected(
        self, models_dir: Path, key: str, value: Any, field: str
    ) -> None:
        data = valid_manifest_data()
        data["models"]["embedder"]["input"][key] = value
        with pytest.raises(ModelManifestError, match=f"models.embedder.input.{field}"):
            read_manifest(write_manifest(models_dir, data))

    def test_embedder_output_shape_and_dim_mismatch(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["embedder"]["output"]["embedding_dim"] = 256
        with pytest.raises(ModelManifestError, match="embedding_dim"):
            read_manifest(write_manifest(models_dir, data))

    def test_embedder_output_batch_validation(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["embedder"]["output"]["shape"] = [2, 512]
        with pytest.raises(ModelManifestError, match="batch 维必须为 1"):
            read_manifest(write_manifest(models_dir, data))

    def test_embedder_l2_normalized_must_be_bool(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["embedder"]["output"]["l2_normalized"] = "yes"
        with pytest.raises(ModelManifestError, match="l2_normalized"):
            read_manifest(write_manifest(models_dir, data))

    def test_embedder_preprocess_ref_unsupported(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["embedder"]["preprocess_ref"] = "arcface-128"
        with pytest.raises(ModelManifestError, match="preprocess_ref"):
            read_manifest(write_manifest(models_dir, data))


# --------------------------------------------------------------------------- verify_manifest


class FakeRuntimeSession:
    def __init__(
        self,
        input_name: str,
        input_shape: list[Any],
        output_name: str,
        output_shape: list[Any],
        *,
        run_result: Any = None,
        run_error: BaseException | None = None,
        inputs: list[Any] | None = None,
        outputs: list[Any] | None = None,
    ) -> None:
        self._input_name = input_name
        self._input_shape = input_shape
        self._output_name = output_name
        self._output_shape = output_shape
        self._run_result = run_result
        self._run_error = run_error
        self._inputs = inputs
        self._outputs = outputs
        self.run_calls: list[dict[str, Any]] = []

    def get_inputs(self) -> list[Any]:
        if self._inputs is not None:
            return self._inputs
        return [_Node(self._input_name, self._input_shape)]

    def get_outputs(self) -> list[Any]:
        if self._outputs is not None:
            return self._outputs
        return [_Node(self._output_name, self._output_shape)]

    def run(self, output_names: Any, feeds: dict[str, Any]) -> Any:
        self.run_calls.append(dict(feeds))
        if self._run_error is not None:
            raise self._run_error
        if self._run_result is not None:
            return self._run_result
        return [np.zeros((1, 3, 640, 640), dtype=np.float32)]


class _Node:
    def __init__(self, name: str, shape: list[Any]) -> None:
        self.name = name
        self.shape = shape


def detector_session(**overrides: Any) -> FakeRuntimeSession:
    params: dict[str, Any] = {
        "input_name": "images",
        "input_shape": [1, 3, 640, 640],
        "output_name": "output0",
        "output_shape": [1, 8400, 20],
        "run_result": [np.zeros((1, 8400, 20), dtype=np.float32)],
    }
    params.update(overrides)
    return FakeRuntimeSession(**params)


def embedder_session(**overrides: Any) -> FakeRuntimeSession:
    params: dict[str, Any] = {
        "input_name": "input",
        "input_shape": [1, 3, 112, 112],
        "output_name": "output",
        "output_shape": [1, 512],
        "run_result": [np.zeros((1, 512), dtype=np.float32)],
    }
    params.update(overrides)
    return FakeRuntimeSession(**params)


class TestVerifyManifestFiles:
    def test_valid_manifest_passes(self, manifest_path: Path, models_dir: Path) -> None:
        manifest = verify_manifest(
            manifest_path,
            expected_detector_input_size=640,
            expected_embedder_input_size=112,
            available_providers_fn=lambda: [CPU],
        )
        assert manifest.detector_model_path == models_dir / "detector.onnx"
        assert manifest.models_dir == models_dir

    def test_valid_manifest_logs_event(
        self, manifest_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO):
            verify_manifest(manifest_path)
        records = [
            r for r in caplog.records if getattr(r, "event", None) == "manifest_verified"
        ]
        assert len(records) == 1
        record = records[0]
        assert record.levelno == logging.INFO
        assert record.runtime_verified is False  # type: ignore[attr-defined]
        assert record.embedder_version.startswith("arcface-r50:")  # type: ignore[attr-defined]
        assert record.detector_id == "yolov8-face-kpt20"  # type: ignore[attr-defined]

    def test_models_dir_override(self, manifest_path: Path, tmp_path: Path) -> None:
        other = tmp_path / "other-models"
        other.mkdir()
        (other / "detector.onnx").write_bytes(DETECTOR_BYTES)
        (other / "embedder.onnx").write_bytes(EMBEDDER_BYTES)
        manifest = verify_manifest(manifest_path, models_dir=other)
        assert manifest.models_dir == other
        assert manifest.detector_model_path == other / "detector.onnx"

    def test_missing_model_files(self, tmp_path: Path, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["file"] = "missing-det.onnx"
        data["models"]["embedder"]["file"] = "missing-emb.onnx"
        path = write_manifest(models_dir, data)
        with pytest.raises(ModelManifestError) as exc_info:
            verify_manifest(path)
        text = str(exc_info.value)
        assert text.startswith("模型清单校验失败：\n- ")
        assert "detector 模型文件不存在" in text
        assert "embedder 模型文件不存在" in text

    def test_size_mismatch(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["size_bytes"] = len(DETECTOR_BYTES) + 1
        path = write_manifest(models_dir, data)
        with pytest.raises(ModelManifestError, match="detector 模型文件大小不一致"):
            verify_manifest(path)

    def test_sha_mismatch(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["embedder"]["sha256"] = "0" * 64
        path = write_manifest(models_dir, data)
        with pytest.raises(ModelManifestError, match="embedder 模型文件 sha256 不一致"):
            verify_manifest(path)

    def test_expected_input_sizes_mismatch_aggregated(
        self, manifest_path: Path
    ) -> None:
        with pytest.raises(ModelManifestError) as exc_info:
            verify_manifest(
                manifest_path,
                expected_detector_input_size=320,
                expected_embedder_input_size=224,
            )
        text = str(exc_info.value)
        assert "detector 输入尺寸不一致" in text
        assert "embedder 输入尺寸不一致" in text

    def test_model_path_not_regular_file(self, models_dir: Path) -> None:
        data = valid_manifest_data()
        data["models"]["detector"]["file"] = "subdir"
        sub = models_dir / "subdir"
        sub.mkdir()
        with pytest.raises(ModelManifestError, match="不是普通文件"):
            verify_manifest(write_manifest(models_dir, data))


class TestVerifyManifestRuntime:
    def test_runtime_verify_success(
        self, manifest_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        det = detector_session()
        emb = embedder_session()
        calls: list[str] = []

        def factory(
            path: str, sess_options: Any, providers: Any, options: Any
        ) -> FakeRuntimeSession:
            calls.append(Path(path).name)
            return det if path.endswith("detector.onnx") else emb

        with caplog.at_level(logging.INFO):
            verify_manifest(
                manifest_path,
                verify_runtime=True,
                session_factory=factory,
                available_providers_fn=lambda: [CPU],
            )
        assert calls == ["detector.onnx", "embedder.onnx"]
        assert len(det.run_calls) == 1
        assert set(det.run_calls[0]) == {"images"}
        assert det.run_calls[0]["images"].shape == (1, 3, 640, 640)
        assert len(emb.run_calls) == 1
        assert emb.run_calls[0]["input"].shape == (1, 3, 112, 112)
        records = [
            r for r in caplog.records if getattr(r, "event", None) == "manifest_verified"
        ]
        assert len(records) == 1
        assert records[0].runtime_verified is True  # type: ignore[attr-defined]

    def _verify_runtime(
        self, manifest_path: Path, det_session: FakeRuntimeSession, emb_session: Any = None
    ) -> None:
        emb = emb_session if emb_session is not None else embedder_session()

        def factory(path: str, *args: Any) -> Any:
            return det_session if path.endswith("detector.onnx") else emb

        verify_manifest(
            manifest_path,
            verify_runtime=True,
            session_factory=factory,
            available_providers_fn=lambda: [CPU],
        )

    def test_runtime_input_name_mismatch(self, manifest_path: Path) -> None:
        with pytest.raises(ModelManifestError) as exc_info:
            self._verify_runtime(manifest_path, detector_session(input_name="other"))
        text = str(exc_info.value)
        assert text.startswith("模型运行时校验失败：\n- ")
        assert "detector 输入名不一致" in text

    def test_runtime_input_shape_mismatch(self, manifest_path: Path) -> None:
        session = detector_session(input_shape=[1, 3, 320, 320])
        with pytest.raises(ModelManifestError, match="detector 输入形状不一致"):
            self._verify_runtime(manifest_path, session)

    def test_runtime_output_name_mismatch(self, manifest_path: Path) -> None:
        session = detector_session(output_name="other")
        with pytest.raises(ModelManifestError, match="detector 输出名不一致"):
            self._verify_runtime(manifest_path, session)

    def test_runtime_output_shape_mismatch(self, manifest_path: Path) -> None:
        session = detector_session(output_shape=[1, 8400, 16])
        with pytest.raises(ModelManifestError, match="detector 输出形状不一致"):
            self._verify_runtime(manifest_path, session)

    def test_runtime_actual_output_shape_mismatch(self, manifest_path: Path) -> None:
        session = detector_session(
            run_result=[np.zeros((1, 100, 20), dtype=np.float32)]
        )
        with pytest.raises(ModelManifestError, match="detector 输出维度与 manifest 不一致"):
            self._verify_runtime(manifest_path, session)

    def test_runtime_output_count_too_small(self, manifest_path: Path) -> None:
        session = detector_session(run_result=[])
        with pytest.raises(ModelManifestError, match="detector 试跑输出数量不足"):
            self._verify_runtime(manifest_path, session)

    def test_runtime_run_failure(self, manifest_path: Path) -> None:
        session = detector_session(run_error=RuntimeError("bad input"))
        with pytest.raises(ModelManifestError, match="detector 零输入试跑失败"):
            self._verify_runtime(manifest_path, session)

    def test_runtime_session_creation_failure_aggregates_both(
        self, manifest_path: Path
    ) -> None:
        def factory(*args: Any) -> Any:
            raise RuntimeError("cannot create")

        with pytest.raises(ModelManifestError) as exc_info:
            verify_manifest(
                manifest_path,
                verify_runtime=True,
                session_factory=factory,
                available_providers_fn=lambda: [CPU],
            )
        text = str(exc_info.value)
        assert "detector 无法创建 ONNX Runtime 会话" in text
        assert "embedder 无法创建 ONNX Runtime 会话" in text

    def test_runtime_missing_io_metadata(self, manifest_path: Path) -> None:
        session = detector_session(inputs=[], outputs=[])
        with pytest.raises(ModelManifestError) as exc_info:
            self._verify_runtime(manifest_path, session)
        text = str(exc_info.value)
        assert "detector 会话未暴露输入元数据" in text
        assert "detector 会话未暴露输出元数据" in text

    def test_runtime_embedder_checked_independently(self, manifest_path: Path) -> None:
        bad_emb = embedder_session(output_shape=[1, 256])
        with pytest.raises(ModelManifestError, match="embedder 输出形状不一致"):
            self._verify_runtime(manifest_path, detector_session(), bad_emb)
