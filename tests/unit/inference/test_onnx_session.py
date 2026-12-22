"""ONNX Runtime 会话创建、EP 选择与 OnnxModel 包装的单元测试。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from face_access.infrastructure.vision.errors import ModelInferenceError, ModelLoadError
from face_access.infrastructure.vision.onnx_session import (
    DEFAULT_PROVIDER_PRIORITY,
    OnnxModel,
    ProviderSelection,
    create_onnx_session,
    resolve_providers,
)

CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"
TRT = "TensorrtExecutionProvider"


class _Node:
    def __init__(self, name: str, shape: list[Any]) -> None:
        self.name = name
        self.shape = shape


class FakeSession:
    def __init__(
        self,
        *,
        inputs: list[_Node] | None = None,
        outputs: list[_Node] | None = None,
        run_result: Any = None,
        run_error: BaseException | None = None,
        io_error: BaseException | None = None,
    ) -> None:
        self._inputs = inputs if inputs is not None else [_Node("images", [1, 3, 640, 640])]
        self._outputs = outputs if outputs is not None else [_Node("output0", [1, 8400, 20])]
        self._run_result = run_result if run_result is not None else [np.zeros((1, 1))]
        self._run_error = run_error
        self._io_error = io_error
        self.run_calls: list[tuple[Any, dict[str, Any]]] = []

    def get_inputs(self) -> list[_Node]:
        if self._io_error is not None:
            raise self._io_error
        return list(self._inputs)

    def get_outputs(self) -> list[_Node]:
        if self._io_error is not None:
            raise self._io_error
        return list(self._outputs)

    def run(self, output_names: Any, feeds: dict[str, Any]) -> Any:
        self.run_calls.append((output_names, dict(feeds)))
        if self._run_error is not None:
            raise self._run_error
        return self._run_result


@pytest.fixture
def model_file(tmp_path: Path) -> Path:
    path = tmp_path / "fake.onnx"
    path.write_bytes(b"not-a-real-onnx")
    return path


def _events(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [str(getattr(record, "event", "")) for record in caplog.records]


def _records_with_event(
    caplog: pytest.LogCaptureFixture, event: str
) -> list[logging.LogRecord]:
    return [record for record in caplog.records if getattr(record, "event", None) == event]


# --------------------------------------------------------------------------- resolve_providers


class TestResolveProviders:
    def test_default_priority_uses_available_order(self) -> None:
        selection = resolve_providers(None, [CUDA, CPU])
        assert selection == ProviderSelection(providers=(CUDA, CPU), dropped=(), cpu_fallback=False)
        assert selection.providers == DEFAULT_PROVIDER_PRIORITY

    def test_alias_and_case_insensitive(self) -> None:
        selection = resolve_providers(["cuda", "CPU"], [CUDA, CPU])
        assert selection.providers == (CUDA, CPU)
        assert selection.dropped == ()
        assert selection.cpu_fallback is False

    def test_deduplicates_aliases_and_canonical_names(self) -> None:
        selection = resolve_providers(
            ["cuda", CUDA, "CPUExecutionProvider", "cpu"], [CUDA, CPU]
        )
        assert selection.providers == (CUDA, CPU)

    def test_skips_non_string_and_blank_entries(self) -> None:
        selection = resolve_providers([None, "  ", 123, " cpu "], [CPU])  # type: ignore[list-item]
        assert selection.providers == (CPU,)
        assert selection.dropped == ()

    def test_dropped_unavailable_provider_logs_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING):
            selection = resolve_providers([TRT, CPU], [CPU])
        assert selection.providers == (CPU,)
        assert selection.dropped == (TRT,)
        assert selection.cpu_fallback is False
        records = _records_with_event(caplog, "model_provider_fallback")
        assert len(records) == 1
        record = records[0]
        assert record.levelno == logging.WARNING
        assert record.dropped_providers == [TRT]  # type: ignore[attr-defined]
        assert record.providers == [CPU]  # type: ignore[attr-defined]
        assert record.configured == [TRT, CPU]  # type: ignore[attr-defined]
        assert record.available == [CPU]  # type: ignore[attr-defined]

    def test_all_unavailable_falls_back_to_cpu(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING):
            selection = resolve_providers(["tensorrt", "openvino"], [CUDA, CPU])
        assert selection.providers == (CPU,)
        assert selection.dropped == ("tensorrt", "openvino")
        assert selection.cpu_fallback is True
        records = _records_with_event(caplog, "model_provider_fallback")
        assert len(records) == 1
        assert records[0].providers == [CPU]  # type: ignore[attr-defined]

    def test_all_unavailable_without_cpu_raises(self) -> None:
        with pytest.raises(ModelLoadError, match="没有 CPUExecutionProvider"):
            resolve_providers(["tensorrt"], [CUDA])

    def test_empty_available_raises(self) -> None:
        with pytest.raises(ModelLoadError, match="未返回任何可用的 ExecutionProvider"):
            resolve_providers(None, [])

    @pytest.mark.parametrize("priority", ["cpu", b"cpu"])
    def test_string_priority_rejected(self, priority: Any) -> None:
        with pytest.raises(ModelLoadError, match="providers_priority 必须是"):
            resolve_providers(priority, [CPU])

    def test_available_none_queries_onnxruntime(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from face_access.infrastructure.vision import onnx_session as module

        monkeypatch.setattr(module, "_default_available_providers", lambda: [CPU])
        selection = resolve_providers(None)
        assert selection.providers == (CPU,)
        assert selection.dropped == (CUDA,)


# --------------------------------------------------------------------------- create_onnx_session


class TestCreateOnnxSession:
    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"intra_op_threads": -1}, "intra_op_threads"),
            ({"intra_op_threads": True}, "intra_op_threads"),
            ({"inter_op_threads": -1}, "inter_op_threads"),
            ({"inter_op_threads": False}, "inter_op_threads"),
            ({"device_id": -1}, "device_id"),
            ({"device_id": True}, "device_id"),
        ],
    )
    def test_invalid_thread_and_device_args(
        self, model_file: Path, kwargs: dict[str, Any], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            create_onnx_session(model_file, available_providers_fn=lambda: [CPU], **kwargs)

    def test_missing_file_raises_model_load_error(self, tmp_path: Path) -> None:
        with pytest.raises(ModelLoadError, match="模型文件不存在"):
            create_onnx_session(tmp_path / "missing.onnx", available_providers_fn=lambda: [CPU])

    def test_creates_session_with_providers_and_options(self, model_file: Path) -> None:
        captured: dict[str, Any] = {}
        session = FakeSession()

        def factory(
            path: str,
            sess_options: Any,
            providers: tuple[str, ...],
            options: tuple[dict[str, Any], ...],
        ) -> Any:
            captured["path"] = path
            captured["sess_options"] = sess_options
            captured["providers"] = providers
            captured["options"] = options
            return session

        model = create_onnx_session(
            model_file,
            [CUDA, "cpu"],
            intra_op_threads=4,
            inter_op_threads=2,
            device_id=1,
            provider_options={CUDA: {"arena_extend_strategy": "kNextPowerOfTwo"}, CPU: {"k": "v"}},
            session_factory=factory,
            available_providers_fn=lambda: [CUDA, CPU],
            model_id="det",
            sha256_prefix="abc123",
        )

        assert captured["path"] == str(model_file)
        assert captured["sess_options"].intra_op_num_threads == 4
        assert captured["sess_options"].inter_op_num_threads == 2
        assert captured["providers"] == (CUDA, CPU)
        cuda_opts, cpu_opts = captured["options"]
        assert cuda_opts["device_id"] == 1
        assert cuda_opts["cudnn_conv_algo_search"] == "HEURISTIC"
        # 显式覆盖合并
        assert cuda_opts["arena_extend_strategy"] == "kNextPowerOfTwo"
        assert cpu_opts == {"k": "v"}

        assert model.session is session
        assert model.providers == (CUDA, CPU)
        assert model.dropped_providers == ()
        assert model.model_path == model_file
        assert model.input_names == ("images",)
        assert model.output_names == ("output0",)
        assert model.input_shapes == ((1, 3, 640, 640),)
        assert model.output_shapes == ((1, 8400, 20),)

    def test_non_cuda_provider_has_no_default_options(self, model_file: Path) -> None:
        captured: dict[str, Any] = {}

        def factory(
            path: str,
            sess_options: Any,
            providers: tuple[str, ...],
            options: tuple[dict[str, Any], ...],
        ) -> Any:
            captured["options"] = options
            return FakeSession()

        create_onnx_session(
            model_file,
            ["cpu"],
            device_id=3,
            session_factory=factory,
            available_providers_fn=lambda: [CPU],
        )
        assert captured["options"] == ({},)

    def test_model_loaded_event_logged(
        self, model_file: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO):
            create_onnx_session(
                model_file,
                ["cpu"],
                session_factory=lambda *args: FakeSession(),
                available_providers_fn=lambda: [CPU],
                model_id="embedder",
                sha256_prefix="deadbeef",
            )
        records = _records_with_event(caplog, "model_loaded")
        assert len(records) == 1
        record = records[0]
        assert record.levelno == logging.INFO
        assert record.model_id == "embedder"  # type: ignore[attr-defined]
        assert record.providers == [CPU]  # type: ignore[attr-defined]
        assert record.dropped_providers == []  # type: ignore[attr-defined]
        assert record.sha256_prefix == "deadbeef"  # type: ignore[attr-defined]

    def test_cuda_failure_falls_back_to_cpu(
        self, model_file: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        calls: list[tuple[str, ...]] = []

        def factory(
            path: str,
            sess_options: Any,
            providers: tuple[str, ...],
            options: tuple[dict[str, Any], ...],
        ) -> Any:
            calls.append(providers)
            if CUDA in providers:
                raise RuntimeError("CUDA driver missing")
            return FakeSession()

        with caplog.at_level(logging.INFO):
            model = create_onnx_session(
                model_file,
                ["cuda", "cpu"],
                session_factory=factory,
                available_providers_fn=lambda: [CUDA, CPU],
                model_id="det",
            )

        assert calls == [(CUDA, CPU), (CPU,)]
        assert model.providers == (CPU,)
        assert model.dropped_providers == (CUDA,)
        fallback = _records_with_event(caplog, "model_provider_fallback")
        assert len(fallback) == 1
        record = fallback[0]
        assert record.levelno == logging.WARNING
        assert record.failed_provider == CUDA  # type: ignore[attr-defined]
        assert record.remaining_providers == [CPU]  # type: ignore[attr-defined]
        assert record.model_id == "det"  # type: ignore[attr-defined]

    def test_all_providers_fail_raises(self, model_file: Path) -> None:
        def factory(*args: Any) -> Any:
            raise RuntimeError("ORT init failed")

        with pytest.raises(ModelLoadError, match="无法创建 ONNX Runtime 会话"):
            create_onnx_session(
                model_file,
                ["cuda", "cpu"],
                session_factory=factory,
                available_providers_fn=lambda: [CUDA, CPU],
            )

    def test_failure_detail_is_redacted(self, model_file: Path) -> None:
        def factory(*args: Any) -> Any:
            raise RuntimeError("bad rtsp://admin:secret123@10.0.0.1/live")

        with pytest.raises(ModelLoadError) as exc_info:
            create_onnx_session(
                model_file,
                ["cpu"],
                session_factory=factory,
                available_providers_fn=lambda: [CPU],
            )
        assert "secret123" not in str(exc_info.value)

    def test_session_metadata_failure_does_not_block(
        self, model_file: Path
    ) -> None:
        session = FakeSession(io_error=RuntimeError("metadata broken"))
        model = create_onnx_session(
            model_file,
            ["cpu"],
            session_factory=lambda *args: session,
            available_providers_fn=lambda: [CPU],
        )
        assert model.input_names == ()
        assert model.output_names == ()


# --------------------------------------------------------------------------- OnnxModel


class TestOnnxModelRun:
    def _model(self, session: Any, **kwargs: Any) -> OnnxModel:
        params: dict[str, Any] = {"providers": (CPU,), "model_path": Path("demo.onnx")}
        params.update(kwargs)
        return OnnxModel(session, **params)

    def test_run_returns_list_and_passes_feeds(self) -> None:
        arr = np.ones((2, 2), dtype=np.float32)
        session = FakeSession(run_result=arr)
        model = self._model(session)
        outputs = model.run({"images": arr})
        assert outputs == [arr]
        assert session.run_calls[0][0] is None
        assert session.run_calls[0][1]["images"] is arr

    def test_run_keeps_list_and_tuple_as_list(self) -> None:
        a, b = np.zeros(1), np.zeros(1)
        session = FakeSession(run_result=(a, b))
        model = self._model(session)
        assert model.run({}) == [a, b]
        session._run_result = [a, b]
        assert model.run({}) == [a, b]

    def test_run_wraps_exception(self) -> None:
        session = FakeSession(run_error=RuntimeError("shape mismatch"))
        model = self._model(session)
        with pytest.raises(ModelInferenceError, match="模型推理失败（demo.onnx）"):
            model.run({"x": np.zeros(1)})

    def test_run_redacts_exception(self) -> None:
        session = FakeSession(run_error=RuntimeError("failed rtsp://u:secret@h/x"))
        model = self._model(session)
        with pytest.raises(ModelInferenceError) as exc_info:
            model.run({})
        assert "secret" not in str(exc_info.value)


class TestOnnxModelSchemaAndWarmup:
    def _model(self, session: Any, **kwargs: Any) -> OnnxModel:
        params: dict[str, Any] = {
            "providers": (CPU,),
            "model_path": Path("demo.onnx"),
            "input_names": ("images",),
            "input_shapes": ((1, 3, "h", "w"),),
        }
        params.update(kwargs)
        return OnnxModel(session, **params)

    def test_resolve_default_shape_replaces_symbolic_dims(self) -> None:
        model = self._model(
            FakeSession(),
            input_shapes=((1, 3, "height", None),),
        )
        assert model.resolve_input_shape() == ("images", (1, 3, 1, 1))

    def test_resolve_explicit_shape_and_name(self) -> None:
        model = self._model(FakeSession())
        assert model.resolve_input_shape("other", [2, 3]) == ("other", (2, 3))

    def test_resolve_unknown_name_uses_first_raw_shape(self) -> None:
        model = self._model(FakeSession(), input_shapes=((1, 3, 640, 640),))
        assert model.resolve_input_shape("other") == ("other", (1, 3, 640, 640))

    def test_resolve_invalid_explicit_shape_raises(self) -> None:
        model = self._model(FakeSession())
        with pytest.raises(ModelLoadError, match="输入形状非法"):
            model.resolve_input_shape("images", [1, 0, 3])

    def test_resolve_without_input_metadata_raises(self) -> None:
        model = OnnxModel(FakeSession(), providers=(CPU,), model_path=Path("demo.onnx"))
        with pytest.raises(ModelLoadError, match="未暴露输入元数据"):
            model.resolve_input_shape()

    def test_resolve_without_shape_raises(self) -> None:
        model = OnnxModel(
            FakeSession(),
            providers=(CPU,),
            model_path=Path("demo.onnx"),
            input_names=("images",),
        )
        with pytest.raises(ModelLoadError, match="未声明输入形状"):
            model.resolve_input_shape()

    @pytest.mark.parametrize("repeats", [-1, True, 1.5, "3"])
    def test_warmup_invalid_repeats(self, repeats: Any) -> None:
        model = self._model(FakeSession())
        with pytest.raises(ValueError, match="repeats 必须是非负整数"):
            model.warmup(repeats=repeats)

    def test_warmup_zero_repeats_does_nothing(self) -> None:
        session = FakeSession()
        model = self._model(session)
        model.warmup(repeats=0)
        assert session.run_calls == []

    def test_warmup_runs_requested_times(self) -> None:
        session = FakeSession()
        model = self._model(session)
        model.warmup(input_shape=(1, 3, 32, 32), repeats=2, dtype=np.float64, value=0.5)
        assert len(session.run_calls) == 2
        blob = session.run_calls[0][1]["images"]
        assert blob.shape == (1, 3, 32, 32)
        assert blob.dtype == np.float64
        assert np.all(blob == 0.5)

    def test_warmup_default_uses_resolved_shape(self) -> None:
        session = FakeSession()
        model = self._model(session, input_shapes=((1, 3, 112, 112),))
        model.warmup(repeats=1)
        blob = session.run_calls[0][1]["images"]
        assert blob.shape == (1, 3, 112, 112)
        assert blob.dtype == np.float32
