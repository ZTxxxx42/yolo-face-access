"""ONNX Runtime 会话创建与 ExecutionProvider 选择（DESIGN 8.5 / 8.6）。

要点：
- 只导入 CPU 版 ``onnxruntime``（GPU 版作为互斥 extra 安装，模块名相同）；
- 选择逻辑纯配置驱动，不出现任何平台/厂商条件分支；
- 创建失败时按优先级逐个去掉 EP 重试（典型：CUDA 驱动缺失 → 回退 CPU），
  所有 EP 均失败则抛 :class:`ModelLoadError` 阻止启动；
- 真实会话只应在流水线线程创建与调用（M4 组装根负责线程约束）。
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]

from face_access.infrastructure.logging_setup import log_event, redact_text
from face_access.infrastructure.vision.errors import ModelInferenceError, ModelLoadError

_LOGGER = logging.getLogger("face_access.vision.onnx")


def _log(
    logger: logging.Logger | None,
    level: int,
    event: str,
    message: str = "",
    /,
    **fields: Any,
) -> None:
    log_event(logger if logger is not None else _LOGGER, level, event, message, **fields)


#: 未显式配置时的 EP 优先级（DESIGN 8.5 默认）
DEFAULT_PROVIDER_PRIORITY: tuple[str, ...] = (
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
)

#: 常用简写到 onnxruntime 规范 EP 名的映射（配置可写简写）
PROVIDER_ALIASES: dict[str, str] = {
    "cuda": "CUDAExecutionProvider",
    "cpu": "CPUExecutionProvider",
    "tensorrt": "TensorrtExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
    "azure": "AzureExecutionProvider",
    "dml": "DmlExecutionProvider",
    "directml": "DmlExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "xnnpack": "XnnpackExecutionProvider",
    "rocm": "ROCMExecutionProvider",
    "migraphx": "MIGraphXExecutionProvider",
    "nnapi": "NnapiExecutionProvider",
}

SessionFactory = Callable[[str, Any, Sequence[str], Sequence[dict[str, Any]]], Any]
AvailableProvidersFn = Callable[[], Sequence[str]]


@dataclass(frozen=True, slots=True)
class ProviderSelection:
    """EP 选择结果。

    ``providers`` 为本机可用且按优先级排序的规范 EP 名；``dropped`` 为配置了但
    本机不可用的 EP（含回退过程中失败的 EP）；``cpu_fallback`` 表示配置中没有
    任何可用 EP、自动补了 CPU 兜底。
    """

    providers: tuple[str, ...]
    dropped: tuple[str, ...] = ()
    cpu_fallback: bool = False


def _default_available_providers() -> Sequence[str]:
    return tuple(str(p) for p in ort.get_available_providers())


def resolve_providers(
    priority: Sequence[str] | None,
    available: Sequence[str] | None = None,
    *,
    logger: logging.Logger | None = None,
) -> ProviderSelection:
    """按配置优先级挑选本机可用 EP（DESIGN 8.5 流程）。"""
    configured: Sequence[str] = DEFAULT_PROVIDER_PRIORITY if priority is None else priority
    if isinstance(configured, (str, bytes)):
        raise ModelLoadError("models.providers_priority 必须是 ExecutionProvider 名称列表")
    available_list = tuple(
        str(p) for p in (_default_available_providers() if available is None else available)
    )
    if not available_list:
        raise ModelLoadError("onnxruntime 未返回任何可用的 ExecutionProvider")

    lookup = {name.lower(): name for name in available_list}
    providers: list[str] = []
    dropped: list[str] = []
    for raw_name in configured:
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        name = raw_name.strip()
        key = name.lower()
        candidates = [
            key,
            PROVIDER_ALIASES.get(key, "").lower(),
            f"{key}executionprovider",
        ]
        matched: str | None = None
        for candidate in candidates:
            if candidate and candidate in lookup:
                matched = lookup[candidate]
                break
        if matched is None:
            dropped.append(name)
            continue
        if matched not in providers:
            providers.append(matched)

    cpu_fallback = False
    if not providers:
        if "CPUExecutionProvider" not in lookup.values():
            raise ModelLoadError(
                "配置的 ExecutionProvider 在本机均不可用，且本机没有 CPUExecutionProvider："
                f"配置={list(configured)}，可用={list(available_list)}"
            )
        providers = ["CPUExecutionProvider"]
        cpu_fallback = True
        _log(
            logger,
            logging.WARNING,
            "model_provider_fallback",
            "配置的 ExecutionProvider 在本机均不可用，自动使用 CPUExecutionProvider 兜底",
            configured=list(configured),
            available=list(available_list),
            providers=list(providers),
        )
    elif dropped:
        _log(
            logger,
            logging.WARNING,
            "model_provider_fallback",
            "部分 ExecutionProvider 在本机不可用，已跳过",
            configured=list(configured),
            available=list(available_list),
            dropped_providers=dropped,
            providers=list(providers),
        )

    return ProviderSelection(
        providers=tuple(providers),
        dropped=tuple(dropped),
        cpu_fallback=cpu_fallback,
    )


def _default_session_factory(
    model_path: str,
    sess_options: Any,
    providers: Sequence[str],
    provider_options: Sequence[dict[str, Any]],
) -> Any:
    if any(provider_options):
        return ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=list(providers),
            provider_options=[dict(opt) for opt in provider_options],
        )
    return ort.InferenceSession(
        model_path,
        sess_options=sess_options,
        providers=list(providers),
    )


def _provider_options(
    provider: str,
    overrides: Mapping[str, Mapping[str, object]] | None,
    *,
    device_id: int,
) -> dict[str, object]:
    options: dict[str, object] = {}
    if provider == "CUDAExecutionProvider":
        options.update(
            {
                "device_id": int(device_id),
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC",
            }
        )
    if overrides and provider in overrides:
        options.update(dict(overrides[provider]))
    return options


_Shape = tuple[int | str | None, ...]


def _collect_io(
    session: Any,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[_Shape, ...], tuple[_Shape, ...]]:
    input_names: list[str] = []
    output_names: list[str] = []
    input_shapes: list[_Shape] = []
    output_shapes: list[_Shape] = []
    try:
        for item in session.get_inputs():
            input_names.append(str(item.name))
            input_shapes.append(tuple(item.shape))
        for item in session.get_outputs():
            output_names.append(str(item.name))
            output_shapes.append(tuple(item.shape))
    except Exception:  # noqa: BLE001 - 元数据读取失败不阻止创建，后续校验会报明确错误
        return tuple(input_names), tuple(output_names), tuple(input_shapes), tuple(output_shapes)
    return (
        tuple(input_names),
        tuple(output_names),
        tuple(input_shapes),
        tuple(output_shapes),
    )


class OnnxModel:
    """已创建的 ONNX Runtime 会话包装（提供推理、预热与输入输出元数据）。"""

    def __init__(
        self,
        session: Any,
        *,
        providers: Sequence[str],
        dropped_providers: Sequence[str] = (),
        model_path: Path,
        input_names: Sequence[str] = (),
        output_names: Sequence[str] = (),
        input_shapes: Sequence[Sequence[int | str | None]] = (),
        output_shapes: Sequence[Sequence[int | str | None]] = (),
    ) -> None:
        self.session = session
        self.providers: tuple[str, ...] = tuple(providers)
        self.dropped_providers: tuple[str, ...] = tuple(dropped_providers)
        self.model_path = model_path
        self.input_names: tuple[str, ...] = tuple(input_names)
        self.output_names: tuple[str, ...] = tuple(output_names)
        self.input_shapes: tuple[tuple[int | str | None, ...], ...] = tuple(
            tuple(shape) for shape in input_shapes
        )
        self.output_shapes: tuple[tuple[int | str | None, ...], ...] = tuple(
            tuple(shape) for shape in output_shapes
        )

    def run(self, feeds: Mapping[str, Any]) -> list[Any]:
        """执行一次推理；异常包装为中文 :class:`ModelInferenceError`。"""
        try:
            outputs = self.session.run(None, dict(feeds))
        except Exception as exc:  # noqa: BLE001 - 统一包装推理异常
            detail = redact_text(f"{type(exc).__name__}: {exc}")
            raise ModelInferenceError(
                f"模型推理失败（{self.model_path.name}）：{detail}"
            ) from exc
        if isinstance(outputs, (list, tuple)):
            return list(outputs)
        return [outputs]

    def resolve_input_shape(
        self,
        input_name: str | None = None,
        input_shape: Sequence[int] | None = None,
    ) -> tuple[str, tuple[int, ...]]:
        """解析预热/校验用的输入名与具体形状（把符号维替换为 1）。"""
        name = input_name
        if name is None:
            if not self.input_names:
                raise ModelLoadError(
                    f"无法获取模型输入名：{self.model_path.name}（会话未暴露输入元数据）"
                )
            name = self.input_names[0]
        if input_shape is not None:
            shape = tuple(int(dim) for dim in input_shape)
            if any(dim <= 0 for dim in shape):
                raise ModelLoadError(f"模型预热输入形状非法：{shape}")
            return name, shape
        if name in self.input_names:
            idx = self.input_names.index(name)
            raw_shape = self.input_shapes[idx] if idx < len(self.input_shapes) else ()
        elif self.input_shapes:
            raw_shape = self.input_shapes[0]
        else:
            raw_shape = ()
        if not raw_shape:
            raise ModelLoadError(
                f"模型 {self.model_path.name} 未声明输入形状，无法预热；请显式传入 input_shape"
            )
        resolved = tuple(
            int(dim) if isinstance(dim, int) and dim > 0 else 1 for dim in raw_shape
        )
        return name, resolved

    def warmup(
        self,
        *,
        input_name: str | None = None,
        input_shape: Sequence[int] | None = None,
        repeats: int = 3,
        dtype: Any = np.float32,
        value: float = 0.0,
    ) -> None:
        """零输入预热（DESIGN 9.4：启动时检测/特征各跑 3 次）。"""
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 0:
            raise ValueError("repeats 必须是非负整数")
        if repeats == 0:
            return
        name, shape = self.resolve_input_shape(input_name, input_shape)
        blob = np.full(shape, value, dtype=dtype)
        for _ in range(repeats):
            self.run({name: blob})


def _resolve_available(
    available_providers_fn: AvailableProvidersFn | None,
) -> Sequence[str]:
    if available_providers_fn is not None:
        return available_providers_fn()
    return _default_available_providers()


def create_onnx_session(
    model_path: str | Path,
    providers_priority: Sequence[str] | None = None,
    *,
    intra_op_threads: int = 0,
    inter_op_threads: int = 0,
    device_id: int = 0,
    provider_options: Mapping[str, Mapping[str, object]] | None = None,
    session_factory: SessionFactory | None = None,
    available_providers_fn: AvailableProvidersFn | None = None,
    logger: logging.Logger | None = None,
    model_id: str | None = None,
    sha256_prefix: str | None = None,
) -> OnnxModel:
    """创建 ONNX Runtime 会话并按 DESIGN 8.5 处理 EP 回退。

    - ``intra_op_threads`` / ``inter_op_threads`` 为 0 时交给 ORT 自动决定；
    - 依次尝试配置的 EP 列表，创建失败则去掉当前首个 EP 重试；全部失败抛
      :class:`ModelLoadError`；
    - 日志记录最终实际启用的 providers 与回退告警（``model_loaded`` /
      ``model_provider_fallback``）。
    """
    for label, value in (
        ("intra_op_threads", intra_op_threads),
        ("inter_op_threads", inter_op_threads),
        ("device_id", device_id),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{label} 必须是非负整数")

    path = Path(model_path)
    if not path.is_file():
        raise ModelLoadError(f"模型文件不存在：{path}。请检查 models_dir 与 manifest 配置。")

    available = _resolve_available(available_providers_fn)
    selection = resolve_providers(providers_priority, available, logger=logger)

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if intra_op_threads > 0:
        sess_options.intra_op_num_threads = intra_op_threads
    if inter_op_threads > 0:
        sess_options.inter_op_num_threads = inter_op_threads

    factory: SessionFactory = session_factory or _default_session_factory
    active = list(selection.providers)
    dropped = list(selection.dropped)
    session: Any = None

    while active:
        options = [
            _provider_options(provider, provider_options, device_id=device_id)
            for provider in active
        ]
        try:
            session = factory(str(path), sess_options, tuple(active), tuple(options))
            break
        except Exception as exc:  # noqa: BLE001 - 逐 EP 降级重试
            detail = redact_text(f"{type(exc).__name__}: {exc}")
            failed = active[0]
            if len(active) <= 1:
                raise ModelLoadError(
                    f"模型 {path.name} 无法创建 ONNX Runtime 会话"
                    f"（providers={active}）：{detail}"
                ) from exc
            active = active[1:]
            dropped.append(failed)
            _log(
                logger,
                logging.WARNING,
                "model_provider_fallback",
                f"ExecutionProvider {failed} 创建会话失败，已降级重试",
                model_id=model_id or path.name,
                failed_provider=failed,
                remaining_providers=list(active),
                error=detail,
            )

    if session is None:  # pragma: no cover - 上述循环保证非空 active 时成功或抛错
        raise ModelLoadError(f"模型 {path.name} 未能创建 ONNX Runtime 会话")

    input_names, output_names, input_shapes, output_shapes = _collect_io(session)
    model = OnnxModel(
        session,
        providers=tuple(active),
        dropped_providers=tuple(dropped),
        model_path=path,
        input_names=input_names,
        output_names=output_names,
        input_shapes=input_shapes,
        output_shapes=output_shapes,
    )

    fields: dict[str, Any] = {
        "model_id": model_id or path.name,
        "providers": list(model.providers),
        "dropped_providers": list(model.dropped_providers),
        "intra_op_threads": intra_op_threads,
        "inter_op_threads": inter_op_threads,
    }
    if sha256_prefix:
        fields["sha256_prefix"] = sha256_prefix
    _log(
        logger,
        logging.INFO,
        "model_loaded",
        f"模型加载完成：{fields['model_id']}（providers={list(model.providers)}）",
        **fields,
    )
    return model


__all__ = [
    "DEFAULT_PROVIDER_PRIORITY",
    "PROVIDER_ALIASES",
    "OnnxModel",
    "ProviderSelection",
    "create_onnx_session",
    "resolve_providers",
]
