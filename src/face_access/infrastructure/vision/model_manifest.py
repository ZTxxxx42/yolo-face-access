"""模型清单读取与校验（DESIGN 8.4）。

校验时机：推理服务启动时全部通过才启动；``scripts/verify_models.py`` 可离线
复用 :func:`verify_manifest`。校验内容：
- 清单 schema（必填字段、类型、输入尺寸与配置一致、输出布局与通道数一致）；
- 模型文件路径相对 ``models_dir``，禁止绝对路径与 ``..``；
- 文件存在、``size_bytes`` 一致、流式 sha256 一致；
- 可选（``verify_runtime=True``）：创建 ONNX Runtime 会话、核对输入输出名与
  形状、零填充输入试跑一次核对输出维度。
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from face_access.infrastructure.logging_setup import log_event, redact_text
from face_access.infrastructure.vision.constants import (
    ALIGNED_FACE_SIZE,
    CANONICAL_KEYPOINT_ORDER,
    DETECTOR_LAYOUT_CHANNELS,
    SUPPORTED_NORMALIZATIONS,
    SUPPORTED_PREPROCESS_REFS,
)
from face_access.infrastructure.vision.errors import ModelManifestError, VisionError
from face_access.infrastructure.vision.onnx_session import (
    AvailableProvidersFn,
    SessionFactory,
    create_onnx_session,
)

MANIFEST_SCHEMA_VERSION = 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HASH_CHUNK_BYTES = 1024 * 1024
_EXAMPLE_HINT = "models/manifest.example.json"
_LOGGER = logging.getLogger("face_access.vision.manifest")


def _log(
    logger: logging.Logger | None,
    level: int,
    event: str,
    message: str = "",
    /,
    **fields: Any,
) -> None:
    log_event(logger if logger is not None else _LOGGER, level, event, message, **fields)


@dataclass(frozen=True, slots=True)
class DetectorInputSpec:
    name: str
    shape: tuple[int, int, int, int]
    layout: str = "NCHW"
    color: str = "RGB"
    scale: str = "0-1"
    letterbox_pad_value: int = 114


@dataclass(frozen=True, slots=True)
class DetectorOutputSpec:
    name: str
    shape: tuple[int, ...]
    layout: str
    keypoint_order: tuple[str, ...] = CANONICAL_KEYPOINT_ORDER


@dataclass(frozen=True, slots=True)
class EmbedderInputSpec:
    name: str
    shape: tuple[int, int, int, int]
    layout: str = "NCHW"
    color: str = "RGB"
    normalize: str = "minus127.5_div127.5"


@dataclass(frozen=True, slots=True)
class EmbedderOutputSpec:
    name: str
    shape: tuple[int, int]
    embedding_dim: int
    l2_normalized: bool = False


@dataclass(frozen=True, slots=True)
class DetectorManifest:
    id: str
    file: str
    sha256: str
    size_bytes: int
    input: DetectorInputSpec
    output: DetectorOutputSpec
    source_url: str = ""
    license_note: str = ""


@dataclass(frozen=True, slots=True)
class EmbedderManifest:
    id: str
    file: str
    sha256: str
    size_bytes: int
    input: EmbedderInputSpec
    output: EmbedderOutputSpec
    preprocess_ref: str = "arcface-112"
    source_url: str = ""
    license_note: str = ""


@dataclass(frozen=True, slots=True)
class ModelManifest:
    schema_version: int
    detector: DetectorManifest
    embedder: EmbedderManifest
    manifest_path: Path
    models_dir: Path

    @property
    def embedder_version(self) -> str:
        """``{manifest.id}:{sha256前12位}``（DESIGN 8.3）。"""
        return f"{self.embedder.id}:{self.embedder.sha256[:12]}"

    @property
    def detector_model_path(self) -> Path:
        return self.models_dir / self.detector.file

    @property
    def embedder_model_path(self) -> Path:
        return self.models_dir / self.embedder.file


def _fail(field: str, message: str) -> ModelManifestError:
    return ModelManifestError(f"模型清单字段 {field} 无效：{message}")


def _as_dict(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _fail(field, "应为 JSON 对象")
    return value


def _as_str(mapping: Mapping[str, Any], key: str, field: str, *, allow_empty: bool = False) -> str:
    if key not in mapping:
        raise _fail(field, f"缺少必填字段 {key}")
    value = mapping[key]
    if not isinstance(value, str):
        raise _fail(field, f"字段 {key} 应为字符串")
    text = value.strip()
    if not text and not allow_empty:
        raise _fail(field, f"字段 {key} 不能为空")
    return text


def _as_int(
    value: Any,
    field: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _fail(field, "应为整数")
    if minimum is not None and value < minimum:
        raise _fail(field, f"应不小于 {minimum}")
    if maximum is not None and value > maximum:
        raise _fail(field, f"应不大于 {maximum}")
    return value


def _as_int_list(
    value: Any,
    field: str,
    *,
    expected_len: int,
) -> tuple[int, ...]:
    if not isinstance(value, list) or len(value) != expected_len:
        raise _fail(field, f"应为长度为 {expected_len} 的整数数组")
    return tuple(
        _as_int(item, f"{field}[{idx}]", minimum=1) for idx, item in enumerate(value)
    )


def _validate_model_file_name(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(field, "应为非空相对路径文件名")
    text = value.strip()
    if "\\" in text or ":" in text or text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise _fail(field, f"必须是相对 models_dir 的 POSIX 路径且不能含绝对路径/盘符：{text!r}")
    # 先按原始文本分段检查，避免 PurePosixPath 把 "./x" 规范化成 "x" 而绕过校验
    raw_parts = text.split("/")
    if ".." in raw_parts or "." in raw_parts:
        raise _fail(field, f"禁止绝对路径、'.' 与 '..'：{text!r}")
    posix = PurePosixPath(text)
    if posix.is_absolute() or ".." in posix.parts or "." in posix.parts or not posix.parts:
        raise _fail(field, f"禁止绝对路径、'.' 与 '..'：{text!r}")
    return posix.as_posix()


def _validate_sha256(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value.strip()):
        raise _fail(
            field,
            "必须为 64 位小写十六进制 sha256（不能保留 '<...>' 占位符）；"
            "请对权重文件计算 sha256 后填入",
        )
    return value.strip()


def _validate_size_bytes(value: Any, field: str) -> int:
    return _as_int(value, field, minimum=1)


def _parse_detector(raw: Any) -> DetectorManifest:
    data = _as_dict(raw, "models.detector")
    model_id = _as_str(data, "id", "models.detector")
    file_name = _validate_model_file_name(data.get("file"), "models.detector.file")
    sha256 = _validate_sha256(data.get("sha256"), "models.detector.sha256")
    size_bytes = _validate_size_bytes(data.get("size_bytes"), "models.detector.size_bytes")

    input_data = _as_dict(data.get("input"), "models.detector.input")
    input_name = _as_str(input_data, "name", "models.detector.input")
    shape = _as_int_list(input_data.get("shape"), "models.detector.input.shape", expected_len=4)
    batch, channels, height, width = shape
    if batch != 1 or channels != 3 or height != width:
        raise _fail(
            "models.detector.input.shape",
            f"必须为 [1, 3, S, S]（实际 {list(shape)}）",
        )
    layout = _as_str(input_data, "layout", "models.detector.input")
    if layout != "NCHW":
        raise _fail("models.detector.input.layout", f"仅支持 NCHW（实际 {layout!r}）")
    color = _as_str(input_data, "color", "models.detector.input")
    if color != "RGB":
        raise _fail("models.detector.input.color", f"仅支持 RGB（实际 {color!r}）")
    scale = _as_str(input_data, "scale", "models.detector.input")
    if scale != "0-1":
        raise _fail("models.detector.input.scale", f"仅支持 0-1（实际 {scale!r}）")
    pad_value = _as_int(
        input_data.get("letterbox_pad_value", 114),
        "models.detector.input.letterbox_pad_value",
        minimum=0,
        maximum=255,
    )
    input_spec = DetectorInputSpec(
        name=input_name,
        shape=(batch, channels, height, width),
        layout=layout,
        color=color,
        scale=scale,
        letterbox_pad_value=pad_value,
    )

    output_data = _as_dict(data.get("output"), "models.detector.output")
    output_name = _as_str(output_data, "name", "models.detector.output")
    out_shape = _as_int_list(
        output_data.get("shape"), "models.detector.output.shape", expected_len=3
    )
    if out_shape[0] != 1:
        raise _fail(
            "models.detector.output.shape",
            f"batch 维必须为 1（实际 {list(out_shape)}）",
        )
    out_layout = _as_str(output_data, "layout", "models.detector.output")
    expected_channels = DETECTOR_LAYOUT_CHANNELS.get(out_layout)
    if expected_channels is None:
        raise _fail(
            "models.detector.output.layout",
            f"不支持的布局 {out_layout!r}；可选：{sorted(DETECTOR_LAYOUT_CHANNELS)}",
        )
    if expected_channels not in (out_shape[1], out_shape[2]):
        raise _fail(
            "models.detector.output.shape",
            f"布局 {out_layout} 需要 {expected_channels} 个通道，实际形状 {list(out_shape)}",
        )
    raw_order = output_data.get("keypoint_order")
    if (
        not isinstance(raw_order, list)
        or len(raw_order) != len(CANONICAL_KEYPOINT_ORDER)
        or not all(isinstance(item, str) for item in raw_order)
        or set(raw_order) != set(CANONICAL_KEYPOINT_ORDER)
    ):
        raise _fail(
            "models.detector.output.keypoint_order",
            f"必须是 {list(CANONICAL_KEYPOINT_ORDER)} 的一个排列",
        )
    output_spec = DetectorOutputSpec(
        name=output_name,
        shape=out_shape,
        layout=out_layout,
        keypoint_order=tuple(raw_order),
    )
    return DetectorManifest(
        id=model_id,
        file=file_name,
        sha256=sha256,
        size_bytes=size_bytes,
        input=input_spec,
        output=output_spec,
        source_url=str(data.get("source_url", "") or ""),
        license_note=str(data.get("license_note", "") or ""),
    )


def _parse_embedder(raw: Any) -> EmbedderManifest:
    data = _as_dict(raw, "models.embedder")
    model_id = _as_str(data, "id", "models.embedder")
    file_name = _validate_model_file_name(data.get("file"), "models.embedder.file")
    sha256 = _validate_sha256(data.get("sha256"), "models.embedder.sha256")
    size_bytes = _validate_size_bytes(data.get("size_bytes"), "models.embedder.size_bytes")

    input_data = _as_dict(data.get("input"), "models.embedder.input")
    input_name = _as_str(input_data, "name", "models.embedder.input")
    shape = _as_int_list(input_data.get("shape"), "models.embedder.input.shape", expected_len=4)
    expected_shape = (1, 3, ALIGNED_FACE_SIZE, ALIGNED_FACE_SIZE)
    if shape != expected_shape:
        raise _fail(
            "models.embedder.input.shape",
            f"ArcFace 112 预处理约定要求 {list(expected_shape)}（实际 {list(shape)}）",
        )
    layout = _as_str(input_data, "layout", "models.embedder.input")
    if layout != "NCHW":
        raise _fail("models.embedder.input.layout", f"仅支持 NCHW（实际 {layout!r}）")
    color = _as_str(input_data, "color", "models.embedder.input")
    if color != "RGB":
        raise _fail("models.embedder.input.color", f"仅支持 RGB（实际 {color!r}）")
    normalize = _as_str(input_data, "normalize", "models.embedder.input")
    if normalize not in SUPPORTED_NORMALIZATIONS:
        raise _fail(
            "models.embedder.input.normalize",
            f"不支持的归一化 {normalize!r}；支持：{sorted(SUPPORTED_NORMALIZATIONS)}",
        )
    input_spec = EmbedderInputSpec(
        name=input_name,
        shape=(1, 3, ALIGNED_FACE_SIZE, ALIGNED_FACE_SIZE),
        layout=layout,
        color=color,
        normalize=normalize,
    )

    output_data = _as_dict(data.get("output"), "models.embedder.output")
    output_name = _as_str(output_data, "name", "models.embedder.output")
    out_shape = _as_int_list(
        output_data.get("shape"), "models.embedder.output.shape", expected_len=2
    )
    if out_shape[0] != 1:
        raise _fail(
            "models.embedder.output.shape",
            f"batch 维必须为 1（实际 {list(out_shape)}）",
        )
    embedding_dim = _as_int(
        output_data.get("embedding_dim"),
        "models.embedder.output.embedding_dim",
        minimum=1,
    )
    if embedding_dim != out_shape[1]:
        raise _fail(
            "models.embedder.output.embedding_dim",
            f"与输出形状 {list(out_shape)} 不一致",
        )
    raw_l2 = output_data.get("l2_normalized", False)
    if not isinstance(raw_l2, bool):
        raise _fail("models.embedder.output.l2_normalized", "应为布尔值")
    output_spec = EmbedderOutputSpec(
        name=output_name,
        shape=(out_shape[0], out_shape[1]),
        embedding_dim=embedding_dim,
        l2_normalized=raw_l2,
    )

    preprocess_ref = _as_str(data, "preprocess_ref", "models.embedder")
    if preprocess_ref not in SUPPORTED_PREPROCESS_REFS:
        raise _fail(
            "models.embedder.preprocess_ref",
            f"不支持的预处理约定 {preprocess_ref!r}；支持：{sorted(SUPPORTED_PREPROCESS_REFS)}",
        )
    return EmbedderManifest(
        id=model_id,
        file=file_name,
        sha256=sha256,
        size_bytes=size_bytes,
        input=input_spec,
        output=output_spec,
        preprocess_ref=preprocess_ref,
        source_url=str(data.get("source_url", "") or ""),
        license_note=str(data.get("license_note", "") or ""),
    )


def read_manifest(manifest_path: str | Path) -> ModelManifest:
    """读取并校验清单 schema（不访问权重文件）。"""
    path = Path(manifest_path)
    if not path.exists():
        raise ModelManifestError(
            f"未找到模型清单：{path}。请参考 {_EXAMPLE_HINT} 复制为 models/manifest.json，"
            "并填入实际权重文件名、sha256 与尺寸。"
        )
    if not path.is_file():
        raise ModelManifestError(f"模型清单路径不是文件：{path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise ModelManifestError(f"模型清单不是合法 UTF-8 文本：{path}") from exc
    except json.JSONDecodeError as exc:
        raise ModelManifestError(
            f"模型清单 JSON 解析失败：{path} 第 {exc.lineno} 行第 {exc.colno} 列：{exc.msg}"
        ) from exc
    except OSError as exc:
        raise ModelManifestError(f"读取模型清单失败：{path}：{redact_text(str(exc))}") from exc

    data = _as_dict(raw, "根节点")
    schema_version = data.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != MANIFEST_SCHEMA_VERSION:
        raise _fail(
            "schema_version",
            f"仅支持 {MANIFEST_SCHEMA_VERSION}（实际 {schema_version!r}）",
        )
    models = _as_dict(data.get("models"), "models")
    if "detector" not in models:
        raise _fail("models", "缺少 detector 配置")
    if "embedder" not in models:
        raise _fail("models", "缺少 embedder 配置")
    detector = _parse_detector(models["detector"])
    embedder = _parse_embedder(models["embedder"])
    return ModelManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        detector=detector,
        embedder=embedder,
        manifest_path=path,
        models_dir=path.parent,
    )


def _hash_file(path: Path, *, logger: logging.Logger | None, label: str, total_bytes: int) -> str:
    digest = hashlib.sha256()
    hashed = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            hashed += len(chunk)
            percent = round(hashed * 100.0 / total_bytes, 1) if total_bytes > 0 else 100.0
            _log(
                logger,
                logging.DEBUG,
                "manifest_hash_progress",
                f"正在校验 {label} 模型文件：{percent}%",
                model_kind=label,
                bytes_hashed=hashed,
                total_bytes=total_bytes,
                percent=percent,
            )
    return digest.hexdigest()


def _verify_model_file(
    kind: str,
    model: DetectorManifest | EmbedderManifest,
    models_dir: Path,
    logger: logging.Logger | None,
) -> list[str]:
    errors: list[str] = []
    path = models_dir / model.file
    if not path.exists():
        errors.append(
            f"{kind} 模型文件不存在：{path}（manifest.file={model.file}）；"
            f"请将权重放到 models_dir 下并核对 {_EXAMPLE_HINT}"
        )
        return errors
    if not path.is_file():
        errors.append(f"{kind} 模型路径不是普通文件：{path}")
        return errors
    try:
        actual_size = path.stat().st_size
    except OSError as exc:
        errors.append(f"{kind} 模型文件无法读取：{path}：{redact_text(str(exc))}")
        return errors
    if actual_size != model.size_bytes:
        errors.append(
            f"{kind} 模型文件大小不一致：manifest.size_bytes={model.size_bytes}，"
            f"实际 {actual_size}（{path.name}）"
        )
    try:
        actual_sha = _hash_file(
            path,
            logger=logger,
            label=kind,
            total_bytes=max(actual_size, model.size_bytes),
        )
    except OSError as exc:
        errors.append(f"{kind} 模型文件校验读取失败：{path}：{redact_text(str(exc))}")
        return errors
    if actual_sha != model.sha256:
        errors.append(
            f"{kind} 模型文件 sha256 不一致：manifest.sha256={model.sha256}，"
            f"实际 {actual_sha}（{path.name}）；请确认权重版本并更新 manifest"
        )
    return errors


def _runtime_verify_model(
    kind: str,
    model: DetectorManifest | EmbedderManifest,
    model_path: Path,
    *,
    providers_priority: Sequence[str] | None,
    session_factory: SessionFactory | None,
    available_providers_fn: AvailableProvidersFn | None,
    intra_op_threads: int,
    inter_op_threads: int,
    logger: logging.Logger | None,
) -> list[str]:
    try:
        onnx_model = create_onnx_session(
            model_path,
            providers_priority,
            intra_op_threads=intra_op_threads,
            inter_op_threads=inter_op_threads,
            session_factory=session_factory,
            available_providers_fn=available_providers_fn,
            logger=logger,
            model_id=model.id,
            sha256_prefix=model.sha256[:12],
        )
    except VisionError as exc:
        return [f"{kind} 无法创建 ONNX Runtime 会话：{exc}"]
    errors: list[str] = []
    if not onnx_model.input_names:
        errors.append(f"{kind} 会话未暴露输入元数据")
    elif model.input.name not in onnx_model.input_names:
        errors.append(
            f"{kind} 输入名不一致：manifest.input.name={model.input.name!r}，"
            f"模型输入={list(onnx_model.input_names)}"
        )
    else:
        index = onnx_model.input_names.index(model.input.name)
        declared = onnx_model.input_shapes[index] if index < len(onnx_model.input_shapes) else ()
        for dim_actual, dim_expected in zip(declared, model.input.shape, strict=False):
            if isinstance(dim_actual, int) and dim_actual != dim_expected:
                errors.append(
                    f"{kind} 输入形状不一致：manifest={list(model.input.shape)}，"
                    f"模型声明={list(declared)}"
                )
                break
    if not onnx_model.output_names:
        errors.append(f"{kind} 会话未暴露输出元数据")
        return errors
    if model.output.name not in onnx_model.output_names:
        errors.append(
            f"{kind} 输出名不一致：manifest.output.name={model.output.name!r}，"
            f"模型输出={list(onnx_model.output_names)}"
        )
        return errors
    output_index = onnx_model.output_names.index(model.output.name)
    if output_index < len(onnx_model.output_shapes):
        declared_out = onnx_model.output_shapes[output_index]
        for dim_actual, dim_expected in zip(declared_out, model.output.shape, strict=False):
            if isinstance(dim_actual, int) and dim_actual != dim_expected:
                errors.append(
                    f"{kind} 输出形状不一致：manifest={list(model.output.shape)}，"
                    f"模型声明={list(declared_out)}"
                )
                break
    try:
        blob = np.zeros(model.input.shape, dtype=np.float32)
        outputs = onnx_model.run({model.input.name: blob})
    except VisionError as exc:
        errors.append(f"{kind} 零输入试跑失败：{exc}")
        return errors
    if output_index >= len(outputs):
        errors.append(
            f"{kind} 试跑输出数量不足：期望输出索引 {output_index}，实际 {len(outputs)} 个"
        )
        return errors
    actual_shape = tuple(np.asarray(outputs[output_index]).shape)
    if actual_shape != tuple(model.output.shape):
        errors.append(
            f"{kind} 输出维度与 manifest 不一致：期望 {list(model.output.shape)}，"
            f"实际 {list(actual_shape)}"
        )
    return errors


def verify_manifest(
    manifest_path: str | Path,
    *,
    models_dir: str | Path | None = None,
    expected_detector_input_size: int | None = None,
    expected_embedder_input_size: int | None = None,
    verify_runtime: bool = False,
    providers_priority: Sequence[str] | None = None,
    session_factory: SessionFactory | None = None,
    available_providers_fn: AvailableProvidersFn | None = None,
    intra_op_threads: int = 0,
    inter_op_threads: int = 0,
    logger: logging.Logger | None = None,
) -> ModelManifest:
    """完整校验模型清单与权重文件，失败抛中文 :class:`ModelManifestError`。

    返回的 ``ModelManifest`` 中 ``models_dir`` 已解析为实际模型目录。
    """
    manifest = read_manifest(manifest_path)
    effective_models_dir = Path(models_dir) if models_dir is not None else manifest.models_dir
    manifest = replace(manifest, models_dir=effective_models_dir)

    errors: list[str] = []
    if (
        expected_detector_input_size is not None
        and manifest.detector.input.shape[2] != expected_detector_input_size
    ):
        errors.append(
            f"detector 输入尺寸不一致：manifest={manifest.detector.input.shape[2]}，"
            f"配置 models.detector.input_size={expected_detector_input_size}"
        )
    if (
        expected_embedder_input_size is not None
        and manifest.embedder.input.shape[2] != expected_embedder_input_size
    ):
        errors.append(
            f"embedder 输入尺寸不一致：manifest={manifest.embedder.input.shape[2]}，"
            f"配置 models.embedder.input_size={expected_embedder_input_size}"
        )

    errors.extend(
        _verify_model_file("detector", manifest.detector, effective_models_dir, logger)
    )
    errors.extend(
        _verify_model_file("embedder", manifest.embedder, effective_models_dir, logger)
    )
    if errors:
        raise ModelManifestError("模型清单校验失败：\n- " + "\n- ".join(errors))

    runtime_verified = False
    if verify_runtime:
        runtime_errors: list[str] = []
        runtime_errors.extend(
            _runtime_verify_model(
                "detector",
                manifest.detector,
                manifest.detector_model_path,
                providers_priority=providers_priority,
                session_factory=session_factory,
                available_providers_fn=available_providers_fn,
                intra_op_threads=intra_op_threads,
                inter_op_threads=inter_op_threads,
                logger=logger,
            )
        )
        runtime_errors.extend(
            _runtime_verify_model(
                "embedder",
                manifest.embedder,
                manifest.embedder_model_path,
                providers_priority=providers_priority,
                session_factory=session_factory,
                available_providers_fn=available_providers_fn,
                intra_op_threads=intra_op_threads,
                inter_op_threads=inter_op_threads,
                logger=logger,
            )
        )
        if runtime_errors:
            raise ModelManifestError("模型运行时校验失败：\n- " + "\n- ".join(runtime_errors))
        runtime_verified = True

    _log(
        logger,
        logging.INFO,
        "manifest_verified",
        "模型清单校验通过",
        detector_id=manifest.detector.id,
        detector_sha256_prefix=manifest.detector.sha256[:12],
        detector_size_bytes=manifest.detector.size_bytes,
        embedder_id=manifest.embedder.id,
        embedder_sha256_prefix=manifest.embedder.sha256[:12],
        embedder_size_bytes=manifest.embedder.size_bytes,
        embedder_version=manifest.embedder_version,
        models_dir=str(effective_models_dir),
        runtime_verified=runtime_verified,
    )
    return manifest


__all__ = [
    "MANIFEST_SCHEMA_VERSION",
    "DetectorInputSpec",
    "DetectorManifest",
    "DetectorOutputSpec",
    "EmbedderInputSpec",
    "EmbedderManifest",
    "EmbedderOutputSpec",
    "ModelManifest",
    "read_manifest",
    "verify_manifest",
]
