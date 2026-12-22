"""视觉模型加载器：供推理服务组装根（M4）调用的一站式入口。

流程（DESIGN 8.4）：
1. ``verify_manifest``：清单 schema、输入尺寸与配置一致、文件存在/size/sha256；
2. 校验配置中显式指定的 ``models.detector.file`` / ``models.embedder.file``
   与清单一致；
3. 为检测/特征模型创建 ONNX Runtime 会话（EP 选择与回退见 onnx_session）；
4. 核对会话输入输出名与声明形状，并以零填充输入试跑一次核对输出维度；
5. 构造 :class:`YoloFaceDetector` / :class:`ArcFaceEmbedder` 并预热。

任一失败抛中文异常，阻止推理服务启动。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from face_access.infrastructure.config import Settings
from face_access.infrastructure.logging_setup import log_event
from face_access.infrastructure.vision.arcface_embedder import ArcFaceEmbedder
from face_access.infrastructure.vision.errors import (
    ModelLoadError,
    ModelManifestError,
    VisionError,
)
from face_access.infrastructure.vision.model_manifest import (
    DetectorManifest,
    EmbedderManifest,
    ModelManifest,
    verify_manifest,
)
from face_access.infrastructure.vision.onnx_session import (
    AvailableProvidersFn,
    OnnxModel,
    SessionFactory,
    create_onnx_session,
)
from face_access.infrastructure.vision.yolo_face_detector import YoloFaceDetector

_logger = logging.getLogger("face_access.vision.loader")


@dataclass(frozen=True, slots=True)
class LoadedModels:
    """已加载并通过运行时校验的视觉模型集合。"""

    detector: YoloFaceDetector
    embedder: ArcFaceEmbedder
    manifest: ModelManifest
    detector_model: OnnxModel
    embedder_model: OnnxModel


def _check_metadata(
    kind: str,
    onnx_model: OnnxModel,
    model: DetectorManifest | EmbedderManifest,
) -> int:
    """核对输入输出名与声明形状，返回输出索引；失败抛 :class:`ModelLoadError`。"""
    if not onnx_model.input_names:
        raise ModelLoadError(f"{kind} 会话未暴露输入元数据，无法核对输入名")
    if model.input.name not in onnx_model.input_names:
        raise ModelLoadError(
            f"{kind} 输入名与 manifest 不一致：manifest={model.input.name!r}，"
            f"模型输入={list(onnx_model.input_names)}"
        )
    input_index = onnx_model.input_names.index(model.input.name)
    if input_index < len(onnx_model.input_shapes):
        declared_in = onnx_model.input_shapes[input_index]
        for dim_actual, dim_expected in zip(declared_in, model.input.shape, strict=False):
            if isinstance(dim_actual, int) and dim_actual != dim_expected:
                raise ModelLoadError(
                    f"{kind} 输入形状与 manifest 不一致：manifest={list(model.input.shape)}，"
                    f"模型声明={list(declared_in)}"
                )
    if not onnx_model.output_names:
        raise ModelLoadError(f"{kind} 会话未暴露输出元数据，无法核对输出名")
    if model.output.name not in onnx_model.output_names:
        raise ModelLoadError(
            f"{kind} 输出名与 manifest 不一致：manifest={model.output.name!r}，"
            f"模型输出={list(onnx_model.output_names)}"
        )
    output_index = onnx_model.output_names.index(model.output.name)
    if output_index < len(onnx_model.output_shapes):
        declared_out = onnx_model.output_shapes[output_index]
        for dim_actual, dim_expected in zip(declared_out, model.output.shape, strict=False):
            if isinstance(dim_actual, int) and dim_actual != dim_expected:
                raise ModelLoadError(
                    f"{kind} 输出形状与 manifest 不一致：manifest={list(model.output.shape)}，"
                    f"模型声明={list(declared_out)}"
                )
    return output_index


def _zero_run_check(
    kind: str,
    onnx_model: OnnxModel,
    model: DetectorManifest | EmbedderManifest,
    output_index: int,
) -> None:
    """零填充输入试跑一次并核对输出维度与 manifest 精确一致。"""
    blob = np.zeros(tuple(model.input.shape), dtype=np.float32)
    try:
        outputs = onnx_model.run({model.input.name: blob})
    except VisionError as exc:
        raise ModelLoadError(f"{kind} 零输入试跑失败：{exc}") from exc
    if output_index < 0 or output_index >= len(outputs):
        raise ModelLoadError(
            f"{kind} 试跑输出数量不足：期望输出索引 {output_index}，实际 {len(outputs)} 个"
        )
    actual_shape = tuple(np.asarray(outputs[output_index]).shape)
    if actual_shape != tuple(model.output.shape):
        raise ModelLoadError(
            f"{kind} 输出维度与 manifest 不一致：期望 {list(model.output.shape)}，"
            f"实际 {list(actual_shape)}"
        )


def _assert_config_file_matches(
    kind: str,
    config_file: str | None,
    manifest_file: str,
) -> None:
    if config_file is None:
        return
    normalized = Path(config_file).as_posix()
    if normalized != manifest_file:
        raise ModelManifestError(
            f"{kind} 模型文件名不一致：配置 models.{kind}.file={normalized!r}，"
            f"manifest.file={manifest_file!r}；请保持两处一致或留空配置"
        )


def load_vision_models(
    settings: Settings,
    *,
    logger: logging.Logger | None = None,
    warmup_repeats: int = 3,
    session_factory: SessionFactory | None = None,
    available_providers_fn: AvailableProvidersFn | None = None,
    intra_op_threads: int = 0,
    inter_op_threads: int = 0,
) -> LoadedModels:
    """校验清单、加载两个 ONNX 模型、核对签名并预热，返回 :class:`LoadedModels`。"""
    active_logger = logger if logger is not None else _logger
    models_cfg = settings.models
    models_dir = settings.app.models_dir

    manifest: ModelManifest = verify_manifest(
        models_cfg.manifest_path,
        models_dir=models_dir,
        expected_detector_input_size=models_cfg.detector.input_size,
        expected_embedder_input_size=models_cfg.embedder.input_size,
        verify_runtime=False,
        logger=active_logger,
    )
    _assert_config_file_matches("detector", models_cfg.detector.file, manifest.detector.file)
    _assert_config_file_matches("embedder", models_cfg.embedder.file, manifest.embedder.file)

    priority: Sequence[str] = tuple(models_cfg.providers_priority)

    def _open(kind: str, model: DetectorManifest | EmbedderManifest, path: Path) -> OnnxModel:
        onnx_model = create_onnx_session(
            path,
            priority,
            intra_op_threads=intra_op_threads,
            inter_op_threads=inter_op_threads,
            session_factory=session_factory,
            available_providers_fn=available_providers_fn,
            logger=active_logger,
            model_id=model.id,
            sha256_prefix=model.sha256[:12],
        )
        output_index = _check_metadata(kind, onnx_model, model)
        _zero_run_check(kind, onnx_model, model, output_index)
        return onnx_model

    detector_model = _open("detector", manifest.detector, manifest.detector_model_path)
    embedder_model = _open("embedder", manifest.embedder, manifest.embedder_model_path)

    detector_output_index = detector_model.output_names.index(manifest.detector.output.name)
    embedder_output_index = embedder_model.output_names.index(manifest.embedder.output.name)

    detector = YoloFaceDetector(
        detector_model,
        input_size=manifest.detector.input.shape[2],
        conf_threshold=models_cfg.detector.conf_threshold,
        nms_iou=models_cfg.detector.nms_iou,
        max_detections=models_cfg.detector.max_detections,
        layout=manifest.detector.output.layout,
        keypoint_order=manifest.detector.output.keypoint_order,
        pad_value=manifest.detector.input.letterbox_pad_value,
        color=manifest.detector.input.color,
        input_name=manifest.detector.input.name,
        output_index=detector_output_index,
        logger=active_logger,
    )
    embedder = ArcFaceEmbedder(
        embedder_model,
        version=manifest.embedder_version,
        dim=manifest.embedder.output.embedding_dim,
        input_size=manifest.embedder.input.shape[2],
        color=manifest.embedder.input.color,
        normalize=manifest.embedder.input.normalize,
        l2_normalized=manifest.embedder.output.l2_normalized,
        input_name=manifest.embedder.input.name,
        output_index=embedder_output_index,
        logger=active_logger,
    )

    if warmup_repeats > 0:
        detector.warmup(repeats=warmup_repeats)
        embedder.warmup(repeats=warmup_repeats)
        log_event(
            active_logger,
            logging.INFO,
            "model_warmup_finished",
            "视觉模型预热完成",
            repeats=warmup_repeats,
            detector_providers=list(detector.providers),
            embedder_providers=list(embedder.providers),
        )

    return LoadedModels(
        detector=detector,
        embedder=embedder,
        manifest=manifest,
        detector_model=detector_model,
        embedder_model=embedder_model,
    )


__all__ = [
    "LoadedModels",
    "load_vision_models",
]
