"""真实 ONNX 权重冒烟测试（本地运行，CI 不运行）。

默认跳过：仅当 ``models/manifest.json`` 存在且清单声明的两个权重文件均存在时执行。
权重需由使用者自行放置，仓库不提交任何 ``.onnx`` 文件。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from face_access.application.ports import FaceDetection
from face_access.infrastructure.config import Settings
from face_access.infrastructure.vision import (
    load_vision_models,
    read_manifest,
    verify_manifest,
)

pytestmark = pytest.mark.models

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = PROJECT_ROOT / "models"
MANIFEST_PATH = MODELS_DIR / "manifest.json"


def _require_models() -> None:
    """权重或清单缺失时跳过（不联网下载）。"""
    if not MANIFEST_PATH.is_file():
        pytest.skip(f"未找到模型清单 {MANIFEST_PATH}，跳过真实权重冒烟测试")
    try:
        raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        pytest.skip(f"模型清单无法解析：{exc}")
    models = raw.get("models") if isinstance(raw, dict) else None
    if not isinstance(models, dict):
        pytest.skip("模型清单缺少 models 节点")
    for kind in ("detector", "embedder"):
        spec = models.get(kind)
        file_name = spec.get("file") if isinstance(spec, dict) else None
        if not isinstance(file_name, str) or not file_name:
            pytest.skip(f"模型清单缺少 {kind}.file")
        weight_path = MODELS_DIR / file_name
        if not weight_path.is_file() or weight_path.stat().st_size == 0:
            pytest.skip(f"未找到 {kind} 权重文件 {weight_path}，跳过真实权重冒烟测试")


def _build_settings() -> Settings:
    return Settings(
        app={"models_dir": str(MODELS_DIR)},
        models={
            "manifest_path": str(MANIFEST_PATH),
            "providers_priority": ["CPUExecutionProvider"],
        },
    )


@pytest.fixture(scope="module")
def loaded_models():  # noqa: ANN201 - 模块级夹具返回 LoadedModels
    _require_models()
    settings = _build_settings()
    manifest = read_manifest(MANIFEST_PATH)
    verify_manifest(
        settings.models.manifest_path,
        models_dir=settings.app.models_dir,
        expected_detector_input_size=settings.models.detector.input_size,
        expected_embedder_input_size=settings.models.embedder.input_size,
    )
    models = load_vision_models(settings, warmup_repeats=1)
    assert models.manifest.detector.file == manifest.detector.file
    assert models.manifest.embedder.file == manifest.embedder.file
    return models


def test_manifest_and_providers(loaded_models) -> None:
    manifest = loaded_models.manifest
    assert manifest.embedder_version == (
        f"{manifest.embedder.id}:{manifest.embedder.sha256[:12]}"
    )
    assert loaded_models.detector.providers
    assert loaded_models.embedder.providers


def test_detector_detect_on_synthetic_image(loaded_models) -> None:
    rng = np.random.default_rng(20260101)
    image = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    detections = loaded_models.detector.detect(image)
    assert isinstance(detections, list)
    for detection in detections:
        assert isinstance(detection, FaceDetection)
        assert len(detection.bbox) == 4
        assert 0.0 <= detection.score <= 1.0


def test_embedder_outputs_normalized_vector(loaded_models) -> None:
    embedder = loaded_models.embedder
    aligned = np.zeros((112, 112, 3), dtype=np.uint8)
    vector = embedder.embed(aligned)
    assert isinstance(vector, np.ndarray)
    assert vector.ndim == 1
    assert vector.shape == (embedder.dim,)
    assert vector.dtype == np.float32
    assert np.all(np.isfinite(vector))
    assert float(np.linalg.norm(vector)) == pytest.approx(1.0, abs=1e-4)
