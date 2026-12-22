"""``scripts/verify_models.py`` 离线校验脚本测试（子进程验证真实 CLI 输出与退出码）。

全部使用 ``tmp_path`` 构造最小合法 manifest + 占位权重文件，不依赖 ``models/`` 下
真实权重、不联网、不启动服务。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "verify_models.py"
SRC_DIR = PROJECT_ROOT / "src"

DETECTOR_ID = "test-detector-640"
EMBEDDER_ID = "test-embedder-512"
DETECTOR_BYTES = b"placeholder-detector-onnx-bytes"
EMBEDDER_BYTES = b"placeholder-embedder-onnx-bytes"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _manifest_dict(detector_bytes: bytes, embedder_bytes: bytes) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "models": {
            "detector": {
                "id": DETECTOR_ID,
                "file": "detector.onnx",
                "sha256": _sha256(detector_bytes),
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
                    "shape": [1, 20, 8400],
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
                "id": EMBEDDER_ID,
                "file": "embedder.onnx",
                "sha256": _sha256(embedder_bytes),
                "size_bytes": len(embedder_bytes),
                "input": {
                    "name": "input.1",
                    "shape": [1, 3, 112, 112],
                    "layout": "NCHW",
                    "color": "RGB",
                    "normalize": "minus127.5_div127.5",
                },
                "output": {
                    "name": "output0",
                    "shape": [1, 512],
                    "embedding_dim": 512,
                    "l2_normalized": False,
                },
                "preprocess_ref": "arcface-112",
            },
        },
    }


def _write_config(
    path: Path,
    *,
    models_dir: str = "./models",
    detector_input_size: int = 640,
    embedder_input_size: int = 112,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "app:",
                f"  models_dir: {json.dumps(models_dir)}",
                "models:",
                "  providers_priority:",
                '    - "CPUExecutionProvider"',
                "  detector:",
                f"    input_size: {detector_input_size}",
                "  embedder:",
                f"    input_size: {embedder_input_size}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path


def _make_model_dir(tmp_path: Path) -> tuple[Path, Path]:
    """在 ``tmp_path`` 下创建 models 目录、占位权重、manifest 与 config.yaml。"""
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "detector.onnx").write_bytes(DETECTOR_BYTES)
    (models_dir / "embedder.onnx").write_bytes(EMBEDDER_BYTES)
    manifest_path = models_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(_manifest_dict(DETECTOR_BYTES, EMBEDDER_BYTES), ensure_ascii=False),
        encoding="utf-8",
    )
    config_path = _write_config(tmp_path / "config.yaml")
    return config_path, models_dir


def _run_script(
    *args: str,
    cwd: Path,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key != "FACE_ACCESS_CONFIG" and not key.startswith("FACE_ACCESS__")
    }
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{SRC_DIR}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(SRC_DIR)
    )
    env["PYTHONIOENCODING"] = "utf-8"
    if env_extra:
        env.update(env_extra)
    command = [sys.executable, str(SCRIPT_PATH), *args]
    # 与 tests/unit/test_cli.py 相同：Windows 安全软件偶发短暂锁定新建临时目录。
    last_error: PermissionError | None = None
    for _ in range(10):
        try:
            return subprocess.run(
                command,
                cwd=str(cwd),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=60,
                check=False,
            )
        except PermissionError as exc:  # pragma: no cover - 仅 Windows 环境抖动时触发
            last_error = exc
            time.sleep(0.2)
    raise AssertionError(f"无法启动子进程: {last_error}")


def _assert_no_traceback(result: subprocess.CompletedProcess[str]) -> None:
    assert "Traceback (most recent call last)" not in result.stderr
    assert "Traceback (most recent call last)" not in result.stdout


_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")


def _script_stderr(result: subprocess.CompletedProcess[str]) -> str:
    """返回脚本自身写入 stderr 的内容，剔除 onnxruntime 原生库的无关告警。

    部分 Linux 环境（例如 GitHub Actions 虚拟机）在导入 onnxruntime 时会向 stderr
    打印 ``[W:onnxruntime:...] ... GetPciBusId ...`` 设备发现告警并带 ANSI 颜色码，
    不属于脚本输出，也不影响退出码与 stdout 摘要。
    """
    kept: list[str] = []
    for line in _ANSI_ESCAPE.sub("", result.stderr).splitlines():
        if "[W:onnxruntime:" in line:
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def test_offline_verify_success(tmp_path: Path) -> None:
    config_path, _ = _make_model_dir(tmp_path)
    result = _run_script("--config", str(config_path), cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    assert _script_stderr(result) == ""
    assert "模型校验通过" in result.stdout
    assert "离线文件校验" in result.stdout
    assert "含运行时校验" not in result.stdout
    assert DETECTOR_ID in result.stdout
    assert "detector.onnx" in result.stdout
    assert _sha256(DETECTOR_BYTES) in result.stdout
    assert f"size_bytes={len(DETECTOR_BYTES)}" in result.stdout
    assert EMBEDDER_ID in result.stdout
    assert "embedder.onnx" in result.stdout
    assert _sha256(EMBEDDER_BYTES) in result.stdout
    assert f"size_bytes={len(EMBEDDER_BYTES)}" in result.stdout
    assert f"{EMBEDDER_ID}:{_sha256(EMBEDDER_BYTES)[:12]}" in result.stdout


def test_runtime_verify_fails_on_invalid_onnx(tmp_path: Path) -> None:
    config_path, _ = _make_model_dir(tmp_path)
    result = _run_script("--config", str(config_path), "--runtime", cwd=tmp_path)

    assert result.returncode == 1
    assert result.stdout == ""
    assert "模型校验失败" in result.stderr
    assert "运行时校验失败" in result.stderr
    assert "ONNX Runtime" in result.stderr
    _assert_no_traceback(result)


def test_tampered_weight_sha256_mismatch(tmp_path: Path) -> None:
    config_path, models_dir = _make_model_dir(tmp_path)
    # 保持文件大小一致，仅替换内容以触发 sha256 不一致
    tampered = b"X" * len(EMBEDDER_BYTES)
    (models_dir / "embedder.onnx").write_bytes(tampered)

    result = _run_script("--config", str(config_path), cwd=tmp_path)

    assert result.returncode == 1
    assert result.stdout == ""
    assert "sha256 不一致" in result.stderr
    assert _sha256(tampered) in result.stderr
    _assert_no_traceback(result)


def test_missing_weight_file_fails(tmp_path: Path) -> None:
    config_path, models_dir = _make_model_dir(tmp_path)
    (models_dir / "detector.onnx").unlink()

    result = _run_script("--config", str(config_path), cwd=tmp_path)

    assert result.returncode == 1
    assert result.stdout == ""
    assert "模型文件不存在" in result.stderr
    assert "detector.onnx" in result.stderr
    _assert_no_traceback(result)


def test_config_input_size_mismatch_fails(tmp_path: Path) -> None:
    _, models_dir = _make_model_dir(tmp_path)
    config_path = _write_config(tmp_path / "config-mismatch.yaml", detector_input_size=320)

    result = _run_script("--config", str(config_path), cwd=tmp_path)

    assert result.returncode == 1
    assert result.stdout == ""
    assert "输入尺寸不一致" in result.stderr
    assert "models.detector.input_size=320" in result.stderr
    assert (models_dir / "detector.onnx").is_file()
    _assert_no_traceback(result)


def test_missing_config_fails_chinese(tmp_path: Path) -> None:
    missing = tmp_path / "not-exist.yaml"
    result = _run_script("--config", str(missing), cwd=tmp_path)

    assert result.returncode == 1
    assert result.stdout == ""
    assert "配置校验失败" in result.stderr
    assert "配置文件不存在" in result.stderr
    _assert_no_traceback(result)


def test_config_error_message_is_redacted(tmp_path: Path) -> None:
    missing = tmp_path / "password=s3cret.yaml"
    result = _run_script("--config", str(missing), cwd=tmp_path)

    assert result.returncode == 1
    assert result.stdout == ""
    assert "s3cret" not in result.stderr
    assert "password=***" in result.stderr
    _assert_no_traceback(result)


def test_invalid_manifest_schema_fails(tmp_path: Path) -> None:
    config_path, models_dir = _make_model_dir(tmp_path)
    raw = _manifest_dict(DETECTOR_BYTES, EMBEDDER_BYTES)
    raw["models"]["detector"]["sha256"] = "<64位十六进制，放置权重后计算填入>"
    (models_dir / "manifest.json").write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

    result = _run_script("--config", str(config_path), cwd=tmp_path)

    assert result.returncode == 1
    assert result.stdout == ""
    assert "模型校验失败" in result.stderr
    assert "sha256" in result.stderr
    _assert_no_traceback(result)


def test_default_config_path_from_cwd(tmp_path: Path) -> None:
    _, models_dir = _make_model_dir(tmp_path)
    # 默认路径 config/config.yaml；相对路径相对配置文件所在目录解析
    _write_config(tmp_path / "config" / "config.yaml", models_dir="../models")

    result = _run_script(cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    assert _script_stderr(result) == ""
    assert "离线文件校验" in result.stdout
    assert str(tmp_path / "config" / "config.yaml") in result.stdout
    assert str(models_dir) in result.stdout


def test_env_config_override(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "detector.onnx").write_bytes(DETECTOR_BYTES)
    (models_dir / "embedder.onnx").write_bytes(EMBEDDER_BYTES)
    (models_dir / "manifest.json").write_text(
        json.dumps(_manifest_dict(DETECTOR_BYTES, EMBEDDER_BYTES), ensure_ascii=False),
        encoding="utf-8",
    )
    custom_config = _write_config(tmp_path / "custom" / "app.yaml", models_dir="../models")

    result = _run_script(
        cwd=tmp_path,
        env_extra={"FACE_ACCESS_CONFIG": str(custom_config)},
    )

    assert result.returncode == 0, result.stderr
    assert _script_stderr(result) == ""
    assert str(custom_config) in result.stdout
