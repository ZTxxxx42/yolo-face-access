"""``--check-config`` 入口测试（子进程方式验证真实退出码与输出流）。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"


def _run(
    module: str,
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
    command = [sys.executable, "-m", module, *args]
    # Windows 安全软件偶发短暂锁定刚创建的临时目录，导致以其为 cwd 的 CreateProcess
    # 返回 WinError 5；短暂重试即可稳定通过（与项目代码无关的测试环境抖动）。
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


def _web_config(write_config: Any) -> Path:
    return write_config(
        {
            "admin": {"initial_password": "init-secret-pw"},
            "camera": {
                "source_type": "rtsp",
                "rtsp": {"url": "rtsp://alice:s3cret@192.168.1.64:554/ch1"},
            },
        }
    )


def test_web_check_config_success(write_config: Any, tmp_path: Path) -> None:
    path = _web_config(write_config)
    result = _run("face_access.web", "--check-config", "--config", str(path), cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "配置校验通过" in result.stdout
    assert "service=web" in result.stdout
    assert result.stderr == ""
    assert "init-secret-pw" not in result.stdout
    assert "s3cret" not in result.stdout
    assert "alice" not in result.stdout
    summary = json.loads(result.stdout[result.stdout.index("{") :])
    assert summary["admin"]["initial_password"] == "***"
    assert summary["camera"]["rtsp"]["url"] == "rtsp://192.168.1.64:554/ch1"
    assert summary["web"]["port"] == 8000


def test_web_check_config_missing_initial_password(write_config: Any, tmp_path: Path) -> None:
    path = write_config({"web": {"port": 8001}})
    result = _run("face_access.web", "--check-config", "--config", str(path), cwd=tmp_path)
    assert result.returncode == 1
    assert result.stdout == ""
    assert "admin.initial_password" in result.stderr
    assert "FACE_ACCESS__ADMIN__INITIAL_PASSWORD" in result.stderr


def test_web_initial_password_from_env(write_config: Any, tmp_path: Path) -> None:
    path = write_config({})
    result = _run(
        "face_access.web",
        "--check-config",
        "--config",
        str(path),
        cwd=tmp_path,
        env_extra={"FACE_ACCESS__ADMIN__INITIAL_PASSWORD": "env-secret-pw"},
    )
    assert result.returncode == 0, result.stderr
    assert "env-secret-pw" not in result.stdout
    summary = json.loads(result.stdout[result.stdout.index("{") :])
    assert summary["admin"]["initial_password"] == "***"


def test_web_check_config_via_face_access_config_env(
    write_config: Any, tmp_path: Path
) -> None:
    path = _web_config(write_config)
    result = _run(
        "face_access.web",
        "--check-config",
        cwd=tmp_path,
        env_extra={"FACE_ACCESS_CONFIG": str(path)},
    )
    assert result.returncode == 0, result.stderr
    assert "配置校验通过" in result.stdout


def test_inference_check_config_no_password_required(write_config: Any, tmp_path: Path) -> None:
    path = write_config({})
    result = _run(
        "face_access.inference", "--check-config", "--config", str(path), cwd=tmp_path
    )
    assert result.returncode == 0, result.stderr
    assert "service=inference" in result.stdout
    summary = json.loads(result.stdout[result.stdout.index("{") :])
    assert summary["admin"]["initial_password"] is None


def test_check_config_invalid_values_exit_nonzero(write_config: Any, tmp_path: Path) -> None:
    path = write_config(
        {
            "admin": {"initial_password": "x"},
            "retention": {"events_days": 7, "snapshots_days": 9},
            "liveness": {"enabled": True},
        }
    )
    result = _run("face_access.web", "--check-config", "--config", str(path), cwd=tmp_path)
    assert result.returncode == 1
    assert result.stdout == ""
    assert "配置校验失败（共 3 项）" in result.stderr
    assert "  - admin.initial_password:" in result.stderr
    assert "不能少于 10 个字符" in result.stderr
    assert "  - retention:" in result.stderr
    assert "  - liveness:" in result.stderr


def test_check_config_missing_file(write_config: Any, tmp_path: Path) -> None:
    result = _run(
        "face_access.inference",
        "--check-config",
        "--config",
        str(tmp_path / "nope.yaml"),
        cwd=tmp_path,
    )
    assert result.returncode == 1
    assert "配置文件不存在" in result.stderr
    assert result.stdout == ""


def test_web_start_without_config_reports_chinese_error(tmp_path: Path) -> None:
    result = _run("face_access.web", cwd=tmp_path)
    assert result.returncode == 1
    assert "配置校验失败" in result.stderr
    assert "配置文件不存在" in result.stderr
    assert "Traceback" not in result.stderr


def test_web_start_rejects_invalid_config(tmp_path: Path, write_config: Any) -> None:
    path = write_config({"retention": {"events_days": 0}})
    result = _run("face_access.web", "--config", str(path), cwd=tmp_path)
    assert result.returncode == 1
    assert "配置校验失败" in result.stderr
    assert "Traceback" not in result.stderr


def test_web_start_requires_initial_password(tmp_path: Path, write_config: Any) -> None:
    path = write_config({})
    result = _run("face_access.web", "--config", str(path), cwd=tmp_path)
    assert result.returncode == 1
    assert "admin.initial_password" in result.stderr
    assert "Traceback" not in result.stderr
