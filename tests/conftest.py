"""pytest 公共 fixture。"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

#: 仓库根目录（用于定位 config/config.example.yaml、models/manifest.example.json、src）
REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _clean_face_access_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """隔离宿主机上的 FACE_ACCESS__* / FACE_ACCESS_CONFIG 环境变量，保证测试可重复。"""
    for key in list(os.environ):
        if key == "FACE_ACCESS_CONFIG" or key.startswith("FACE_ACCESS__"):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    """独立的配置目录（相对路径解析基准）。"""
    directory = tmp_path / "cfg"
    directory.mkdir()
    return directory


@pytest.fixture
def write_config(config_dir: Path) -> Callable[..., Path]:
    """写出临时配置文件：``write_config({...})`` 或 ``write_config(raw="...")``。"""

    def _write(
        data: dict[str, Any] | None = None,
        *,
        name: str = "config.yaml",
        raw: str | None = None,
        directory: Path | None = None,
    ) -> Path:
        target_dir = directory or config_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / name
        if raw is not None:
            path.write_text(raw, encoding="utf-8")
        else:
            dumped = yaml.safe_dump(
                data if data is not None else {},
                allow_unicode=True,
                sort_keys=False,
            )
            path.write_text(dumped, encoding="utf-8")
        return path

    return _write
