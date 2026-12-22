"""模型文件离线校验脚本（DESIGN 8.4 / CONTRIBUTING）。

用法：
    uv run python scripts/verify_models.py [--config PATH] [--runtime]

- 默认只做离线校验：模型清单 schema、权重文件存在性/大小/sha256，以及清单输入尺寸
  与配置 ``models.detector.input_size`` / ``models.embedder.input_size`` 是否一致；
- ``--runtime``：额外创建 ONNX Runtime 会话并核对真实输入输出签名、零输入试跑输出
  维度（ExecutionProvider 优先级取 ``models.providers_priority``）；
- ``--config`` 缺省时按项目默认规则解析：环境变量 ``FACE_ACCESS_CONFIG``，
  否则为当前目录下的 ``config/config.yaml``；
- 不读取摄像头、不启动服务、不需要管理员口令、不初始化数据库、不联网；
- 成功时向 stdout 打印中文摘要并以退出码 0 结束；失败时向 stderr 打印脱敏后的
  中文错误（不打印 Traceback）并以退出码 1 结束。
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from face_access.infrastructure.config import (
    ConfigError,
    load_config,
    resolve_config_path,
)
from face_access.infrastructure.logging_setup import redact_text
from face_access.infrastructure.vision import (
    ModelManifest,
    VisionError,
    verify_manifest,
)

MODE_OFFLINE = "离线文件校验"
MODE_RUNTIME = "含运行时校验"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/verify_models.py",
        description="Face Access 模型文件离线校验（清单 schema、权重存在性/大小/sha256）。",
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        default=None,
        help=(
            "配置文件路径（默认取环境变量 FACE_ACCESS_CONFIG，"
            "否则为当前目录下的 config/config.yaml）"
        ),
    )
    parser.add_argument(
        "--runtime",
        action="store_true",
        help="额外执行 ONNX Runtime 会话创建、输入输出签名与零输入试跑校验",
    )
    return parser


def _print_config_errors(exc: ConfigError) -> None:
    print(f"模型校验失败：配置校验失败（共 {len(exc.errors)} 项）：", file=sys.stderr)
    for item in exc.errors:
        print(f"  - {redact_text(item)}", file=sys.stderr)


def _print_summary(
    manifest: ModelManifest,
    *,
    config_path: Path,
    runtime: bool,
) -> None:
    mode = MODE_RUNTIME if runtime else MODE_OFFLINE
    print(f"模型校验通过（模式：{mode}）")
    print(f"  配置文件：{config_path}")
    print(f"  模型清单：{manifest.manifest_path}")
    print(f"  模型目录：{manifest.models_dir}")
    for kind, model in (("detector", manifest.detector), ("embedder", manifest.embedder)):
        print(
            f"  {kind}：id={model.id} file={model.file} "
            f"sha256={model.sha256} size_bytes={model.size_bytes}"
        )
    print(f"  embedder_version：{manifest.embedder_version}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    config_path = resolve_config_path(args.config)

    try:
        settings = load_config(args.config)
    except ConfigError as exc:
        _print_config_errors(exc)
        return 1

    models_cfg = settings.models
    try:
        manifest = verify_manifest(
            models_cfg.manifest_path,
            models_dir=settings.app.models_dir,
            expected_detector_input_size=models_cfg.detector.input_size,
            expected_embedder_input_size=models_cfg.embedder.input_size,
            verify_runtime=args.runtime,
            providers_priority=(tuple(models_cfg.providers_priority) if args.runtime else None),
        )
    except VisionError as exc:
        print(
            f"模型校验失败：{redact_text(str(exc)) or exc.__class__.__name__}",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:  # noqa: BLE001 - 兜底：任何异常均中文退出，不打印 Traceback
        print(
            f"模型校验失败：{redact_text(str(exc)) or exc.__class__.__name__}",
            file=sys.stderr,
        )
        return 1

    _print_summary(manifest, config_path=config_path, runtime=args.runtime)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
