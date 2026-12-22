"""推理服务入口：``python -m face_access.inference [--config PATH] [--check-config]``。

- ``--check-config``：仅加载并校验配置（不要求管理员口令），打印脱敏摘要后退出；
- 默认：加载配置 → :func:`run_inference_service`（内部完成日志初始化、schema 校验、
  模型加载、底库初始化、线程与内部 HTTP 启动及优雅关闭）；
- 配置/启动失败时向 stderr 输出中文错误并以退出码 1 结束，不打印 Traceback。
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from face_access.inference.service import run_inference_service
from face_access.infrastructure.cli import check_config
from face_access.infrastructure.config import ConfigError, load_config
from face_access.infrastructure.logging_setup import redact_text


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m face_access.inference",
        description="Face Access 推理服务（取流、识别流水线、内部 HTTP）。",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="仅加载并校验配置，打印脱敏后的配置摘要后退出",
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
    return parser


def _print_config_errors(exc: ConfigError) -> None:
    print(f"配置校验失败（共 {len(exc.errors)} 项）：", file=sys.stderr)
    for item in exc.errors:
        print(f"  - {item}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.check_config:
        return check_config("inference", args.config, require_initial_password=False)

    try:
        settings = load_config(args.config)
    except ConfigError as exc:
        _print_config_errors(exc)
        return 1

    try:
        return run_inference_service(settings)
    except Exception as exc:  # noqa: BLE001 - 兜底：任何异常均中文退出，不打印 Traceback
        print(
            f"推理服务启动失败：{redact_text(str(exc)) or exc.__class__.__name__}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
