"""web / inference 两个入口进程共用的命令行辅助。

M0 阶段仅实现 ``--check-config``：加载并校验配置（含进程特定的必填项），
向 stdout 打印脱敏摘要；失败时向 stderr 输出逐项中文错误并以非零码退出。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from face_access.infrastructure.config import (
    ConfigError,
    config_summary,
    load_config,
    resolve_config_path,
)

_INITIAL_PASSWORD_ENV = "FACE_ACCESS__ADMIN__INITIAL_PASSWORD"


def _build_parser(service: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"python -m face_access.{service}",
        description=(
            f"{service} 服务入口。M0 阶段仅提供配置校验（--check-config），暂不启动服务。"
        ),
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


def check_config(
    service: str,
    config_path: str | None = None,
    *,
    require_initial_password: bool,
) -> int:
    """执行 ``--check-config``；返回进程退出码（0 成功，1 失败）。"""
    resolved_path = resolve_config_path(config_path)
    try:
        settings = load_config(config_path)
    except ConfigError as exc:
        _print_config_errors(exc)
        return 1

    if require_initial_password and not settings.admin.initial_password:
        print(
            f"{service} 服务配置校验失败：未设置 admin.initial_password"
            "（首次启动 Web 服务需提供初始管理员口令）。\n"
            "  请在配置文件 admin.initial_password 中填写，"
            f"或设置环境变量 {_INITIAL_PASSWORD_ENV}。",
            file=sys.stderr,
        )
        return 1

    summary = config_summary(settings)
    print(f"配置校验通过（service={service}，config={resolved_path}）")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def run_service_cli(
    service: str,
    argv: Sequence[str] | None = None,
    *,
    require_initial_password: bool,
) -> int:
    """解析参数并分发；服务启动在后续里程碑实现。"""
    parser = _build_parser(service)
    args = parser.parse_args(argv)
    if args.check_config:
        return check_config(
            service,
            args.config,
            require_initial_password=require_initial_password,
        )
    parser.error(
        f"M0 阶段尚未实现 {service} 服务启动，请使用 --check-config 校验配置"
    )
    return 2  # pragma: no cover - parser.error 总会抛出 SystemExit
