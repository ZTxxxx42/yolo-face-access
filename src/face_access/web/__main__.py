"""Web 管理服务入口：``python -m face_access.web [--config PATH] [--check-config]``。

- ``--check-config``：仅加载并校验配置（要求提供初始管理员口令），打印脱敏摘要；
- 默认：加载配置 → 初始化日志 → 执行/校验数据库迁移 → 初始化管理员 → 启动 uvicorn
  （``web.host`` 默认 ``0.0.0.0``、``web.port`` 默认 ``8000``），同时启动保留期清理调度器；
- 启动失败时向 stderr 输出中文错误并以退出码 1 结束。
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from face_access.application.services.errors import StartupError
from face_access.infrastructure.cli import check_config
from face_access.infrastructure.config import ConfigError, load_config, resolve_config_path
from face_access.infrastructure.logging_setup import setup_logging
from face_access.infrastructure.migrations import MigrationError
from face_access.web.app import create_app
from face_access.web.components import build_components


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m face_access.web",
        description="Face Access Web 管理服务（HTTP API + 静态托管）。",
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
        return check_config("web", args.config, require_initial_password=True)

    try:
        settings = load_config(args.config)
    except ConfigError as exc:
        _print_config_errors(exc)
        return 1

    setup_logging(settings, "web")
    config_path = resolve_config_path(args.config)
    try:
        components = build_components(settings, config_path=config_path)
    except (ConfigError, MigrationError, StartupError) as exc:
        print(f"Web 服务启动失败：{exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - 启动阶段任何异常都以中文消息与非零码退出
        print(f"Web 服务启动失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    app = create_app(
        settings,
        config_path=config_path,
        components=components,
        start_scheduler=True,
    )
    import uvicorn

    uvicorn.run(
        app,
        host=settings.web.host,
        port=settings.web.port,
        log_config=None,
        access_log=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
