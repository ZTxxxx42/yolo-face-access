"""Web 管理服务入口：``python -m face_access.web --check-config``。"""

from __future__ import annotations

from face_access.infrastructure.cli import run_service_cli

if __name__ == "__main__":
    raise SystemExit(run_service_cli("web", require_initial_password=True))
