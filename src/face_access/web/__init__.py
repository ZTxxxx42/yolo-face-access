"""Web 管理服务（M5）：FastAPI 应用工厂、HTTP 路由与静态托管。

- 入口：``python -m face_access.web [--config PATH] [--check-config]``
- 应用工厂：:func:`face_access.web.app.create_app`
- 依赖组装根：:func:`face_access.web.components.build_components`
"""

from face_access.web.app import create_app

__all__ = ["create_app"]
