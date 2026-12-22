"""Web 层 HTTP 路由集合（按资源拆分为独立模块）。"""

from face_access.web.routes import auth, events, faces, persons, preview, system

__all__ = ["auth", "events", "faces", "persons", "preview", "system"]
