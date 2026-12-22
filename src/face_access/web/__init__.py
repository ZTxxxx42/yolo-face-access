"""Web 管理服务组装根（Composition Root）。

职责：读取配置、执行数据库迁移、初始化管理员、构建 FastAPI 应用（鉴权、人员/权限/
人脸注册/通行事件/预览/系统状态路由）、启动保留期清理调度并托管前端静态产物。
入口：``python -m face_access.web``（M5 实现服务启动；M0 仅支持 ``--check-config``）。
"""
