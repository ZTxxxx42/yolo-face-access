"""推理服务组装根（Composition Root）。

职责：读取配置、构建并注入基础设施实现、启动取流线程与推理流水线线程，
暴露仅绑定 127.0.0.1 的内部 HTTP（预览 MJPEG、抓拍/提取、底库重载、健康检查）。
入口：``python -m face_access.inference``（M4 实现服务启动；M0 仅支持 ``--check-config``）。
"""
