"""基础设施层：应用层端口的实现与运行支撑。

职责：配置加载与校验（config）、结构化日志（logging_setup）、SQLite 引擎/ORM/仓储与迁移
（db）、媒体文件存储（media）、ONNX Runtime 视觉推理（vision）、ByteTrack（tracking）、
取流与重连（capture）、执行器（actuator）、推理服务 HTTP 客户端与清理调度。

依赖约束：可 import ``face_access.domain`` 与 ``face_access.application``，不得被二者反向 import，
也不得 import 组装根 ``face_access.inference`` / ``face_access.web``。
"""
