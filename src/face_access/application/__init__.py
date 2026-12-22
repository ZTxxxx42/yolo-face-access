"""应用层：用例编排与端口（Protocol）定义。

职责：定义仓储、媒体存储、人脸检测/对齐/特征提取、活体、跟踪器、执行器、Clock 等端口，
编排单帧流水线、人脸注册、人员与权限、事件查询/导出、保留期清理、管理员认证等用例。

依赖约束：只 import ``face_access.domain`` 与自身；禁止 import fastapi、sqlalchemy、cv2、
onnxruntime、httpx、alembic 等框架与基础设施实现。
"""
