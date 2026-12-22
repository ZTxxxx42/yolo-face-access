"""yolo-face-access：边缘门禁人脸识别系统。

代码按"模块化单体 + 端口适配器"分为五层（依赖方向由 import-linter 强制，见 DESIGN 2.3）：

- ``face_access.domain``：纯领域规则（实体、通行权限、开放集匹配、通行决策、去重、质量、保留期），
  不接触数据库、文件与时钟；
- ``face_access.application``：用例编排与端口（Protocol）定义，不依赖 Web/数据库/推理框架；
- ``face_access.infrastructure``：端口实现（配置、日志、SQLite 仓储、媒体存储、ONNX 推理等）；
- ``face_access.inference``：推理服务组装根（独占摄像头，本机内部 HTTP）；
- ``face_access.web``：Web 管理服务组装根（管理员鉴权、业务管理、托管前端）。
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
