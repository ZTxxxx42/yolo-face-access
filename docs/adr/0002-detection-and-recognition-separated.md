# 人脸检测与身份识别分离：YOLO 检测 + 独立 ArcFace 特征模型

YOLO 只负责**人脸检测**，使用人脸专用权重（yolov8n-face / yolo11n-face）；身份识别由独立的轻量 ArcFace 类人脸特征模型完成，经五点关键点对齐后提取特征向量，与**人脸底库**做余弦相似度最近邻比对，采用开放集策略（低于阈值判为陌生人）。

## Considered Options

- 使用 InsightFace 一体化方案（SCRFD + ArcFace）：更省事，但检测部分不再是 YOLO，且流水线成为黑盒。
- 只用 YOLO：无法完成“这是谁”的身份识别，不满足门禁场景。
