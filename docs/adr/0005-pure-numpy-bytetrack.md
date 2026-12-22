# 目标跟踪以纯 NumPy 实现 ByteTrack 核心算法

为在**通行事件**去重中使用 ByteTrack 级别跟踪，同时保持 ADR-0001 "运行时只用 ONNX Runtime、不引入 PyTorch"的约束，跟踪器以纯 NumPy（必要时辅以 SciPy 的匈牙利分配，或纯 NumPy 贪心匹配）自行实现 ByteTrack 核心：卡尔曼滤波预测、高/低置信度两阶段 IoU 匹配、轨迹生命周期管理。

## Considered Options

- ultralytics 的 BYTETracker：成熟，但强制引入 PyTorch 运行时依赖，违背 ADR-0001。
- 轻量 IoU 跟踪：更简单，但遮挡与短暂丢失下轨迹连续性较差。
