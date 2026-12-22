# 推理统一走 ONNX Runtime，目标边缘平台保持可移植

项目目标是边缘设备上的门禁人脸识别，但具体板卡尚未定型（候选 Jetson Orin Nano、RK3588、x86 迷你主机）。为避免绑定任一推理栈（TensorRT / RKNN / OpenVINO），全部模型以 ONNX 格式交付，运行时统一使用 ONNX Runtime：开发机（Windows + RTX 4060）启用 CUDA Execution Provider 加速，目标设备根据平台选择对应 EP（CPU / TensorRT / OpenVINO），无 GPU 时自动回退 CPU。

## Considered Options

- PyTorch 直接推理：开发期最省事，但目标边缘设备通常无 PyTorch/CUDA 原生环境，且体积大。
- TensorRT / RKNN 直接部署：性能上限更高，但会把项目锁死在单一硬件厂商上。
