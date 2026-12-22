# YOLO 门禁人脸识别系统（yolo-face-access）

> **用途声明**：本项目仅用于个人学习与工程实践（非商业用途）。仓库代码采用 MIT 许可；所使用的人脸检测 / 识别模型权重**不随仓库分发**，其许可可能包含 AGPL-3.0 或非商业条款，使用前请自行核实，详见 [ADR-0006](docs/adr/0006-model-weights-license.md)。

在边缘设备上运行的**门禁人脸识别系统**：接入 IPC 摄像头（RTSP）实时视频与单张图片，完成人脸检测、1:N 身份识别、通行决策、通行记录与人员管理，以无人值守后台服务运行。

## 文档

| 文档 | 说明 |
| --- | --- |
| [docs/DESIGN.md](docs/DESIGN.md) | 系统设计文档（v1.0，已确认） |
| [docs/MODEL_WEIGHTS.md](docs/MODEL_WEIGHTS.md) | 模型权重下载、清单填写与校验指引 |
| [GLOSSARY.md](GLOSSARY.md) | 领域术语表（规范用语） |
| [docs/adr/](docs/adr/) | 架构决策记录（ADR-0001 ~ ADR-0006） |
| [docs/diagrams/](docs/diagrams/) | 架构 / 流程 / 时序 / ER 图（.drawio 源文件） |

## 核心特性

- **检测与识别分离**：YOLO 负责人脸检测与五点关键点，独立轻量 ArcFace 类特征模型负责人脸识别（开放集 1:N）。
- **多帧确认去重**：纯 NumPy 实现 ByteTrack（卡尔曼滤波 + 两阶段 IoU 匹配），同一轨迹只触发一次通行事件，并有身份冷却时间兜底。
- **通行权限**：有效期（起止日期）+ 按星期设置每日允许时段（支持跨午夜），设备本地时区。
- **逐脸记录 + 整帧门控**：仅当画面中恰有唯一已登记且权限通过的人员才判定为允许通行，其余情况记录拒绝原因码。
- **双进程运行时**：推理服务独占摄像头（仅绑定 `127.0.0.1:8100`）；Web 管理服务（`0.0.0.0:8000`）提供 API 与 Vue 3 SPA，二者共享 SQLite（WAL）与媒体目录。
- **数据保留**：每日定时清理过期通行事件与抓拍图；人员禁止物理删除，只能停用。

## 已知边界（第一版范围）

- 不做活体检测（已预留 `LivenessChecker` 接口），照片/视频回放可能通过识别。
- 不直接驱动电锁/韦根等开门硬件（已预留 `AccessActuator` 接口）。
- 仅适用于受信任局域网，默认 HTTP，不面向公网暴露。
- 社区权重在自有数据上的准确率有限，阈值需校准。

## 开发状态

项目按 [docs/DESIGN.md](docs/DESIGN.md) 第 10 章的里程碑 M0 ~ M7 推进实现中：

- [x] 需求追问与设计确认（DESIGN v1.0、ADR 0001~0006、GLOSSARY）
- [x] M0 工程骨架
- [x] M1 领域核心
- [x] M2 存储与媒体
- [x] M3 推理引擎与流水线
- [x] M4 推理服务进程
- [x] M5 Web 管理服务
- [x] M6 前端 SPA
- [ ] M7 联调与生产化

前端依赖安装、开发、构建、单元测试与 Playwright E2E 的运行命令见 [CONTRIBUTING.md](CONTRIBUTING.md) 第 3 节。

## 模型权重

模型权重不随仓库分发。请先阅读 [ADR-0006](docs/adr/0006-model-weights-license.md) 了解许可边界，再按 [docs/MODEL_WEIGHTS.md](docs/MODEL_WEIGHTS.md) 下载权重、计算 `size_bytes` 与 `sha256`、填写 `models/manifest.json` 并校验（`uv run pytest -m models tests/unit/inference/test_models_smoke.py -v`）。`models/*.onnx`、`models/manifest.json` 与 `config/config.yaml` 均不入库，请勿提交。

## 许可

代码以 [MIT License](LICENSE) 发布；模型权重不包含在本仓库内，受其各自许可约束。
