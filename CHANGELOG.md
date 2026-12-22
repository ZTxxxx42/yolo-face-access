# 变更记录（Changelog）

本文件记录 **YOLO 门禁人脸识别系统（yolo-face-access）** 的所有重要变更。

格式基于 [Keep a Changelog 1.1.0](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### Added

- **系统设计文档 v1.0**（`docs/DESIGN.md`）：完成需求追问与设计确认，覆盖目标与非目标、系统架构、核心数据流、领域模型与数据库设计、关键规则与边界用例、接口清单、配置项、模型资产、非功能设计、测试策略与里程碑 M0 ~ M7。
- **领域术语表**（`GLOSSARY.md`）：统一规范术语及应避免的同义词，覆盖人脸检测、人脸识别、人脸底库、人脸模板、通行权限、通行决策、通行事件、抓拍图、跟踪轨迹、冷却时间、推理服务、Web 管理服务等。
- **架构决策记录 ADR-0001 ~ ADR-0006**（`docs/adr/`）：
  - ADR-0001：推理统一走 ONNX Runtime，目标边缘平台保持可移植
  - ADR-0002：人脸检测与身份识别分离：YOLO 检测 + 独立 ArcFace 特征模型
  - ADR-0003：第一版不做活体检测与硬件开门控制，仅预留接口
  - ADR-0004：运行时拆为推理服务与 Web 管理服务两个进程
  - ADR-0005：目标跟踪以纯 NumPy 实现 ByteTrack 核心算法
  - ADR-0006：模型权重不入库，仓库代码 MIT，接受候选权重的许可边界
- **架构图表 draw.io 源文件**（`docs/diagrams/`）：系统架构图、识别流水线流程图、人脸注册流程图、端到端时序图、数据保留清理流程图、ER 图，共 6 张，与设计文档 Mermaid 预览一一对应。
- **仓库初始骨架**：MIT 许可证（`LICENSE`）、项目说明（`README.md`）、`.gitignore`（忽略本地配置、密钥、数据目录、模型权重与前端构建产物）、协作指南（`CONTRIBUTING.md`）。
- **M0 工程骨架**：
  - `pyproject.toml` + `uv.lock` + `.python-version`（Python 3.14）；互斥 extra `cpu` / `gpu`，可选 `hungarian` / `export`，dev 依赖组（pytest、ruff、import-linter、mypy）。
  - 配置加载与校验（`infrastructure/config.py`）：YAML + `FACE_ACCESS__` 环境变量覆盖、逐项中文错误、路径解析、脱敏摘要；`config/config.example.yaml` 全量模板。
  - 结构化日志（`infrastructure/logging_setup.py`）：JSON / 文本格式、轮转文件、日志脱敏。
  - 入口 `python -m face_access.web|inference --check-config`。
  - Alembic 初始空迁移（`0001_initial`），`migrations/env.py` 从应用配置读取数据库路径。
  - `models/manifest.example.json` 模型清单模板。
  - import-linter 7 条分层依赖契约、pytest/ruff/mypy 配置与 106 个单元测试。
  - GitHub Actions CI（ruff、lint-imports、pytest）与 `deploy/` systemd unit / 环境变量示例。
- **M1 领域核心与跟踪**：
  - 领域层 `domain/`（纯逻辑、无 I/O、时钟注入）：人员实体、通行权限（有效期 + 按星期时段 + 跨午夜 + 时区）、开放集 1:N 匹配、通行决策与原因码优先级、去重（轨迹标志 + 冷却表）、人脸质量校验、保留期截止计算。
  - 纯 NumPy ByteTrack 跟踪器（`infrastructure/tracking/`）：8 维卡尔曼滤波、IoU 贪心/可选匈牙利匹配、高分低分两阶段匹配、轨迹确认与丢失缓冲。
  - `scripts/demo_decision.py` 通行决策演示脚本；领域与跟踪单元测试 227 项。
- **M2 存储与媒体**：
  - Alembic 迁移 `0002_core_schema`：7 张表（person、access_schedule、face_template、access_event、admin_user、admin_session、gallery_state）及索引、CHECK、外键与初始版本行。
  - SQLAlchemy 2.0 引擎（WAL、`busy_timeout`、外键强制）与仓储（写冲突 3 次退避重试、底库版本同事务递增、人员禁止物理删除）。
  - 应用端口 Protocol 与 DTO（`application/ports.py`）。
  - 本地媒体存储（路径安全、原子写）与图片编解码（解压炸弹防护、JPEG 编码、缩放、拉普拉斯方差）。
  - 集成测试 121 项（迁移、引擎、仓储、媒体、编解码、embedding）。

### Changed

- 暂无。

### Fixed

- 暂无。
