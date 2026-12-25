# 变更记录（Changelog）

本文件记录 **YOLO 门禁人脸识别系统（yolo-face-access）** 的所有重要变更。

格式基于 [Keep a Changelog 1.1.0](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### Added

- **离线人脸识别评测脚本**（`scripts/evaluate_recognition.py`）：三种模式——`lfw-verify`（LFW 1:1 验证，含 10 折交叉验证与 EER）、`open-set`（开放集 1:N，确定性切分与可复现 `split_hash`，同一查询集对照运行时质量门控与跳过门控两口径，输出 TAR / FRR / FAR / 误识别率 / Rank-1、分数分布、阈值扫描表与误接受优先的推荐阈值）、`benchmark`（CPU / GPU 性能基准）；检测、对齐与特征提取复用运行时链路，只读本地数据集目录，支持 `--json-out` 与 `--split-out`；新增 50 个单元测试（`tests/unit/test_evaluate_recognition_script.py`）。
- **离线评测记录**（`docs/EVALUATION.md`）：评测环境与模型版本、LFW 数据集来源与许可、三种模式口径与指标定义、可复现命令、LFW 1:1（质量门控开/关）、开放集 1:N（每身份注册 1 张 / 3 张，两口径对照）、CPU / GPU（RTX 4060）性能基准结果，以及本机 USB 摄像头端到端功能验证（CPU 路径，5.4 节）、解读与局限。
- **GPU 路径实测**：Windows 11 + NVIDIA GeForce RTX 4060 Laptop GPU（8 GB）+ `onnxruntime-gpu` 1.32.0（CUDA 13.0 / cuDNN 9 构建）实测启用 `CUDAExecutionProvider`，`benchmark` 合计耗时约 12.6 ms/张（CPU 约 119.5 ms/张，约 9.5 倍加速）；安装与验证步骤见 `docs/MODEL_WEIGHTS.md` 7.1.1 节。
- **本机端到端功能验证（USB 摄像头，CPU 路径）**：Windows 11 + 内置 USB 摄像头（1280×720）下，Web 管理服务与推理服务双进程完成登录改密、摄像头取流、抓拍注册、`allowed`、停用后 `denied/person_disabled`、恢复启用的完整链路，SQLite、媒体文件与 `/api/events` 逐项一致；实测同一人相似度在 0.4094~0.9529 间波动，`0.45` 阈值存在误拒风险，640×480 画面人脸不足 80 px 会被质量门控拒绝；记录见 `docs/EVALUATION.md` 5.4 节。
- **业务流程演示指南（`docs/DEMO_GUIDE.md`，非技术人员版）**：面向非技术演示者，覆盖演示前准备（含系统就绪判据：推理服务在线、帧源采集中、底库已同步）与业务主线速览，以及登录与首次改密、陌生人拒绝、新建人员、摄像头抓拍注册（含人脸质量校验）、本人通行、停用/启用、通行记录查询与导出 CSV 的分幕脚本（含“多人同框”“非通行时段”可选环节），并附常见问题、演示后恢复现场与术语对照；`README.md` 文档索引同步收录。

### Changed

- `docs/DESIGN.md` 5.10 节由“阈值校准流程”更新为“离线评测与阈值校准流程”，接入 `scripts/evaluate_recognition.py` 三种模式、推荐阈值规则与门禁样本校准步骤；`docs/DESIGN.md` 仓库结构、5.1 节默认阈值说明与 `README.md` 中的同类描述同步更新。
- `README.md` 增加“评测与性能基准”入口与 `docs/EVALUATION.md` 文档索引；GPU 组配置与已知边界说明按实测行为修正；开发状态中 GPU 路径实测移出待真机验证项，补充本机 USB 摄像头端到端验证（CPU 路径），待真机验证项增加 GPU 端到端验证；已知边界补充 `0.45` 阈值在 USB 摄像头实测下的误拒风险。
- `docs/MODEL_WEIGHTS.md` 6.5 节与第 7 章补充 GPU（RTX 4060）实测记录、CUDA 13 / cuDNN 9 运行库安装与 `PATH` 前置步骤，以及缺失 cuDNN 时的真实行为。
- `CLAUDE.md` 补充离线评测命令与 Windows GPU 环境提示。

### Fixed

- 修复人员详情页（`/persons/:id`）打开后一直停在骨架屏的问题：`PersonDetailView.vue` 的 `watch(..., { immediate: true })` 在 `regError` / `regResult` 声明前同步执行，触发暂时性死区 `ReferenceError` 导致组件初始化失败；已调整声明顺序，并补充人员详情页 Playwright 端到端用例（覆盖从列表进入、刷新、人脸模板与缩略图渲染，以及同类初始化错误检测）。
- 修正文档中 GPU 启用行为的描述：缺失 cuDNN 等运行库时不会静默回退 CPU，而是 CUDA 会话创建成功、首次推理失败并转为 `ModelLoadError` 使推理服务启动失败；仅配置的 EP 均不可用或会话创建阶段失败时才回退 CPU。
- 修正 `lfw-verify` 10 折交叉验证分折未按 `pairs.txt` 每折连续分块（每折 300 对同人 + 300 对异人）划分的问题：初版公式使第 1~9 折仅含单一类别、第 10 折吞掉大部分配对；已改为与 LFW 官方 View 2 分组一致的分折 `(index // (2 * per_fold)) % fold_count + 1`，补回归单测（单元测试 46 → 50 个，含审查修正的异常兜底与 N/A 展示用例），重跑后更新 `docs/EVALUATION.md` 5.2 节交叉验证数字（配置阈值下的准确率、EER 与阈值扫描表不变）。

## [1.0.0] - 2026-12-22

首个正式版本，覆盖里程碑 M0 ~ M7 的软件部分；真实 RTSP/IPC 摄像头联调、RTX 4060 GPU 路径实测、真实门禁样本阈值校准与真实 Linux 目标机 systemd 启动验证等真机项由 [issue #13](https://github.com/ZTxxxx42/yolo-face-access/issues/13) 跟踪。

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
- **M3 推理引擎与流水线**：
  - ONNX Runtime 会话封装与执行器选择（CUDA → CPU 回退），模型清单校验（文件存在、大小、sha256、输入输出签名、试跑与预热），`embedder_version = "<id>:<sha256[:12]>"`。
  - YOLO 人脸检测器（letterbox、多布局输出解析、NMS、五点关键点）、五点相似变换对齐（112×112）、ArcFace 类特征提取（预处理 + L2 归一化）。
  - 纯 NumPy ByteTrack 跟踪接入的单帧流水线 `FramePipeline`：检测 → 跟踪 → 质量门控 → 识别（按 `recognition.interval_ms` 复用）→ 通行决策 → 去重 → 抓拍与事件落库 → 执行器 → 预览发布；过期帧丢弃、连续异常降级、统计与健康状态。
  - 底库快照 `GalleryManager`：按 `gallery_state.version` 不可变快照原子重载，失败保留旧快照并标记 `stale`，支持后台轮询兜底。
  - 帧源：`FrameHub` 帧交换区、RTSP/USB（FFmpeg 低延迟选项、指数退避重连、URL 凭据脱敏）、本地文件/图片序列帧源。
  - 标注渲染与预览/抓拍 JPEG 输出、活体与开门执行器的 noop 实现与配置守卫（启用非 noop 时拒绝启动）。
  - 推理模块单元测试 634 项（检测/对齐/嵌入/清单/流水线/底库/采集/标注），另有 3 项真实权重冒烟测试在缺少权重时自动跳过。
- **M4 推理服务进程**：
  - 组装根 `python -m face_access.inference`：配置校验、只允许绑定 `127.0.0.1`、数据库结构版本校验（不执行迁移）、模型加载、底库初始化失败重试、采集/流水线/底库轮询/HTTP 四线程监督、优雅关闭与退出码约定。
  - 内部 HTTP API（FastAPI + uvicorn）：`GET /internal/health`、`GET /internal/gallery/status`、`POST /internal/gallery/reload`、`POST /internal/faces/extract`、`POST /internal/faces/capture`、`GET /internal/preview/frame`、`GET /internal/preview.mjpg`（MJPEG，支持标注/原始流与占位帧）；统一错误信封与中文消息；禁用文档端点。
  - 单元测试 102 项与端到端集成测试 4 项（真实 SQLite + Alembic + 目录帧源 + uvicorn + Web 推理客户端对齐 + 启动失败路径）。
- **M5 Web 管理服务**：
  - 应用服务层 `application/services/`（纯用例、无框架依赖）：认证、人员、人脸模板、通行事件、保留期清理、系统状态、底库重载通知。
  - Web 层 `web/`（FastAPI）：`python -m face_access.web` 启动（自动执行 Alembic 迁移并校验版本、首次启动初始化管理员）；Argon2id 口令与会话 Cookie（HttpOnly、SameSite=Lax、空闲超时）；登录失败限流；强制首次改密；同源校验、Content-Type 校验、请求体流式上限、安全响应头与 `X-Request-Id`；统一错误信封。
  - REST API：认证 `/api/auth/*`、人员 `/api/persons*`（禁止删除，返回 405）、人脸模板上传/抓拍注册/图片读取/删除（质量校验与错误码映射）、通行事件查询/详情/CSV 导出（公式注入防护、导出审计）/抓拍图、实时预览透传 `/api/preview/frame|stream`、系统状态 `/api/system/status`、健康检查 `/api/healthz`；静态托管 Vue SPA（缺失时优雅降级）。
  - 保留期调度器（启动后首次 + 每日本地 `retention.cleanup_time`）、媒体维护与孤儿文件清理、HTTP 推理内部客户端。
  - 单元与集成测试 427 项。
- **M6 前端管理后台 SPA**（`frontend/`，Vue 3 + Vite + TypeScript + Element Plus）：
  - 登录与强制改密、路由守卫、统一 API 封装与错误信封中文提示。
  - 实时预览页（MJPEG 透传、自动重连、暂停/继续与标注切换）、人员管理（搜索/筛选/分页、新建/编辑、通行时段编辑、启停用、详情与人脸模板缩略图/上传注册/摄像头抓拍注册/删除）、通行记录（多条件筛选、分页排序、详情与抓拍大图、CSV 导出）、系统状态（Web 与保留期摘要、推理健康防御性展示、定时刷新）。
  - 统一设计令牌与响应式布局；Vitest 单元/组件测试 11 个文件 121 个用例。
- **模型权重下载与配置指引**（`docs/MODEL_WEIGHTS.md`）：权重不入库与许可警示、检测/特征模型规格、`manifest.json` 逐字段说明与 `sha256` 计算命令、启动校验与真实权重冒烟测试触发方式、可选 GPU（`uv sync --extra gpu`）说明。
- **前端按需引入与端到端测试**（issue #10）：
  - Element Plus 改为按需自动引入（`unplugin-vue-components` / `unplugin-auto-import` + `ElementPlusResolver`，生成 `auto-imports.d.ts` / `components.d.ts` 入库），移除全量组件注册与全量样式；首屏 JS 由约 1070 kB（gzip 约 340 kB）降至约 255 kB（gzip 96 kB），重型组件按路由懒加载。
  - Playwright E2E 测试（`frontend/e2e/`，11 个场景：登录/强制改密、人员启停用、事件筛选与导出失败、系统状态手动清理与冲突提示），mock `/api/**`，不依赖后端、数据库与模型权重；`npm run test:e2e` 先构建再用 `vite preview` 托管。
  - CI 新增 `frontend` job（Node 22 LTS：`npm ci` → 构建与类型检查 → Vitest → Playwright Chromium E2E，失败上传报告与产物）。
- **系统清理手动触发与模板上限配置**（issue #12）：
  - 配置项 `web.max_templates_per_person`（默认 20，范围 1 ~ 200）控制单个人员最多人脸模板数，超出返回 409 `template_limit_reached`。
  - 新端点 `POST /api/system/retention/run`：需登录与同源校验，立即执行一次保留期清理并返回与 `/api/system/status` 中 `last_summary` 同形的摘要；已有清理在运行时返回 409 `retention_already_running`（不阻塞事件循环）。
  - 前端系统状态页新增“立即清理”按钮（二次确认、请求期间禁用、成功展示中文清理摘要并刷新状态、冲突与失败中文提示），新增 Vitest 组件测试 5 项与 Playwright E2E 2 项（前端测试 12 个文件 127 个用例）。
- **非 ASCII 视频路径兜底**（issue #11）：本地视频文件在 OpenCV 直接打开失败且路径含非 ASCII 字符（或位于 Windows）时，依次尝试 Windows 8.3 短路径、复制到 ASCII 临时目录后打开，用后清理临时文件；全部失败给出中文原因与建议。
- **模型文件离线校验脚本 `scripts/verify_models.py`**（issue #13）：
  - 命令 `uv run python scripts/verify_models.py [--config PATH] [--runtime]`：默认离线校验 `models/manifest.json` 的 schema、权重文件存在性/大小/sha256，以及清单输入尺寸与配置 `models.detector.input_size` / `models.embedder.input_size` 是否一致；`--runtime` 额外创建 ONNX Runtime 会话并校验输入输出名称、形状与试跑输出维度。
  - 成功退出码 0 并在 stdout 打印中文摘要，失败退出码 1 并在 stderr 打印中文错误；不依赖摄像头、数据库与 Web 服务。
- **真实权重端到端实测记录**（issue #13，结论写入 `docs/MODEL_WEIGHTS.md` 6.5 节）：
  - 环境：Windows 11、CPython 3.14.11、onnxruntime 1.32.0（CPU）、OpenCV 5.1.0；实测权重与 `models/manifest.json` 均不入库，文档不提供权重下载直链。
  - 真实权重冒烟测试 `uv run pytest -m models tests/unit/inference/test_models_smoke.py -v` 由 skip 变为 **3 passed**。
  - 本地文件源 + 真实 SQLite/Alembic + Web/推理双进程 HTTP 联调走通：注册（201，约 205 ms）前陌生人 `denied`，注册后底库自动重载并匹配为 `allowed`（similarity 0.9849）、抓拍快照返回 JPEG；`/api/system/status` 返回推理可达且模型 id / sha256 前缀 / EP 正确。
  - CPU 性能（606×517 人像，640 输入）：detect 均值约 102 ms、embed 均值约 19.7 ms、detect+align+embed 均值约 122 ms（p95 约 159 ms），可满足 `detect_fps: 5`（200 ms 预算）；10 fps 文件源按 `detect_fps` 丢帧属预期。
  - 小样本余弦阈值交叉验证：正样本代理最小 0.9652、负样本最大 0.1713，默认阈值 0.45 位于间隙内；样本量小且正样本为同图扰动，**仍需真机样本校准**。
  - 未完成项：真实 RTSP/IPC 摄像头联调（本机无设备）与 RTX 4060 GPU 路径未实测，保留待办/可选步骤。

### Changed

- 质量拒绝码映射收敛到领域层 `domain.enums.api_quality_code()`（唯一映射源，`low_det_score` → `low_detection_score`，其余直通），Web 应用服务与推理内部接口共用，并补齐全量枚举测试（issue #5）。
- 配置校验新增 `tracking.matcher='hungarian'` 的 scipy 依赖检查：缺失时启动/`--check-config` 直接报中文错误并提示 `uv sync --extra hungarian`（issue #7）。
- 修正 DESIGN 5.2 等处 ByteTrack 丢失轨迹删除边界措辞，与实现及测试对齐（丢失 1..30 帧保留，第 31 帧仍未匹配才删除，issue #4）。
- 模型与协作文档更新（issue #13、#6 文档部分）：`docs/MODEL_WEIGHTS.md` 开头说明改为“候选权重需自行核实 + 2026-12-22 本机实测记录作为参考”，6.2 节改为 `scripts/verify_models.py` 离线校验脚本用法并保留真实权重冒烟测试，新增 6.5 节记录实测参考清单配置与结果（含局限说明），第 7 章补充 GPU 路径尚未实测的说明；`CONTRIBUTING.md` 常用命令表补充 `verify_models.py` 的 `--config` / `--runtime` 用法与退出码约定；`docs/DESIGN.md` 8 章说明补充实测参考指向。
- 部署与运维文档（issue #6）：`README.md` 新增“部署与运维”章节（目标主机目录/权限与服务用户 `faceaccess`、`/var/lib/face-access` 属主、env 文件 600 权限与初始口令移除、Web 先于推理的启动与升级顺序、GPU 组配置、常见运维命令、保留期清理、健康检查、时区与备份），文档索引补充 `deploy/`；`docs/DESIGN.md` 2.5 节目录树补充 `frontend/dist/` 与集中部署绝对路径说明，9.6 节升级顺序改为先停推理后 Web、先启 Web 确认 `/api/healthz` 再启推理。

### Fixed

- 初始管理员口令校验补齐并与部署文档承诺对齐：配置加载与首次初始化均拒绝长度不足 10 字符的口令及示例占位口令 `change-me-before-first-start`；`deploy/face-access.env.example` 与 `docs/DESIGN.md` 示例中的初始口令改为注释行，未实际配置时 Web 服务按约定拒绝启动（fail-closed，发布前安全审查 M1/L1）。
- Web 推理内部客户端禁用 httpx 环境代理（`trust_env=False`），避免 Windows 系统代理或 `HTTP_PROXY` 把发往 `127.0.0.1:8100` 的请求转发到代理导致 502。
- 预览流透传 `annotated=false` 时显式传 `annotated=0`，与服务端原始帧流保持一致。
