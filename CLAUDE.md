# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概览

边缘门禁人脸识别系统（1:N 身份识别 + 通行记录 + 人员管理），双进程（推理服务 + Web 管理服务）共享 SQLite 与本地媒体目录。设计基线是 `docs/DESIGN.md`（v1.0，冲突时以设计文档为准），领域术语以 `GLOSSARY.md` 为准。第一版明确不做活体检测与硬件开门控制（ADR-0003）。模型权重与本地配置不入库（ADR-0006）。

## 常用命令

后端（仓库根目录，uv 管理依赖与 Python）：

```bash
uv sync --extra cpu                 # 推理运行时与 --extra gpu 互斥；切换前先删 .venv/
uv run pytest -q                    # 全量测试（不依赖摄像头、权重、网络）
uv run pytest tests/unit/test_config.py::test_name -q   # 单个测试
uv run pytest -m models             # 真实权重冒烟测试；无 models/manifest.json 时自动跳过，CI 不跑
uv run ruff check .                 # 提交前必须通过
uv run lint-imports                 # 分层依赖契约（pyproject.toml [tool.importlinter]，7 条）
uv run mypy
uv run python scripts/verify_models.py [--config PATH] [--runtime]
uv run python scripts/evaluate_recognition.py {lfw-verify,open-set,benchmark} --dataset-dir DIR [--config PATH] [--json-out PATH]   # 离线评测（口径与结果见 docs/EVALUATION.md）；benchmark 默认 CPU / GPU 两组 EP
uv run python -m face_access.inference --check-config [--config PATH]
uv run python -m face_access.web --check-config [--config PATH]
uv run python -m face_access.web          # 先启动：独占 Alembic 迁移与管理员初始化
uv run python -m face_access.inference    # 后启动：仅绑定 127.0.0.1:8100，校验 schema 版本与模型清单
```

前端（`frontend/`，Vue 3 + Vite + TypeScript + Element Plus）：

```bash
npm ci
npm run dev                         # Vite 将 /api 代理到 Web 管理服务
npm run build                       # vue-tsc --noEmit && vite build → frontend/dist
npm test                            # Vitest + happy-dom
npm run test:e2e                    # Playwright；首次需 npx playwright install chromium
```

CI（`.github/workflows/ci.yml`）两个 job：后端 Python 3.12 跑 `ruff check`、`lint-imports`、`pytest -q`；前端 Node 22 跑 `npm run build`、`npm test`、`npm run test:e2e`。注意：CI 不跑 `ruff format --check`，全库存在既有未格式化文件，不要顺手做全库格式化。

## 架构与分层铁律

六边形（端口适配器）分层，依赖方向由 import-linter 强制，`lint-imports` 失败不得提交：

- `face_access.domain`：纯 Python + numpy，无 I/O、无时钟（`Clock` 端口注入）、无框架。通行权限、开放集匹配、决策原因码优先级、质量规则、冷却去重、保留期计算等业务规则全部写在这里。
- `face_access.application`：用例编排与端口 Protocol（`ports.py`、`services/`）；禁止 fastapi/sqlalchemy/cv2/onnxruntime/httpx/yaml/pydantic 等。
- `face_access.infrastructure`：端口实现（`db/` SQLAlchemy+Alembic 仓储、`media/` 本地媒体、`vision/` ONNX 会话与清单校验、`tracking/`、`capture/` 帧源、`auth/` Argon2id 与会话、`config.py`、`logging_setup.py`、`inference_client.py`）；不依赖 `inference`/`web`。
- `face_access.inference` 与 `face_access.web`：组装根，唯一允许同时 import 各层的入口；二者互不依赖（双进程隔离）。Web 路由只做 HTTP 编解码并调用应用服务，不写业务规则。

依赖铁律细化在 `pyproject.toml` 的 `[tool.importlinter]`，新增/调整模块时同步维护契约。

## 运行时关键机制

- **双进程共享**：Web 是唯一执行 Alembic 迁移与首次管理员初始化的进程；推理进程启动时只校验 `EXPECTED_SCHEMA_VERSION` 与模型清单，不迁移。推理内部 HTTP（`/internal/*`）无鉴权但启动强制只允许绑定 `127.0.0.1`。Web 通过 `infrastructure/inference_client.py` 调用内部接口（人脸特征提取、抓拍、底库重载通知、预览透传）。
- **底库（Gallery）**：人脸模板向量存 SQLite；写入/删除在同一事务内递增 `gallery_state.version`。推理进程的 `GalleryManager` 轮询版本号并原子替换不可变快照，重载失败保留旧快照并标记 stale。模板绑定 `embedder_version = "<id>:<sha256[:12]>"`，换特征模型后旧模板自动不参与匹配（属破坏性升级，需重新注册）。
- **推理流水线**（`inference/pipeline.py`）：检测（YOLO 人脸 + 5 关键点）→ 纯 NumPy ByteTrack 跟踪 → 质量门控 → 5 点对齐 112×112 → ArcFace 类 512 维 L2 归一化向量 → 与底库快照算余弦相似度，取 top1 与 `recognition.similarity_threshold` 比较（可选 `ambiguity_margin` 歧义拒绝）→ 通行决策（整帧门控：画面中恰有唯一已登记且权限通过的人员才 allowed）→ 去重（轨迹标志 + 冷却表）→ 抓拍/事件落库 → 执行器（当前为 noop）→ 预览发布。同一轨迹在 `recognition.interval_ms` 内复用上次识别结果。
- **模型清单**：`models/manifest.json` 由部署者本地生成（模板 `models/manifest.example.json`，指引 `docs/MODEL_WEIGHTS.md`），校验 sha256、size、输入输出签名与试跑；ExecutionProvider 按 `models.providers_priority` 逐级回退（默认 CUDA → CPU；仅在配置的 EP 均不可用或会话创建失败时回退，缺 cuDNN 运行库时 CUDA 会话可创建但首次推理失败，转为 `ModelLoadError` 启动失败而非回退）。运行时依赖禁止包含 torch/ultralytics。
- **配置**：`config/config.yaml`（不入库，模板 `config/config.example.yaml`）+ 环境变量 `FACE_ACCESS__`（双下划线分层，JSON 写列表）覆盖，优先级 环境变量 > YAML > 默认值；未知键校验失败；相对路径相对配置文件所在目录解析。敏感项（`admin.initial_password`、RTSP URL）只经环境变量提供；日志与配置摘要会自动脱敏。初始口令策略：未提供、< 10 字符或为示例占位值时 Web 拒绝启动（fail-closed）。
- **Web 安全边界**：会话 Cookie（HttpOnly、SameSite=Lax）+ 首次强制改密 + 登录限流；`/api` 变更请求要求同源 `Origin`/`Referer` 匹配 Host（手工测试 `POST /api/auth/login` 等需带同源 `Origin` 头）；上传走 `web/body.py` 分块限长与 `web/multipart.py`；静态托管 `web/static.py` 防路径穿越；访问日志不记 query/body/Cookie。
- **数据**：SQLite WAL，7 张表，人员禁止物理删除（仅停用）；保留期清理每日按 `retention.cleanup_time` 删除过期事件与抓拍图（含孤儿文件）。`app.timezone` 控制本地时区。

## 约定与红线

- **绝不提交**：`models/*.onnx`、`models/*.pt`、`models/manifest.json`、`config/config.yaml`、`.env`、`data/`、数据库文件、真实人员照片/抓拍图、权重或任何真实口令/RTSP 凭据；示例文件只写占位值。
- **测试**：`tests/unit`（纯逻辑，FakeClock/假端口）、`tests/integration`（临时 SQLite、假模型）、`tests/e2e`；前端 `frontend/e2e` 用 `page.route` mock 全部 `/api/**`，不依赖后端与权重。单元测试不得依赖摄像头、真实权重或网络。
- **文档**：使用 `GLOSSARY.md` 规范术语（如"人脸底库""人脸注册"）；用户可见变更记入 `CHANGELOG.md`（Keep a Changelog，未发布变更放 `[Unreleased]`）；架构/关键技术决策变化先更新 ADR 再同步 `docs/DESIGN.md`（图表源文件在 `docs/diagrams/`）。
- **提交**：Conventional Commits + 简体中文说明（如 `feat(domain): ...`）。
- **Windows 开发机**：git 的 `LF will be replaced by CRLF` 提示属正常现象；部署目标是 Linux + systemd（`deploy/systemd/`，操作步骤见 `README.md`“部署与运维”）。本机启用 GPU（`uv sync --extra gpu` + `onnxruntime-gpu` 1.32.0）时，运行前需把仓库外的 CUDA 13 / cuDNN 9 运行库目录前置到 `PATH`：PowerShell `$env:PATH = "C:\Users\<用户名>\AppData\Local\face-access\cuda13\bin;" + $env:PATH`，Git Bash `export PATH="/c/Users/<用户名>/AppData/Local/face-access/cuda13/bin:$PATH"`（实测步骤见 `docs/MODEL_WEIGHTS.md` 7.1.1 节）。缺失 cuDNN 不会回退 CPU，推理服务会在首次推理校验时以 `ModelLoadError` 启动失败。
