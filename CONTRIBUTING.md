# 参与贡献（CONTRIBUTING）

感谢关注 **YOLO 门禁人脸识别系统（yolo-face-access）**。本文是开发环境搭建与协作规范的操作指南，适用于所有参与开发、测试与文档编写的人员。

开始之前，建议先阅读：

- [README.md](README.md)：项目定位、核心特性与已知边界
- [docs/DESIGN.md](docs/DESIGN.md)：系统设计文档（v1.0），开发实现的唯一事实来源
- [GLOSSARY.md](GLOSSARY.md)：领域术语表，代码、文档、提交信息统一使用其中规范用语
- [docs/adr/](docs/adr/)：架构决策记录（ADR-0001 ~ ADR-0006）

> **用途声明**：本项目仅用于个人学习与工程实践（非商业用途）。仓库代码采用 MIT 许可；模型权重不随仓库分发，使用前须自行核实其许可，详见 [ADR-0006](docs/adr/0006-model-weights-license.md)。

---

## 1. 环境要求

| 工具 | 版本要求 | 说明 |
| --- | --- | --- |
| Python | ≥ 3.12（开发机 3.14） | 由 uv 管理，不要求系统全局安装 |
| [uv](https://docs.astral.sh/uv/) | 最新稳定版 | Python 版本、虚拟环境与依赖的唯一管理工具 |
| Node.js + npm | LTS 版本 | 仅 M6 前端（Vue 3 + Vite + TypeScript）需要 |
| Git | 任意近期版本 | 版本控制 |

平台约定：

- **开发机**：Windows 11（可直接用 PowerShell / 终端运行）。
- **部署目标**：Linux 边缘设备（systemd 托管两个服务，见 DESIGN 2.5）。
- 推理运行时通过 ONNX Runtime 的 ExecutionProvider 选择，代码中**不得出现平台/厂商条件分支**（ADR-0001）。

---

## 2. 安装与初始化

在仓库根目录执行：

```bash
uv sync
```

`uv sync` 安装基础开发依赖（含测试、lint、配置加载等）。推理运行时为**互斥二选一**，按本机环境再执行其中一条：

```bash
# 无 GPU 或仅需 CPU 推理
uv sync --extra cpu

# 开发机 GPU（CUDA / onnxruntime-gpu）
uv sync --extra gpu
```

> **互斥约束**：`onnxruntime`（CPU）与 `onnxruntime-gpu`（GPU）**不可同时安装在同一虚拟环境**。从 CPU 切换到 GPU（或反之）时，建议先删除 `.venv/` 再执行对应的 `uv sync --extra ...`。具体 extra 名称与依赖分组如有调整，**以 `pyproject.toml` 为准**。

可选 extra：

| extra | 内容 | 说明 |
| --- | --- | --- |
| `hungarian` | `scipy` | 启用 `tracking.matcher: hungarian` 时使用（启动时校验，缺失则配置校验失败）；默认纯 NumPy 贪心匹配，不安装 |
| `export` | PyTorch / Ultralytics 等 | **仅开发期**导出 ONNX 权重使用；运行时依赖**禁止**包含 PyTorch（ADR-0001） |

首次运行前的本地配置（生成文件均不入库）：

```bash
# 1. 复制示例配置并按需修改（config/config.yaml 已被 .gitignore 忽略）
cp config/config.example.yaml config/config.yaml

# 2. 首次启动 Web 管理服务前通过环境变量提供管理员初始口令（≥ 10 字符）
export FACE_ACCESS__ADMIN__INITIAL_PASSWORD='请自行设置强口令'

# 3. 将权重文件放入 models/ 并生成 models/manifest.json（见 DESIGN 第 8 章与 models/manifest.example.json）
```

---

## 3. 常用命令

以下命令均在仓库根目录执行；命令细节若与最终 `pyproject.toml` / 脚本略有差异，**以 `pyproject.toml` 为准**。

| 目的 | 命令 | 说明 |
| --- | --- | --- |
| 运行全部测试 | `uv run pytest -q` | 单元 + 集成 + 端到端（不依赖摄像头、模型权重、网络） |
| 模型冒烟测试 | `uv run pytest -m models` | 需本机放置真实权重与 `models/manifest.json`；**CI 不跑**，无权重时自动跳过 |
| 代码风格与静态检查 | `uv run ruff check .` | 提交前必须通过 |
| 分层依赖校验 | `uv run lint-imports` | 按 `pyproject.toml` 中的 import-linter 契约校验 DESIGN 2.3 的依赖铁律 |
| 配置检查 | `uv run python -m face_access.web --check-config` | 校验 YAML 与环境变量，给出清晰的配置错误并退出 |
| 启动 Web 管理服务（开发） | `uv run python -m face_access.web` | 默认 `0.0.0.0:8000`；负责数据库迁移与管理员初始化 |
| 启动推理服务（开发） | `uv run python -m face_access.inference` | 默认仅绑定 `127.0.0.1:8100`；独占摄像头与模型 |
| 模型文件离线校验 | `uv run python scripts/verify_models.py [--config PATH] [--runtime]` | 默认离线校验清单 schema、权重存在性/大小/sha256 与配置输入尺寸一致性；`--runtime` 额外做 ONNX Runtime 会话与输入输出签名校验。成功退出码 0 并在 stdout 打印中文摘要，失败退出码 1 并在 stderr 打印中文错误；需先放置权重并生成 `models/manifest.json` |
| 离线识别评测 | `uv run python scripts/evaluate_recognition.py {lfw-verify,open-set,benchmark} --dataset-dir DIR [--config PATH] [--json-out PATH]` | 分别做 LFW 1:1 验证、开放集 1:N 阈值扫描与 CPU/GPU 性能基准；数据集与 JSON 输出均放仓库外，口径与结果见 `docs/EVALUATION.md` |
| 前端依赖安装（M6） | `cd frontend && npm install` | 仅开发前端时需要 |
| 前端开发服务器（M6） | `cd frontend && npm run dev` | Vite 开发期将 `/api` 代理到 Web 管理服务 |
| 前端生产构建（M6） | `cd frontend && npm run build` | 先 `vue-tsc --noEmit` 类型检查；产物输出到 `frontend/dist`，由 Web 管理服务静态托管 |
| 前端单元测试（M6） | `cd frontend && npm test` | Vitest + happy-dom，不依赖后端与模型权重 |
| 前端 E2E（M6） | `cd frontend && npm run test:e2e` | Playwright 真实浏览器测试，见下方说明 |

前端 E2E（`frontend/e2e/`）首次运行前安装浏览器：`cd frontend && npx playwright install chromium`。`npm run test:e2e` 会先执行 `npm run build` 再用 `vite preview` 启动生产构建产物，用例通过 `page.route` 拦截全部 `/api/**` 返回确定性 mock 数据，因此**不依赖后端进程、数据库与模型权重**。失败截图/追踪与 HTML 报告输出到 `frontend/test-results/`、`frontend/playwright-report/`（已被 `.gitignore` 忽略，不入库）。

开发机运行双进程：打开两个终端，分别运行推理服务与 Web 管理服务，见 DESIGN 2.5。

---

## 4. 分层与依赖铁律

本系统采用"模块化单体 + 端口适配器（六边形）"架构，分层与依赖方向是硬约束，由 import-linter 在本地与 CI 校验（完整规则见 DESIGN 2.3）。

```text
inference / web（入口层，组装根：读配置、建对象、注入端口、启动服务）
        │
        ├──► application（用例编排、端口 Protocol 定义）
        │          │
        │          ▼
        └──► infrastructure（端口实现：数据库、OpenCV、ONNX Runtime、httpx、媒体存储）
                   │
                   ▼
              domain（纯 Python 领域层）
```

| 层 | 包 | 允许依赖 | 禁止事项 |
| --- | --- | --- | --- |
| 领域层 | `face_access.domain` | 仅 Python 标准库与 `numpy` | 不 import 本项目其他包；**无 I/O、无时钟、无框架**；`now` 由调用方传入或注入 `Clock` 端口 |
| 应用层 | `face_access.application` | `domain`、自身定义的 `application.ports` | 禁止 import `fastapi`、`sqlalchemy`、`cv2`、`onnxruntime`、`httpx`、`alembic` |
| 基础设施层 | `face_access.infrastructure` | `domain`、`application.ports`，实现端口 | 不得被 `domain`/`application` 反向 import |
| 入口层 | `face_access.inference`、`face_access.web` | 组装根，唯一允许同时 import 各层 | 推理入口只 import 推理相关基础设施；Web 入口只 import Web 相关基础设施；路由层只做 HTTP 编解码与调用应用服务，**不写业务规则** |
| 前端 | `frontend/` | 仅通过 Web 管理服务的 `/api/*` 交互 | 不直接访问推理服务 |

牢记三点：

1. **业务规则只写在 `domain`**：通行权限时段边界、开放集匹配、多脸同框门控、冷却去重、质量规则、保留期计算全部下沉到领域层，便于用纯函数毫秒级单测。
2. **I/O 与框架实现放 `infrastructure`**：数据库、媒体文件、模型推理、HTTP 客户端、摄像头取流均为端口的具体实现。
3. **组装与注入放 `inference` / `web`**：两者共享 `domain`、`application`、`infrastructure.db` / `media` / `config` / `logging`。

新增或调整模块时，必须同步维护 import-linter 契约；`uv run lint-imports` 失败不得提交。

---

## 5. 测试规范

- **TDD 推进**：先写失败测试（红）→ 实现至通过（绿）→ 重构。每个里程碑的完成标志至少对应一个自动化测试或明确的手工演示步骤。
- **分层与依赖**：
  - `tests/unit/`：领域规则、ByteTrack、质量规则、保留期、应用用例（使用假端口），全量 < 5 s，每次提交运行。
  - `tests/integration/`：临时 SQLite、仓储与迁移、假检测器/假特征提取器跑流水线、Web API，不依赖摄像头与模型权重。
  - `tests/e2e/`：通过管理 API 走通"登录 → 注册 → 通行 → 查询 → 导出 → 清理"。
  - `frontend/e2e/`：前端 Playwright E2E（真实 Chromium 浏览器 + Vite preview + `/api/**` mock），覆盖登录重定向、按需引入组件渲染与中文文案、人员停用、通行记录筛选/校验/导出失败等场景；不依赖后端进程与模型权重。
  - `@pytest.mark.models`：真实权重冒烟测试，**仅开发者本机运行**，CI 不跑；`models/manifest.json` 不存在时跳过。
- **单元测试保持纯粹**：不依赖摄像头、真实模型权重、网络；时钟用 `FakeClock`，推理器/输入源/推理客户端用端口假实现（见 DESIGN 10.1）。
- **测试夹具**：统一放在 `tests/fixtures/`，优先使用许可清晰、可自由再分发的样例人脸图，并在 `tests/fixtures/README.md` 注明来源与许可；样例视频由脚本从样例图合成。
- **不提交真实人员照片**：任何真实同事、家人或从真实摄像头截取的画面、抓拍图、注册照都不得进入仓库与测试夹具。
- 提交前至少运行：`uv run ruff check .`、`uv run lint-imports`、`uv run pytest -q`。

---

## 6. Git 提交规范

采用 [Conventional Commits](https://www.conventionalcommits.org/zh-hans/)：

```text
<type>(<scope>): <简要说明>

<可选正文：为什么改、改了什么、注意事项>
```

常用 `type`：

| type | 用途 |
| --- | --- |
| `feat` | 新功能（如 `feat(domain): 实现跨午夜时段判定`） |
| `fix` | 缺陷修复 |
| `docs` | 文档、ADR、术语表、图表 |
| `refactor` | 不改变行为的重构 |
| `test` | 测试补充或调整 |
| `chore` | 工程脚手架、依赖、CI、构建配置 |

约定：

- 一次提交聚焦一个改动，避免把无关重构与功能混在一起。
- 提交信息使用简体中文描述，可与英文 scope 混用；术语遵循 `GLOSSARY.md`。
- 提交前运行 lint 与测试，保证工作区不包含本地配置、密钥、数据与权重（见第 7 节）。
- 默认分支为 `main`；较大改动请先通过 issue 或讨论对齐设计，必要时新增 ADR。

---

## 7. 安全与合规红线

以下文件与数据**严禁提交到仓库**（`.gitignore` 已覆盖主要路径，仍须提交前检查）：

| 禁止入库内容 | 原因 |
| --- | --- |
| `config/config.yaml`、`.env` | 可能含管理员初始口令、RTSP 地址与凭据 |
| `models/*.onnx`、`models/*.pt`、`models/manifest.json` | 权重不随仓库分发（ADR-0006）；实际清单由部署者生成 |
| `data/`、`*.db`、`*.db-wal`、`*.db-shm`、`*.sqlite3` | 运行时数据库，含通行事件、人脸特征等个人敏感数据 |
| 真实人员照片、注册照、抓拍图、真实摄像头视频 | 个人生物特征与隐私数据 |
| 口令、会话令牌、API 令牌、RTSP 凭据、私钥 | 凭据泄露风险 |

其他要求：

- 示例文件（`config/config.example.yaml`、`deploy/face-access.env.example`、`models/manifest.example.json`）中**不得包含真实口令、真实路由器/摄像头地址**。
- 日志与错误信息不得打印口令、会话令牌、完整 RTSP 凭据；仓库内不要提交调试用的敏感日志。
- 代码采用 MIT 许可；权重许可须逐项核实并记录在 `models/manifest.json` 与 ADR 中。未经许可核实不得在仓库内分发权重或用于商业用途。
- 第一版不做活体检测、不驱动开门硬件，这是已声明的安全边界（ADR-0003），不得在文档或界面中夸大其安全性。

---

## 8. 术语与文档约定

- 所有设计、接口、界面、注释与文档统一使用 [GLOSSARY.md](GLOSSARY.md) 中的规范术语，避免使用其标注的 `_Avoid_` 同义词（如用"人脸底库"而非"人脸库"，用"人脸注册"而非"录入"）。
- 架构或关键技术决策发生变化时：先更新/新增 ADR，再同步 `docs/DESIGN.md` 与 `docs/diagrams/` 对应图表，并在 `CHANGELOG.md` 中按 Keep a Changelog 分类记录（未发布变更放在 `[Unreleased]` 节，已发布版本放在对应版本节）。
- 文档中的命令与示例应可复制、可运行；配置文件示例只写占位值。
- 用户可见的变更在 `CHANGELOG.md` 中按 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 分类记录（Added / Changed / Fixed / Removed / Security）。

---

## 9. 相关文档

| 文档 | 用途 |
| --- | --- |
| [README.md](README.md) | 项目简介与已知边界 |
| [docs/DESIGN.md](docs/DESIGN.md) | 系统设计（架构、数据流、规则、接口、配置、测试、里程碑） |
| [GLOSSARY.md](GLOSSARY.md) | 领域术语 |
| [docs/adr/](docs/adr/) | 架构决策记录 |
| [docs/diagrams/](docs/diagrams/) | 架构 / 流程 / 时序 / ER 图（draw.io 源文件） |
| [CHANGELOG.md](CHANGELOG.md) | 变更记录 |
