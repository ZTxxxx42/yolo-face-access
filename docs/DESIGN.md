# 边缘门禁人脸识别系统设计文档（yolo-face-access）

| 项 | 内容 |
| --- | --- |
| 文档状态 | 已确认（用户于 2026-12-22 确认设计，第 12 章开放问题已全部拍板） |
| 版本 | v1.0 |
| 日期 | 2026-12-22 |
| 适用仓库 | GitHub 公开仓库 `yolo-face-access`（MIT，默认分支 `main`） |
| 术语基准 | [`GLOSSARY.md`](../GLOSSARY.md)，本文严格沿用其中术语 |
| 已定决策 | [`docs/adr/0001`](adr/0001-onnx-runtime-inference.md) ~ [`0006`](adr/0006-model-weights-license.md)（本文不推翻） |
| 图表目录 | [`docs/diagrams/`](diagrams/)（`.drawio` 源文件，可编辑；本文同时内嵌 Mermaid 预览） |

> **给首次接触此类项目的读者**：本文按"先看全景、再看规则、最后看接口与落地"的顺序组织。第 2 章讲系统由哪几块组成、为什么这样拆；第 3 章讲一帧画面从摄像头到数据库的全过程；第 4 章讲数据怎么存；第 5 章是最容易出错的边界规则；第 6~9 章是接口、配置、模型资产和生产要求；第 10 章是测试与分阶段里程碑。遇到不熟悉的词，先查 `GLOSSARY.md` 或文末第 11 章"待补充术语"。

---

## 0. 决策速览（与 ADR 的对应关系）

| 主题 | 结论 | 来源 |
| --- | --- | --- |
| 推理运行时 | 全部模型 ONNX，统一 ONNX Runtime；开发机 `onnxruntime-gpu`（CUDA），无 GPU 自动回退 CPU；不绑定 TensorRT/RKNN | ADR-0001 |
| 模型分工 | YOLO 人脸检测（输出框 + 五点关键点）+ 独立轻量 ArcFace 类特征模型（对齐后提特征），开放集 1:N 余弦比对 | ADR-0002 |
| 安全边界 | 第一版不做活体检测、不驱动电锁/韦根，仅预留接口 | ADR-0003 |
| 运行时形态 | 双进程：推理服务（独占摄像头、仅本机内部 HTTP）+ Web 管理服务（管理员鉴权、业务管理、托管前端） | ADR-0004 |
| 去重跟踪 | 纯 NumPy 自实现 ByteTrack 核心（卡尔曼 + 两阶段 IoU 匹配 + 轨迹生命周期），外加冷却时间兜底 | ADR-0005 |
| 存储 | SQLite（WAL）+ SQLAlchemy 2.0 + Alembic；媒体文件存本地目录 | 本轮已确认决策 |
| 前端 | Vue 3 + Vite + TypeScript + Element Plus SPA，生产构建产物由 Web 管理服务静态托管 | 本轮已确认决策 |
| 配置 | YAML 文件 + 环境变量覆盖；权重、数据、密钥不入 git | 本轮已确认决策 |

本文新增的、ADR 未覆盖的设计决策以 **【设计决策】** 标注，并给出理由；如需固化为 ADR，建议在实现阶段补充 ADR-0006 起的新条目。

---

## 1. 目标与非目标

### 1.1 产品目标

1. 在边缘设备上以无人值守后台服务方式运行，实时从摄像头画面完成**人脸检测 → 人脸识别（开放集 1:N）→ 通行决策 → 通行事件落库**。
2. 支持**人员**管理、**人脸注册**（每人 1~N 张注册照，取最高相似度）、**通行权限**（有效期 + 按星期的每日允许时段）与**通行事件**查询/导出。
3. 输入源可配置切换：`rtsp://`（目标形态，对接 IPC 摄像头）、本机 USB 摄像头、本地视频文件（开发与测试用）。
4. 满足正式生产的工程质量要求：配置化、结构化日志、健康检查、异常恢复（断线重连、推理回退）、数据保留清理、权限与输入安全、自动化测试。
5. 提供面向管理员的局域网 Web 管理后台（登录、实时预览 + 抓拍注册、人员与**人脸注册**管理、**通行事件**查询与 CSV 导出）。
6. 保持推理与硬件解耦：同一份代码可在 Windows 开发机（RTX 4060 8GB）与未定型的 Linux 边缘设备（候选 Jetson Orin Nano / RK3588 / x86 迷你主机）上运行，边缘设备最低以 CPU 兜底。

### 1.2 非目标（第一版明确不做）

| 非目标 | 原因 / 处理方式 |
| --- | --- |
| 活体检测 | ADR-0003：单目 RGB 活体防护有限；流水线预留 `LivenessChecker` 接口，默认空实现 |
| 驱动电锁 / 韦根 / 继电器等开门硬件 | ADR-0003：**通行决策**输出到抽象执行器 `AccessActuator`，默认空实现（仅记录日志） |
| 模型训练与微调 | 使用预训练权重导出 ONNX；训练/导出脚本不属于运行时 |
| 多摄像头 / 多门禁点 | 单边缘设备单输入源；数据结构预留扩展空间但不实现 |
| 多管理员、角色权限、操作审计 | 单管理员口令登录；登录失败与关键操作写日志 |
| 公网暴露 / 多租户 / 高可用集群 | 仅局域网部署；单实例双进程 |
| 物理删除**人员** | 业务约束：只能停用；**通行事件**按保留期自动清理 |
| 硬件特定推理加速（TensorRT engine / RKNN 模型转换） | ADR-0001：运行时只依赖 ONNX Runtime；平台 EP 选择留给部署配置 |

### 1.3 已知安全边界（必须在 README 与部署文档中显著说明）

1. **可被照片、手机屏幕、视频回放欺骗**：无活体检测，任何能呈现清晰正脸图像的介质都可能通过**人脸识别**。
2. **识别通过不等于物理开门**：第一版不输出开门信号；`AccessActuator` 仅预留接口。
3. **管理员通道为局域网明文 HTTP**：默认不带 TLS，口令与会话 Cookie 在局域网内可被嗅探；生产局域网应置于可信网段或前置 TLS 反向代理（配置项 `web.session.secure` 支持 HTTPS 下启用 Secure Cookie）。
4. **无防尾随**：多人同框一律拒绝，但一个人开门后尾随进入无法感知（无物理门禁联动）。
5. **单管理员单因素认证**：口令强度与保管责任由部署者承担；首次初始化强制改密。

---

## 2. 系统架构

### 2.1 总体架构图

`.drawio` 源文件：[`docs/diagrams/01-system-architecture.drawio`](diagrams/01-system-architecture.drawio)

```mermaid
flowchart LR
    subgraph LAN["局域网（可信网段）"]
        ADMIN["管理员浏览器<br/>Vue 3 SPA"]
    end

    subgraph EDGE["边缘设备（Linux + systemd 托管）"]
        subgraph INF["推理服务进程（仅绑定 127.0.0.1:8100）"]
            CAP["取流线程<br/>RTSP / USB / 视频文件<br/>断线重连"]
            HUB["FrameHub<br/>最新原始帧 + 最新标注帧"]
            PIPE["推理流水线线程（约 5 FPS）<br/>人脸检测 → 跟踪 → 对齐 → 特征提取<br/>→ 比对 → 通行决策 → 去重 → 落库"]
            GAL["GallerySnapshot<br/>内存人脸底库快照"]
            IHTTP["内部 HTTP<br/>MJPEG 预览 / 抓拍 / 提取 / 底库重载 / 健康检查"]
        end
        subgraph WEB["Web 管理服务进程（0.0.0.0:8000）"]
            AUTH["登录与会话<br/>Argon2id + 服务端会话"]
            BIZ["人员 / 通行权限 /<br/>人脸注册 / 通行事件 / CSV 导出"]
            RET["保留期清理调度<br/>每日定时"]
            STATIC["静态托管<br/>前端构建产物"]
            ICLI["推理服务内部客户端<br/>httpx"]
        end
        DB[("SQLite（WAL）<br/>face_access.db")]
        MEDIA[("媒体目录<br/>人脸注册照 / 事件抓拍图")]
        MODELS[("模型目录<br/>ONNX 权重 + manifest.json")]
        CFG["配置<br/>config.yaml + 环境变量"]
    end

    CAM["输入源<br/>IPC RTSP / USB 摄像头 / 视频文件"]
    LOCK["电锁 / 韦根（第一版不实现）"]

    ADMIN -->|"HTTP /api（同源）"| WEB
    STATIC -.->|"托管 SPA"| ADMIN
    ICLI -->|"127.0.0.1 内部 HTTP"| IHTTP
    CAP -->|"原始帧"| HUB
    HUB --> PIPE
    PIPE -->|"标注帧"| HUB
    PIPE --> GAL
    IHTTP --> HUB
    PIPE -->|"写通行事件（短事务）"| DB
    PIPE -->|"写抓拍图"| MEDIA
    WEB -->|"读写人员/模板/事件"| DB
    WEB -->|"读写注册照/抓拍图"| MEDIA
    WEB -->|"读配置"| CFG
    INF -->|"读配置"| CFG
    INF -->|"加载并校验权重"| MODELS
    CAM --> CAP
    PIPE -. "AccessActuator（预留）" .-> LOCK
```

要点：

- **摄像头只被一个进程打开**：推理服务独占输入源，Web 管理服务需要画面时通过内部 HTTP（MJPEG / 抓拍）向推理服务要，避免两个进程同时争抢摄像头设备（USB 设备独占、RTSP 多路拉流浪费带宽）。
- **两个进程之间只通过 SQLite + 媒体目录 + 本机 HTTP 协作**，没有共享内存、没有消息队列。这是 ADR-0004 的直接推论。
- **模型只在推理服务加载**：Web 服务做注册时也把照片交给推理服务的 `/internal/faces/extract` 提取特征，保证全系统只有一套模型与一套预处理逻辑。
- **权限判定使用推理服务内存中的人脸底库快照**，不在每帧热路径上读数据库；快照由"Web 写入成功后触发重载 + 推理服务轮询版本号"两条路径保持一致（见 3.5）。

### 2.2 进程边界与职责

| 进程 | 入口模块（规划） | 绑定地址 | 职责 | 不负责 |
| --- | --- | --- | --- | --- |
| 推理服务 | `face_access.inference.main` | `127.0.0.1:8100` | 取流与重连；人脸检测、跟踪、对齐、特征提取、比对；逐帧**通行决策**；去重；**通行事件**与抓拍图写入；内存**人脸底库**快照维护；内部 HTTP（预览 MJPEG、抓拍/提取、底库重载、健康检查） | 管理员鉴权；人员/权限 CRUD；CSV 导出；保留期清理；托管前端 |
| Web 管理服务 | `face_access.web.main` | YAML 配置（默认 `0.0.0.0:8000`） | 管理员登录与会话；人员、**通行权限**、**人脸注册**管理；**通行事件**查询、抓拍图查看、CSV 导出；保留期清理任务；托管前端静态产物；数据库迁移的唯一执行者；聚合推理服务健康状态 | 打开摄像头；加载 ONNX 模型；直接做像素推理 |

**【设计决策】D1：数据库迁移由 Web 管理服务独占执行。** 两个进程同时跑 Alembic 在 SQLite 上可能互相锁表。约定：Web 服务启动时执行 `alembic upgrade head`；推理服务启动时只校验数据库结构版本（读取 `alembic_version` 与代码内置的期望版本常量比对），不一致则记录明确错误并以非零码退出（由 systemd 重启，等待 Web 完成迁移）。systemd 单元中 `face-access-inference.service` 设置 `After=face-access-web.service`。

**【设计决策】D2：推理服务内部 HTTP 仅绑定 `127.0.0.1`，第一版不加鉴权令牌。** 攻击面限定为本机进程；内部接口不提供任何写业务数据能力（提取/抓拍只计算并返回结果，落库由 Web 服务完成），最坏情况是本机进程能读取预览画面或触发一次底库重载。若后续需要跨主机部署再引入共享令牌。

### 2.3 分层与依赖规则

采用"模块化单体 + 端口适配器（六边形）"组织，共 5 个 Python 包层加前端：

```
          ┌──────────────────────────────────────────────────────┐
          │ 入口层  face_access.inference / face_access.web       │  ← 组装根（Composition Root）
          │         FastAPI 路由、依赖注入、进程/线程启动          │     唯一允许同时 import 所有层
          └───────────────┬──────────────────────┬───────────────┘
                          │                      │
          ┌───────────────▼──────────┐  ┌────────▼───────────────┐
          │ 应用层  application        │  │ 基础设施层 infrastructure │
          │ 用例编排、端口(Protocol)定义 │◄─┤ 端口实现：SQLAlchemy、   │
          │ 不 import fastapi/cv2/ort  │  │ OpenCV、ONNX Runtime、   │
          └───────────────┬──────────┘  │ httpx、文件存储           │
                          │             └────────┬───────────────┘
          ┌───────────────▼───────────────────────▼───────────────┐
          │ 领域层  domain：纯 Python，无 I/O、无框架、无随机时钟    │
          │ 实体、值对象、通行权限规则、开放集匹配、通行决策、去重、   │
          │ 人脸质量规则、保留期计算                                │
          └────────────────────────────────────────────────────────┘
```

**依赖方向铁律（可用 import-linter 在 CI 校验）**：

1. `domain` 不 import 本项目任何其他包，只用 Python 标准库与 `numpy`（纯计算）；不接触数据库、文件、时间（`now` 一律由调用方作为参数传入，或注入 `Clock` 端口）。
2. `application` 只 import `domain` 与自身定义的端口（`application.ports`）；禁止 import `fastapi`、`sqlalchemy`、`cv2`、`onnxruntime`、`httpx`、`alembic`。
3. `infrastructure` import `domain`、`application.ports`；实现端口；不得反向被 `domain`/`application` import。
4. `inference`、`web` 为组装根：负责读配置、建对象、注入端口、启动服务；路由层只做 HTTP 编解码与调用应用服务，不写业务规则。
5. 推理服务入口 `face_access.inference` 只能 import 推理相关基础设施；`face_access.web` 只能 import Web 相关基础设施；两者共享 `domain`、`application`、`infrastructure.db` / `media` / `config` / `logging`。
6. 前端只通过 Web 服务的 `/api/*` 交互，不直接访问推理服务。

**为什么这样分**：**通行权限**时段边界、冷却去重、多脸同框这类规则最容易写错，也最值得写单元测试。把它们放进不依赖数据库和摄像头的 `domain`，测试时只需传"当前时间 + 人员 + 画面人数"，毫秒级跑完；数据库、ONNX、摄像头都是可以替换的"插座"。

### 2.4 目录结构（规划）

```text
yolo-face-access/
├── pyproject.toml                  # uv 管理；依赖分组：默认、gpu(onnxruntime-gpu)、dev、export(仅开发期导出 ONNX)
├── uv.lock
├── CHANGELOG.md
├── CONTRIBUTING.md
├── LICENSE                         # MIT
├── README.md
├── GLOSSARY.md
├── .gitignore                      # 忽略 .venv/ data/ models/*.onnx config.yaml .env frontend/dist 等
├── config/
│   ├── config.example.yaml         # 入库，字段说明与默认值
│   └── config.yaml                 # 不入库
├── models/
│   ├── manifest.example.json       # 入库：模型清单模板（文件名、sha256、输入输出规格、来源、许可备注）
│   └── manifest.json               # 不入库：实际权重清单（由部署者生成/填写）
├── alembic.ini
├── migrations/                     # Alembic 脚本（env.py + versions/）
├── scripts/
│   ├── verify_models.py            # 校验模型文件存在性与 sha256
│   ├── download_models.py          # 按清单下载（URL 为空则提示手工放置）
│   └── evaluate_recognition.py     # 离线评测：LFW 1:1 / 开放集 1:N / 性能基准
├── src/face_access/
│   ├── domain/
│   │   ├── person.py               # 人员（含启用/停用、有效期）
│   │   ├── permission.py           # 通行权限：有效期 + 每日允许时段判定（跨午夜）
│   │   ├── recognition.py          # 开放集 1:N 匹配：阈值、每人取最高、陌生人、歧义
│   │   ├── decision.py             # 通行决策：多人同框/陌生人/停用/权限 → 结论与原因码
│   │   ├── dedup.py                # 去重规则：track 只触发一次 + 冷却时间
│   │   ├── quality.py              # 人脸注册质量规则（单脸、尺寸、清晰度）
│   │   ├── retention.py            # 保留期截止时间与清理对象描述
│   │   ├── enums.py                # 原因码、状态等枚举
│   │   └── errors.py               # 领域异常（校验失败、资源不存在、冲突）
│   ├── application/
│   │   ├── ports.py                # 端口 Protocol：仓储、媒体存储、人脸检测/对齐/特征提取、活体、跟踪器、执行器、Clock、ID 生成
│   │   ├── pipeline_service.py     # 单帧编排：检测→跟踪→识别→决策→去重→落库→执行器（推理服务核心用例）
│   │   ├── gallery_service.py      # 构建人脸底库快照、版本管理、重载
│   │   ├── registration_service.py # 人脸注册（上传/抓拍）、模板删除、质量校验
│   │   ├── person_service.py       # 人员与通行权限 CRUD、启停用
│   │   ├── event_service.py        # 通行事件查询、抓拍图读取、CSV 导出
│   │   ├── retention_service.py    # 清理用例（分批删除事件、抓拍图、过期会话）
│   │   ├── auth_service.py         # 登录、会话、首次改密、失败锁定
│   │   └── schemas.py              # 用例输入输出 DTO（dataclass）
│   ├── infrastructure/
│   │   ├── config.py               # YAML + 环境变量加载与校验
│   │   ├── logging_setup.py        # JSON 结构化日志
│   │   ├── db/
│   │   │   ├── engine.py           # SQLite 引擎、PRAGMA（WAL/busy_timeout/foreign_keys）
│   │   │   ├── orm.py              # SQLAlchemy 2.0 映射
│   │   │   ├── repository.py       # 各端口实现
│   │   │   └── schema_version.py   # 期望迁移版本常量
│   │   ├── media/
│   │   │   ├── local_store.py      # 媒体目录读写、原子写入、路径安全
│   │   │   └── image_codec.py      # 编解码、缩放、画框标注
│   │   ├── vision/
│   │   │   ├── onnx_session.py     # ExecutionProvider 选择与回退
│   │   │   ├── model_manifest.py   # 清单加载与 sha256 校验
│   │   │   ├── yolo_face_detector.py
│   │   │   ├── face_aligner.py     # 五点相似变换 → 112×112
│   │   │   ├── arcface_embedder.py
│   │   │   └── noop_liveness.py    # 活体检测预留实现的空版本
│   │   ├── tracking/
│   │   │   ├── kalman.py           # 8 维状态卡尔曼滤波（纯 NumPy）
│   │   │   ├── matching.py         # IoU 代价 + 贪心/Hungarian 匹配
│   │   │   └── byte_track.py       # ByteTrack 核心：两阶段匹配 + 轨迹生命周期
│   │   ├── capture/
│   │   │   ├── frame_source.py     # FrameSource 端口及配置工厂
│   │   │   ├── rtsp_source.py / usb_source.py / file_source.py
│   │   │   └── frame_hub.py        # 最新帧槽、标注帧发布、帧时效检查
│   │   ├── actuator/
│   │   │   └── null_actuator.py    # AccessActuator 端口 + 空实现（预留电锁/韦根）
│   │   ├── inference_client.py     # Web → 推理服务的 httpx 客户端（实现 application 端口）
│   │   └── scheduler.py            # 每日定时清理的 asyncio 后台任务
│   ├── inference/                  # 推理服务组装根
│   │   ├── main.py                 # uvicorn 入口（python -m face_access.inference）
│   │   ├── app.py                  # 内部 HTTP 路由
│   │   ├── runtime.py              # 线程与组件生命周期（取流线程、流水线线程）
│   │   └── state.py                # 运行时状态（健康、计数、耗时）
│   └── web/                        # Web 管理服务组装根
│       ├── main.py                 # uvicorn 入口；启动时迁移 + 初始化管理员 + 启动清理调度
│       ├── app.py                  # FastAPI 应用、异常处理、静态托管
│       ├── deps.py                 # 会话依赖、应用服务依赖
│       ├── security.py             # Cookie、会话校验、登录限流、CSRF 同源校验
│       └── routes/
│           ├── auth.py / persons.py / faces.py / events.py / preview.py / system.py
├── frontend/                       # Vue 3 + Vite + TS + Element Plus
│   ├── src/
│   │   ├── api/                    # axios 封装、类型定义
│   │   ├── views/                  # Login / LivePreview / Persons / PersonForm / Faces / Events
│   │   ├── components/ router/ stores/
│   └── vite.config.ts              # 开发期 /api 代理到 Web 服务
├── tests/
│   ├── unit/                       # 领域规则、ByteTrack、质量规则、保留期
│   ├── integration/                # 假检测/假特征 + 样例视频跑流水线；数据库仓储
│   ├── e2e/                        # 通过管理 API：登录→注册→模拟通行→查询→导出
│   ├── fixtures/                   # 样例图、由样例图生成的样例视频、伪造检测器
│   └── conftest.py
├── deploy/
│   ├── systemd/face-access-web.service
│   ├── systemd/face-access-inference.service
│   └── face-access.env.example
└── docs/
    ├── DESIGN.md
    ├── adr/
    └── diagrams/
```

### 2.5 部署形态（边缘设备，systemd 两服务）

```text
/opt/face-access/                 # 代码 + .venv + models/ + frontend/dist/（只读）
/etc/face-access/config.yaml      # 配置（root 或服务用户可读）
/etc/face-access/face-access.env  # 环境变量：管理员初始口令、DB 路径等（权限 600）
/var/lib/face-access/             # 数据目录（可写）：face_access.db、media/faces/、media/snapshots/
/var/log/face-access/ 或 journald # stdout JSON 日志由 systemd 收集
```

两个 unit 的共同约定：同一服务用户 `faceaccess`（加入 `video` 组以访问 USB 摄像头）；`Restart=always`、`RestartSec=3`、`StartLimitIntervalSec=60`、`StartLimitBurst=5`；`EnvironmentFile=/etc/face-access/face-access.env`；日志写 stdout，由 `journald` 收集。`face-access-web.service` 设置 `After=network-online.target`；`face-access-inference.service` 设置 `After=face-access-web.service`（等待迁移完成，见 D1）。GPU 设备（`/dev/nvidia*` 或 Jetson）按平台在 unit 中补充 `SupplementaryGroups`/设备权限，不在代码内处理。

部署时 `/etc/face-access/config.yaml` 中的相对路径相对配置文件所在目录解析，因此集中部署应写绝对路径：`app.data_dir: /var/lib/face-access`、`app.models_dir: /opt/face-access/models`、`web.static_dir: /opt/face-access/frontend/dist`；目录属主与权限、env 文件 600 权限、升级顺序、GPU 组与日志目录配置见 README「部署与运维」。

开发机（Windows）：不安装 systemd，直接用两个终端分别运行 `uv run python -m face_access.web` 与 `uv run python -m face_access.inference`；前端 `uv run` 无关，用 `npm run dev` 经 Vite 代理访问 Web 服务。

---

## 3. 核心数据流与流程

### 3.1 实时识别与通行决策主流程

`.drawio` 源文件：[`docs/diagrams/02-recognition-pipeline-flow.drawio`](diagrams/02-recognition-pipeline-flow.drawio)

```mermaid
flowchart TD
    A["取流线程（15~25 FPS）<br/>读帧 → 丢弃旧帧策略<br/>更新 FrameHub 最新原始帧"] --> B["流水线线程按 detect_fps（默认 5）取样<br/>帧龄超过 max_frame_age_ms 则丢弃"]
    B --> C["人脸检测（ONNX）<br/>输出框、置信度、五点关键点"]
    C --> D["ByteTrack 跟踪<br/>卡尔曼预测 + 高/低置信度两阶段 IoU 匹配<br/>轨迹生命周期"]
    D --> E{"已确认轨迹<br/>（命中次数 ≥ confirm_hits）?"}
    E -- 否 --> Z["仅更新轨迹，等待下一帧"]
    E -- 是 --> F{"该 track 已触发过事件<br/>或同一身份在冷却期内?"}
    F -- 是 --> Z
    F -- 否 --> G{"到达识别节流间隔?<br/>（interval_ms）"}
    G -- 否 --> Z2["沿用该 track 上次识别结果"]
    G -- 是 --> H["人脸对齐（五点相似变换 → 112×112）"]
    H --> I["人脸质量校验（尺寸、检测分、清晰度）"]
    I -- 不合格 --> Z3["不识别，等待后续帧重试<br/>（该轨迹仍计入画面人数）"]
    I -- 合格 --> J["活体检测（预留，默认空实现直接通过）"]
    J --> K["特征提取（ONNX ArcFace 类模型）<br/>L2 归一化"]
    K --> L["开放集 1:N 比对<br/>与内存人脸底库余弦相似度<br/>每人取最高模板分 → 全局最高"]
    L --> M{"最高相似度 ≥ 阈值<br/>且不落入歧义区?"}
    M -- 否 --> N["身份 = 陌生人"]
    M -- 是 --> O["身份 = 匹配到的人员（来自快照）"]
    N --> P["逐脸评估：<br/>人员在册状态 / 有效期 / 每日允许时段"]
    O --> P
    P --> Q["整帧门控（通行决策）<br/>画面中已确认人脸轨迹数 == 1<br/>且唯一一人为非陌生人且权限通过 → 允许"]
    Q --> R["去重：记录该 track 已触发；<br/>登记身份冷却时间（人员 ID 或陌生人占位）"]
    R --> S["保存标注抓拍图（媒体目录）"]
    S --> T["写通行事件（SQLite 短事务）"]
    T --> U{"决策 = 允许?"}
    U -- 是 --> V["调用 AccessActuator（预留空实现，仅日志）"]
    U -- 否 --> W["结束"]
    V --> W
```

**逐阶段说明**（对应上图的每一步）：

1. **取流**：`FrameSource` 在独立线程里循环读帧，只保留最新一帧到 `FrameHub`（满了就覆盖旧帧，保证延迟不累积）。RTSP 读超时、USB 拔出、视频文件读错都进入重连/恢复逻辑（见 5.8）。
2. **抽帧**：流水线线程按 `pipeline.detect_fps`（默认 5）节奏取最新原始帧；若最新帧时间戳距现在超过 `camera.max_frame_age_ms`（默认 1500 ms），视为陈旧帧跳过，避免断线恢复后批量补处理旧画面。
3. **人脸检测**：YOLO 人脸模型输出每张脸的边界框、置信度与五点关键点。过滤规则：置信度 < `detection.conf_threshold` 丢弃；小框（短边 < `tracking.min_box_side_px`）丢弃（降低远处噪声误检）；NMS 去重叠框。
4. **跟踪**：检测结果送入 ByteTrack 核心（ADR-0005）：先用卡尔曼滤波预测上一帧轨迹在本帧的位置；第一阶段用高分检测框（≥ `high_thresh`）与全部已确认/丢失轨迹按 IoU 匹配；第二阶段用低分检测框（`low_thresh` ~ `high_thresh`）与第一阶段未匹配的轨迹再匹配（挽回遮挡/模糊导致的分数下降）；剩余高分检测框且分数 ≥ `new_track_thresh` 时新建轨迹；已确认轨迹连续未匹配超过 `track_buffer_frames` 帧（默认 30，即第 31 帧仍未匹配）才删除。
5. **轨迹确认**：新轨迹处于"未确认"状态，累计命中次数达到 `confirm_hits`（默认 2）后转为"已确认"。**只有已确认轨迹才参与事件触发，且计入画面人数**。这个确认机制过滤掉单帧误检，同时是延迟的第一个来源（约 `confirm_hits / detect_fps`，默认 0.4 s）。
6. **去重预检**：每个轨迹带 `event_emitted` 标志（同一 `track_id` 只触发一次**通行事件**）；另外按去重键查冷却表（见 5.2）。冷却默认 5 秒，兜底"轨迹 A 丢失后同一个人以轨迹 B 重新出现"导致的重复记录。
7. **识别节流**：同一轨迹在存活期间按 `recognition.interval_ms`（默认 500 ms）重新识别并更新身份结果（关键点随姿态变化，重新对齐能提高稳定性）；未到间隔的帧沿用上次结果。
8. **对齐**：用检测框输出的五点关键点（双眼、鼻尖、嘴角）与 ArcFace 标准 112×112 参考模板做相似变换（`cv2.estimateAffinePartial2D` + `warpAffine`），把人脸摆正裁切。关键点不可用（如落在框外、退化共线）时按质量不合格处理，不硬裁。
9. **人脸质量校验（识别阶段）**：框尺寸（像素与占画面比例）、检测置信度、清晰度（灰度图拉普拉斯方差）三项同时达标才进入特征提取；不合格则本帧不识别，该轨迹继续参与跟踪并计入画面人数，待后续帧重试。**保守原则：看不清的脸也算"有人"，不能因为看不清就当作没人而放行。**
10. **活体检测（预留）**：`LivenessChecker.check(aligned_face)` 返回 `passed/score/skipped`；默认 `NoopLivenessChecker` 返回通过且 `skipped=true`。关闭时流水线不产生任何活体相关开销。若开启后不通过，则该脸按拒绝处理（原因码 `liveness_failed` 已预留，第一版不会出现）。
11. **特征提取**：对齐后的 112×112 RGB 图经 ONNX ArcFace 类模型输出 512 维向量并 L2 归一化。输出维度与模型版本由 `models/manifest.json` 声明，记入模板与诊断信息。
12. **开放集 1:N 比对**：相似度 = 归一化向量的点积（即余弦相似度）。每个**人员**的多张人脸模板取最高分；再取所有人员中的最高分：
    - 最高分 < `recognition.similarity_threshold` → **陌生人**；
    - 最高分 ≥ 阈值，但 `ambiguity_margin > 0` 且（最高分 − 第二高人员分）< 阈值 → 判为无法区分，按拒绝处理（原因码 `ambiguous_match`），不计为陌生人；默认 `ambiguity_margin = 0` 即关闭该规则；
    - 否则匹配到该**人员**。
    阈值默认值仅为占位，必须按 5.10 的流程用自建小测试集实测校准后写入 `config.yaml`。
13. **逐脸评估**：对每张已确认轨迹的脸，结合匹配身份与快照里的**人员**数据判定：停用、有效期外、不在允许时段（见第 5 章规则）；陌生人无权限信息。每条轨迹无论结果如何都会记录一条**通行事件**（见 5.4 的顺序与原因码优先级），且事件中冗余保存当时的姓名与编号快照。
14. **整帧门控（通行决策）**：`画面中已确认轨迹数 == 1` 且该唯一轨迹为已登记**人员**且权限全部通过 → 决策为允许；否则拒绝。多脸或含陌生人的画面一律拒绝，不开门（`AccessActuator` 仅在"允许"且事件已写入成功后被调用）。
15. **抓拍图**：`image_codec` 在当前原始帧上画出所有脸的框与"姓名/陌生人 · 原因"标注（中文字体缺失时退回英文/编号标注，见 9.1），编码为 JPEG；每个事件一份独立文件，路径相对媒体目录保存为 `snapshots/YYYY/MM/DD/<event_id>.jpg`（按事件日期分目录，便于按天清理与排查）。
16. **落库**：先写文件再写数据库行；数据库写入失败时仍写文件并记录错误（孤儿文件由清理任务回收）；文件写入失败时事件照常落库、`snapshot_path` 置空并告警。写入失败重试与新轨迹、标注帧更新等均在流水线线程内同步完成，保证一帧的逻辑顺序清晰。
17. **执行器**：允许通行的事件提交后调用 `AccessActuator.open(event)`；空实现只写一条 INFO 日志。执行器异常被捕获并记录，不影响流水线。
18. **标注帧发布**：无论是否产生事件，流水线线程每帧都会把"当前帧 + 全部轨迹的框和身份/决策标签"标注后按 `preview_fps` 上限编码并发布到 `FrameHub`，供 MJPEG 预览读取。

**线程模型（推理服务进程内）**：

| 线程 | 数量 | 职责 | 与其他线程的共享 |
| --- | --- | --- | --- |
| asyncio 事件循环线程（uvicorn） | 1 | 内部 HTTP：健康检查、MJPEG 推送、提取/抓拍、底库重载 | 只读 `FrameHub` 最新标注 JPEG、原始帧副本；调用 `GalleryManager`（带锁） |
| 取流线程 `CaptureThread` | 1 | 读帧、重连、更新 `FrameHub` 原始帧与状态 | `FrameHub`（内部加锁，最新覆盖） |
| 流水线线程 `PipelineThread` | 1 | 检测、跟踪、识别、决策、落库、发布标注帧 | ONNX 会话只在本线程使用；`GalleryManager` 只读快照引用；写 SQLite 与媒体目录 |

不采用多进程或线程池并行推理：单路视频 5 FPS 下单个流水线线程足够，且顺序处理保证轨迹状态、去重、事件写入无竞态，便于推理与排错。若未来 CPU 余量不足，优先调整 `detect_fps`、检测输入尺寸或引入 INT8，而不是并行化流水线。

### 3.2 端到端时序（人脸入镜 → 通行事件落库）

`.drawio` 源文件：[`docs/diagrams/04-sequence-recognition.drawio`](diagrams/04-sequence-recognition.drawio)（含注册与底库重载，见 3.3~3.5）

```mermaid
sequenceDiagram
    autonumber
    participant SRC as 输入源/摄像头
    participant CAP as 取流线程
    participant PIPE as 流水线线程
    participant ORT as ONNX 模型（检测/特征）
    participant GAL as 人脸底库快照
    participant DB as SQLite（WAL）
    participant MEDIA as 媒体目录
    participant ACT as AccessActuator（预留）
    participant WEB as Web 服务
    participant UI as 管理员浏览器

    Note over SRC,PIPE: 持续运行：取流线程每帧覆盖 FrameHub 最新帧
    SRC->>CAP: 视频帧（15~25 FPS）
    CAP->>PIPE: 最新帧（流水线按 5 FPS 抽取）
    PIPE->>ORT: 人脸检测（batch=1，640×640）
    ORT-->>PIPE: 框、置信度、五点关键点
    PIPE->>PIPE: ByteTrack 更新（预测、两阶段匹配、生命周期）
    PIPE->>PIPE: 轨迹确认（hit≥2）且未触发过且不在冷却期
    PIPE->>ORT: 特征提取（112×112 对齐人脸）
    ORT-->>PIPE: 512 维归一化特征
    PIPE->>GAL: 余弦相似度比对（每人取最高模板分）
    GAL-->>PIPE: 身份（人员/陌生人）+ 相似度 + 快照中的权限数据
    PIPE->>PIPE: 逐脸评估 + 整帧门控 → 通行决策
    PIPE->>MEDIA: 写标注抓拍图 snapshots/YYYY/MM/DD/<event_id>.jpg
    PIPE->>DB: INSERT 通行事件（短事务，busy_timeout 5s）
    DB-->>PIPE: 提交成功
    alt 决策 = 允许
        PIPE->>ACT: open(event)（空实现：写日志）
    end
    PIPE->>PIPE: 标记 track 已触发、登记身份冷却、发布标注帧

    Note over WEB,UI: 管理员查询（异步，不阻塞推理）
    UI->>WEB: GET /api/events?from=&to=&decision=
    WEB->>DB: SELECT（WAL 读不阻塞写）
    DB-->>WEB: 事件列表
    WEB-->>UI: JSON（含抓拍图 URL /api/events/{id}/snapshot）
    UI->>WEB: GET /api/events/{id}/snapshot
    WEB->>MEDIA: 读取 JPEG
    MEDIA-->>WEB: 图像字节
    WEB-->>UI: image/jpeg
```

**时间预算**（目标：人脸入镜 → **通行事件**落库 ≤ 1 s，CPU 兜底）：

| 阶段 | 预算（CPU） | 说明 |
| --- | --- | --- |
| 取样等待 | ≤ 200 ms | 5 FPS 抽帧周期 |
| 轨迹确认 | 约 0.4 s（默认 `confirm_hits=2`） | 与人脸入镜时刻相关的最长等待；若调成 1 则最快但误检风险高 |
| 人脸检测（yolo*n-face, 640, ONNX CPU） | 80~150 ms | 候选值，待实测 |
| 对齐 + 质量校验 | 5~10 ms | OpenCV 仿射变换、清晰度计算 |
| 特征提取（MobileFaceNet 级, 112, ONNX CPU） | 30~80 ms | 候选值，待实测 |
| 比对 + 决策 + 去重 | < 5 ms | 500 人 × 4 模板 ≈ 2000×512 点积 |
| 抓拍图编码 + 写文件 | 10~30 ms | 720p JPEG |
| SQLite 写入提交 | 5~20 ms | 单条 INSERT + fsync（WAL NORMAL） |
| **合计** | **约 0.7~1.0 s 最坏** | 与确认等待叠加后处于目标边缘；若确认等待导致超标，可把 `confirm_hits` 下调到 1 并依赖质量阈值，需在真机实测后定 |

实测若超标，优先手段：下调检测输入尺寸（如 480/512）、把 `detect_fps` 提到 6~8、在 CPU 上对检测模型量化、把确认与识别并联（第一帧即开始识别，确认后直接采用已算好的结果）。最后一项作为优化项记录，不影响本设计的接口形态。

### 3.3 人脸注册流程（上传照片 / 摄像头抓拍）

`.drawio` 源文件：[`docs/diagrams/03-registration-flow.drawio`](diagrams/03-registration-flow.drawio)

```mermaid
flowchart TD
    subgraph UP["方式 A：上传照片（Web 服务）"]
        A1["管理员选择人员，上传图片<br/>POST /api/persons/{id}/faces"] --> A2["校验：大小 ≤ 上限、类型白名单、<br/>可解码、像素数上限"]
        A2 --> A3["转发图片字节到推理服务<br/>POST /internal/faces/extract"]
    end
    subgraph CAP["方式 B：摄像头抓拍（Web 服务 → 推理服务）"]
        B1["管理员在实时预览页点击抓拍<br/>POST /api/persons/{id}/faces/capture"] --> B2["推理服务取最新原始帧，<br/>执行与 A3 相同的提取流程"]
    end
    A3 --> EX["推理服务：人脸检测 → 统计人脸数<br/>若恰好 1 张脸：计算质量指标、<br/>对齐裁切、提取特征"]
    B2 --> EX
    EX --> Q{"face_count == 1?"}
    Q -- 否 --> ERR1["返回错误：未检测到人脸 /<br/>检测到多张人脸 (no_face / multiple_faces)"]
    Q -- 是 --> V["Web 服务：应用层质量规则校验<br/>（domain.quality：尺寸、检测分、清晰度）"]
    V -- 不通过 --> ERR2["422 返回具体原因与指标<br/>（如 face_too_small / blurry）"]
    V -- 通过 --> S1["保存对齐后的人脸注册照到<br/>media/faces/{person_id}/{template_id}.jpg"]
    S1 --> S2["写 face_template（特征 BLOB、模型版本、质量指标）<br/>+ gallery_state.version + 1（同一事务）"]
    S2 --> S3["调用推理服务 POST /internal/gallery/reload<br/>（失败不阻断，轮询兜底）"]
    S3 --> S4["返回 201 模板信息"]
```

注册要点：

- **识别与质量判定分离**：推理服务只返回"人脸数量、框、质量指标、对齐人脸 JPEG、特征向量、模型版本"，不做"是否允许注册"的业务判断；注册是否通过由 Web 服务里的 `domain.quality` 规则决定，阈值来自配置，单测直接测 `domain`。这样抓拍和上传走同一套判定，且领域规则只有一份。
- **"恰好一张脸"**：上传照片或抓拍画面出现 0 张脸返回 `no_face`，多于 1 张返回 `multiple_faces`，都要求重拍/换图；这是注册质量校验的第一条。检测置信度低于阈值的框不计入人脸数量，避免背景误检导致"多脸"。
- **注册照统一存对齐后的 112×112 JPEG 放大版？** 不：保存**对齐后的 112×112 人脸图**（JPEG 质量 95）。理由：人脸注册照的唯一用途是留档与复查"当时注册的是哪张脸"，对齐图与特征提取的输入完全一致，避免展示时的理解偏差；原始上传文件不保留，节省空间并避免隐私文件堆积。若管理员需要"原图留档"，属于待确认项（见第 12 章）。
- **重复注册**：同一人员可注册多张模板；若与已有模板特征相似度 ≥ `recognition.duplicate_template_threshold`（默认与识别阈值相同，仅提示不阻断？）——第一版**不做重复检测**，由管理员自行删除多余模板，保持规则简单。
- **停用人员能否注册**：允许（先注册后人启用），注册流程不检查人员状态。
- **模板删除**：`DELETE /api/persons/{id}/faces/{face_id}` 删除模板行与图片文件并递增底库版本；若删除后人员没有任何模板，人员仍保留（只是无法被识别到，一律判为陌生人），界面提示"该人员尚无可用人脸模板"。
- **人脸底库变更与 Web/推理一致性**：写库与递增 `gallery_state.version` 在同一事务提交；提交后 Web 立即调用推理服务 `/internal/gallery/reload`。若调用失败，推理服务轮询 `gallery_state.version`（默认 2 s）发现版本变化后自行重载。因此最坏情况下新注册人员 2 秒后才能被识别，管理界面在注册成功后提示"已生效"时以重载成功为准。

### 3.4 实时预览与抓拍流程

```mermaid
sequenceDiagram
    participant UI as 浏览器（Element Plus 页面）
    participant WEB as Web 管理服务
    participant INF as 推理服务（127.0.0.1:8100）
    participant HUB as FrameHub

    UI->>WEB: GET /api/preview/stream （Cookie 会话校验）
    WEB->>INF: GET /internal/preview.mjpg （httpx 流式转发）
    loop 持续推流
        INF->>HUB: 取最新标注 JPEG（按 preview_fps 上限）
        HUB-->>INF: JPEG 字节 + 时间戳
        INF-->>WEB: multipart/x-mixed-replace 分片
        WEB-->>UI: 原样流式转发（不缓存）
    end
    Note over UI,INF: 断线时：流关闭，页面显示"推理服务不可用/摄像头重连中"<br/>恢复后重新建立连接

    UI->>WEB: POST /api/persons/{id}/faces/capture （会话 + 同源头）
    WEB->>INF: POST /internal/faces/capture （JSON：无参，取最新原始帧）
    INF->>HUB: 取最新原始帧 + 帧龄
    alt 无帧或帧龄 > max_frame_age_ms
        INF-->>WEB: 503 {"error":"camera_unavailable"}
    else 有新鲜帧
        INF->>INF: 检测 → 质量指标 → 对齐 → 特征提取
        INF-->>WEB: {face_count, metrics, aligned_image_b64, embedding, embedder_version}
        WEB->>WEB: 质量规则校验 → 存图 → 写模板 → 递增版本 → 重载
        WEB-->>UI: 201 或 422（含原因与指标）
    end
```

- 预览画面为**标注帧**：每张脸画框并标注识别结果（姓名/编号或"陌生人"、允许/拒绝原因），管理员可直接看到系统当前判断，便于调试阈值。
- 预览仅一个消费者时使用推理服务维护的单个标注 JPEG 槽位（最新覆盖）；多标签页同时打开时各自拉流，互不影响，带宽受 `preview_fps` 与 JPEG 质量限制（720p 约 100~300 KB/s/路）。
- 抓拍注册取的是**原始帧**（不含标注框），帧龄超过 `camera.max_frame_age_ms` 时返回 503，避免用陈旧画面注册。
- 浏览器断线不影响后台服务；重新登录/刷新后重新拉流。

### 3.5 人脸底库快照与重载流程

推理服务热路径不查数据库，而是持有一份不可变的内存快照 `GallerySnapshot`：

```
GallerySnapshot {
  version: int,
  loaded_at: datetime,
  embedder_version: str,
  person_ids: int[]            # 并行数组索引
  matrix: float32[N, 512]      # 每行一个模板的 L2 归一化特征
  template_person_index: int[N]  # 第 i 行模板属于 person_ids[template_person_index[i]]
  persons: dict[person_id, PersonSnapshot]  # 编号、姓名、状态、有效期、时段规则
}
```

**包含范围**：全部**人员**的人脸模板与**通行权限**数据都进入快照，**包括已停用人员**。原因：停用人员仍需被识别出来并以 `person_disabled` 记录，而不是退化为陌生人（否则审计时看不出"停用的人来刷脸"）。**特征模型版本不一致的模板**不参与比对（`face_template.model_version != 当前 embedder_version`），并在健康检查中报告数量，提醒管理员重新注册；该人员的其余有效模板仍可用。

```mermaid
sequenceDiagram
    participant WEB as Web 服务（注册/改人员/改权限/删模板）
    participant DB as SQLite
    participant GAL as GalleryManager（推理服务）
    participant PIPE as 流水线线程

    WEB->>DB: 业务写入 + gallery_state.version += 1（同一事务提交）
    WEB->>GAL: POST /internal/gallery/reload
    GAL->>DB: 一个只读事务内加载全部模板与人员/权限
    GAL->>GAL: 构建新 GallerySnapshot（校验维度与模型版本）
    GAL-->>PIPE: 原子替换引用（新帧起生效）
    GAL-->>WEB: {version, persons, templates, skipped_mismatch, loaded_at}
    Note over GAL,DB: 若推送失败或漏触发：GAL 每 poll_interval_seconds（默认 2s）<br/>读取 gallery_state.version，发现变化后自行重载
    Note over GAL: 重载失败（DB 忙/格式错误）：保留旧快照并记录 ERROR，<br/>健康检查报告 gallery: stale，下次轮询重试
```

- 流水线每帧开始时读取一次快照引用（局部变量），因此同一帧内的比对与权限判定使用同一版本，不会出现"一半新一半旧"。
- 启动时：数据库为空（尚无人员）→ 空底库快照，所有检测到的人脸判为陌生人，健康状态正常并给出 `gallery.persons = 0`；数据库不可读 → 重试，仍失败则启动失败退出。
- 重载是同步加载（模板数量在百人×数张量级时 < 50 ms），HTTP 处理器内直接完成，加互斥锁防止并发重载。

### 3.6 数据保留清理流程

`.drawio` 源文件：[`docs/diagrams/05-retention-cleanup.drawio`](diagrams/05-retention-cleanup.drawio)

```mermaid
flowchart TD
    T["触发：每日 retention.cleanup_time（默认 03:00 本地时间）<br/>+ 服务启动后延迟 60 s 执行一次"] --> C["取当前本地时间 now（可注入 Clock）"]
    C --> S1["清理过期管理员会话<br/>expires_at < now 或 revoked_at 非空且超 1 天"]
    S1 --> S2["阶段一：清理抓拍图<br/>snapshots_days（默认 30）"]
    S2 --> S2a["按批次（batch_size，默认 500）选出<br/>occurred_at < now - 30 天 且 snapshot_path 非空 的事件"]
    S2a --> S2b["删除对应文件（不存在视为成功）<br/>UPDATE 事件 SET snapshot_path = NULL,<br/>snapshot_status = 'expired'"]
    S2b --> S2c{"还有数据?"}
    S2c -- 是 --> S2a
    S2c -- 否 --> S3["阶段二：清理通行事件<br/>events_days（默认 90）"]
    S3 --> S3a["按批次选出 occurred_at < now - 90 天 的事件"]
    S3a --> S3b["DELETE 事件行；若仍有 snapshot_path 则一并删文件"]
    S3b --> S3c{"还有数据?"}
    S3c -- 是 --> S3a
    S3c -- 否 --> S4["阶段三：回收孤儿抓拍文件<br/>snapshots/ 目录下无对应事件行且 mtime 早于 1 天的 .jpg"]
    S4 --> LOG["写清理汇总日志（各阶段数量、耗时、错误数）<br/>并记录最近一次清理结果供 /api/system/status 展示"]
```

清理要点：

- **清理任务归属 Web 管理服务**（单写者原则之一），在 FastAPI 生命周期内以 asyncio 后台任务运行，不引入 APScheduler 等额外依赖；每天只跑一次，下一次触发时间按本地时区计算。另提供管理员端点 `POST /api/system/retention/run` 手动触发同一次清理：清理核心同步执行并置于线程池，不阻塞事件循环；通过线程锁与每日调度器互斥（调度器等待前一次结束，手动触发在运行中立即返回 409 `retention_already_running`）。
- **先删图、后删事件**：抓拍图默认保留 30 天、**通行事件**默认保留 90 天。第 31~90 天之间事件仍在但抓拍图已被清理，事件详情页显示"抓拍图已超过保留期"。
- **分批提交**：每个批次一个短事务，批间短暂等待（默认 50 ms，在清理工作线程内休眠），避免长时间占用 SQLite 写锁影响推理服务写入事件。
- **幂等可重入**：重复执行、中途失败后重跑都安全；不依赖内存状态。清理对象以事件表为准，孤儿文件扫描只是兜底（如"文件已写、事件行未写"的异常残留）。
- **不清理的对象**：人脸注册照（随**人脸模板**存在而存在，删除模板时同步删除）、人员、管理员、配置。`admin_session` 过期清理只是卫生操作，不影响事件保留。
- 清理截止时间用 UTC 存储的时间比较（`occurred_at < now_utc - days`）；"保留 90 天"按 90×24 小时滚动窗口解释，而非按自然日，避免时区歧义。

---

## 4. 领域模型与数据库设计

### 4.1 ER 图

`.drawio` 源文件：[`docs/diagrams/06-er-diagram.drawio`](diagrams/06-er-diagram.drawio)

```mermaid
erDiagram
    PERSON ||--o{ ACCESS_SCHEDULE : "拥有 0..N 条每日允许时段"
    PERSON ||--o{ FACE_TEMPLATE : "拥有 0..N 张人脸模板"
    PERSON ||--o{ ACCESS_EVENT : "产生 0..N 条（可空，陌生人为空）"
    ADMIN_USER ||--o{ ADMIN_SESSION : "拥有 0..N 个会话"

    PERSON {
        text id PK "UUID"
        text person_no UK "人员编号（冗余进事件快照）"
        text name "姓名（冗余进事件快照）"
        text status "active / disabled 启用停用"
        date valid_from "有效期起，可空=不限，含当日"
        date valid_until "有效期止，可空=不限，含当日"
        text note "备注"
        datetime created_at
        datetime updated_at
        datetime disabled_at "停用时间，可空"
    }
    ACCESS_SCHEDULE {
        integer id PK
        text person_id FK "→ person.id，联级删除随人员（业务上人员不删）"
        integer weekdays_mask "位掩码 bit0=周一 … bit6=周日，1..127"
        integer start_minute "0..1439，含"
        integer end_minute "0..1439，不含；小于 start 表示跨午夜"
        datetime created_at
    }
    FACE_TEMPLATE {
        text id PK "UUID，也是注册照文件名"
        text person_id FK "→ person.id"
        text image_path "相对媒体目录：faces/{person_id}/{id}.jpg"
        blob embedding "float32 小端，L2 归一化，长度=dim*4"
        integer embedding_dim "特征维度（512）"
        text embedder_version "生成该特征的模型版本标识"
        real det_score "注册时检测置信度"
        real blur_score "注册时清晰度（拉普拉斯方差）"
        real face_size_px "注册时人脸框短边像素"
        text source "upload / camera_capture"
        datetime created_at
    }
    ACCESS_EVENT {
        text id PK "UUID，也是抓拍图文件名"
        datetime occurred_at "UTC，事件发生时间；决策使用设备本地时间"
        text person_id FK "→ person.id，NULL 表示陌生人；仅审计用，不设联级"
        text person_no_snapshot "当时人员编号快照，陌生人为 NULL"
        text person_name_snapshot "当时姓名快照，陌生人为 NULL"
        text decision "allowed / denied"
        text decision_reason "原因码，见 5.4"
        real similarity "最高余弦相似度，匹配失败也有值"
        real threshold_snapshot "决策时使用的相似度阈值"
        integer face_count "触发时画面中已确认人脸轨迹数"
        integer track_id "当次运行内的轨迹编号，仅诊断用"
        text landmarks "预留：五点关键点 JSON，可空（第一版不写入）"
        text snapshot_path "相对媒体目录：snapshots/YYYY/MM/DD/{id}.jpg，可空"
        text snapshot_status "stored / expired / missing（图被清理后置 expired）"
        datetime created_at "写入时间（UTC）"
    }
    ADMIN_USER {
        integer id PK "固定 1（单管理员）"
        text username UK "登录名"
        text password_hash "Argon2id"
        integer must_change_password "首次登录强制改密 0/1"
        datetime password_changed_at
        datetime last_login_at
        datetime created_at
        datetime updated_at
    }
    ADMIN_SESSION {
        text id PK "随机令牌的 SHA-256 十六进制"
        integer admin_id FK "→ admin_user.id"
        datetime created_at
        datetime expires_at "绝对过期时间"
        datetime last_seen_at "滑动过期依据"
        datetime revoked_at "登出/改密后置位"
    }
    GALLERY_STATE {
        integer id PK "固定 1（单例行）"
        integer version "底库版本号，任何人员/权限/模板变更 +1"
        datetime updated_at
    }
```

### 4.2 表结构说明

通用约定：时间一律以 UTC 的 ISO-8601 字符串存储（SQLite 无原生时区类型，SQLAlchemy 用 `DateTime(timezone=False)` 存 UTC naive，读取时按 `app.timezone` 转本地）；布尔用 INTEGER 0/1；主键业务表用 UUIDv4 字符串（`TEXT`，36 字符，避免顺序编号被猜测）；数据库连接开启 `PRAGMA foreign_keys=ON`。

#### `person`（人员）

| 字段 | 类型 | 约束 | 说明 |
| --- | --- | --- | --- |
| `id` | TEXT | PK | UUID |
| `person_no` | TEXT | NOT NULL, UNIQUE, 长度 1~32 | 人员编号，业务唯一标识；可编辑，修改需查重 |
| `name` | TEXT | NOT NULL, 长度 1~64 | 姓名 |
| `status` | TEXT | NOT NULL, CHECK IN ('active','disabled'), 默认 'active' | 启用/停用；**不提供物理删除接口** |
| `valid_from` | DATE | NULL | 有效期起，空 = 不限；含当日 |
| `valid_until` | DATE | NULL | 有效期止，空 = 不限；含当日；两者都有时必须 `valid_from <= valid_until` |
| `note` | TEXT | NULL, ≤ 255 | 备注 |
| `created_at` / `updated_at` | DATETIME | NOT NULL | UTC |
| `disabled_at` | DATETIME | NULL | 停用时间；重新启用时清空 |

索引：`UNIQUE(person_no)`；`INDEX(status)`（列表筛选）。

**为什么不物理删除人员**：**通行事件**已通过快照冗余保存姓名/编号，即便人员行被删也不影响历史事件可读；禁止删除是为了保留"此人曾登记过"的审计线索、避免 `face_template.person_id` 悬空以及防止误操作导致**人脸底库**丢人。停用即从识别上"失效"（仍能被识别出来但一律拒绝，原因码 `person_disabled`）。

#### `access_schedule`（通行权限—每日允许时段规则）

一名**人员** 0~N 条规则；**0 条 = 全天允许**（在有效期与启用状态之内）。每条规则 = 一组星期几 + 一个起止时间段，存储为整数便于比较、时区无关。

| 字段 | 类型 | 约束 | 说明 |
| --- | --- | --- | --- |
| `id` | INTEGER | PK AUTOINCREMENT | |
| `person_id` | TEXT | NOT NULL, FK → `person.id` ON DELETE CASCADE | |
| `weekdays_mask` | INTEGER | NOT NULL, 1 ≤ mask ≤ 127 | bit0=周一、bit1=周二 … bit6=周日（ISO 星期 1~7 对应 bit (weekday-1)） |
| `start_minute` | INTEGER | NOT NULL, 0~1439 | 起始分钟（含），如 08:00 = 480 |
| `end_minute` | INTEGER | NOT NULL, 0~1439 | 结束分钟（不含）；`end_minute < start_minute` 表示**跨午夜**（到次日该时刻）；禁止 `end == start`（用"无规则"表达全天） |
| `created_at` | DATETIME | NOT NULL | |

索引：`INDEX(person_id)`。校验（应用层 + 数据库 CHECK）：`start_minute != end_minute`；单人员最多 50 条规则（防止误操作生成海量规则拖慢判定）。同一人员允许规则重叠（重叠即并集，判定逻辑天然满足）。

#### `face_template`（人脸模板，即**人脸注册**的结果）

| 字段 | 类型 | 约束 | 说明 |
| --- | --- | --- | --- |
| `id` | TEXT | PK | UUID；即注册照文件名 |
| `person_id` | TEXT | NOT NULL, FK → `person.id` ON DELETE CASCADE | |
| `image_path` | TEXT | NOT NULL | 相对媒体目录，固定 `faces/{person_id}/{id}.jpg`（对齐后的 112×112 人脸图） |
| `embedding` | BLOB | NOT NULL | `float32` 小端，长度 `embedding_dim × 4` 字节 |
| `embedding_dim` | INTEGER | NOT NULL, 默认 512 | 读取时校验 |
| `embedder_version` | TEXT | NOT NULL | 如 `"arcface-mbf-512-v1:<文件sha256前12位>"`，模型替换后旧模板自动退出比对并提示重注册 |
| `det_score` | REAL | NOT NULL | 注册时检测置信度 |
| `blur_score` | REAL | NOT NULL | 注册时清晰度指标（拉普拉斯方差） |
| `face_size_px` | REAL | NOT NULL | 注册时人脸框短边像素 |
| `source` | TEXT | NOT NULL, CHECK IN ('upload','camera_capture') | 来源 |
| `created_at` | DATETIME | NOT NULL | |

索引：`INDEX(person_id)`。**特征存 BLOB 而非 JSON**：体积小（512×4=2 KB）、加载快、精度无损；SQLite 的 BLOB 即字节串，SQLAlchemy 用 `LargeBinary`。

#### `access_event`（通行事件）

| 字段 | 类型 | 约束 | 说明 |
| --- | --- | --- | --- |
| `id` | TEXT | PK | UUID，同时是抓拍图文件名 |
| `occurred_at` | DATETIME | NOT NULL | 事件发生时间（UTC）；决策时使用的是设备本地时间，二者由时区配置换算 |
| `person_id` | TEXT | NULL, FK → `person.id` | NULL = **陌生人**；不设置联级删除（人员本就不删） |
| `person_no_snapshot` | TEXT | NULL | 当时的人员编号快照 |
| `person_name_snapshot` | TEXT | NULL | 当时的姓名快照 |
| `decision` | TEXT | NOT NULL, CHECK IN ('allowed','denied') | **通行决策**结论 |
| `decision_reason` | TEXT | NOT NULL | 原因码枚举，见 5.4 |
| `similarity` | REAL | NULL | 最高余弦相似度；陌生人事件也有值；未识别出（质量一直不合格）则为 NULL |
| `threshold_snapshot` | REAL | NOT NULL | 当时使用的 `similarity_threshold`，便于事后解释"当时为什么算陌生人" |
| `face_count` | INTEGER | NOT NULL, ≥ 1 | 触发时画面中已确认轨迹数（多人同框证据） |
| `track_id` | INTEGER | NULL | 产生该事件的轨迹编号（仅当次进程运行内有效，诊断用） |
| `landmarks` | TEXT | NULL | 预留字段（五点关键点 JSON），第一版不写入 |
| `snapshot_path` | TEXT | NULL | 相对媒体目录，`snapshots/YYYY/MM/DD/{id}.jpg` |
| `snapshot_status` | TEXT | NOT NULL, CHECK IN ('stored','expired','missing'), 默认 'stored' | 抓拍图状态；清理图片时置 `expired` |
| `created_at` | DATETIME | NOT NULL | 插入时间（UTC） |

索引（按查询模式设计）：

| 索引 | 服务的查询 |
| --- | --- |
| `INDEX(occurred_at)` | 默认列表按时间倒序分页；保留期清理按时间范围删除 |
| `INDEX(person_id, occurred_at)` | 按人员筛选记录、按时间范围查该人员 |
| `INDEX(decision, occurred_at)` | 按"允许/拒绝"筛选 |
| `INDEX(decision_reason, occurred_at)` | 按原因码筛选（如只看陌生人） |

**快照冗余说明**：`person_no_snapshot` / `person_name_snapshot` 在写入事件时从**当时生效的人脸底库快照**复制，之后人员改名、改编号不会改变历史事件显示；查询时**不 JOIN `person` 表取姓名**，直接读快照（列表 SQL 更快，也保证"当时的事实"）。`person_id` 仍保留用于"按人员筛选"和跳转当前人员档案；若人员已停用，仍能通过 `person_id` 关联到档案。陌生人事件两个快照字段均为 NULL，`is_stranger` 由 `person_id IS NULL` 推导（不单独存列，避免冗余不一致）。

**为什么每条已确认轨迹都写事件（含拒绝）**：满足"逐脸识别并记录每人结果"与"陌生人也要落库"；也是门禁审计的基本要求——被拒绝的尝试同样是安全事件。代价是多人同框会一次写入多条事件、各自一张抓拍图，属于可接受的量级（门禁场景每秒最多数条）。

#### `admin_user`（管理员）

| 字段 | 类型 | 约束 | 说明 |
| --- | --- | --- | --- |
| `id` | INTEGER | PK, CHECK(id = 1) | 单管理员，固定 id=1 |
| `username` | TEXT | NOT NULL, UNIQUE | 默认 `admin`，来自配置 |
| `password_hash` | TEXT | NOT NULL | Argon2id PHC 字符串（`argon2-cffi`），含盐与参数 |
| `must_change_password` | INTEGER | NOT NULL, 默认 0 | 首次初始化置 1，改密后清 0 |
| `password_changed_at` | DATETIME | NOT NULL | |
| `last_login_at` | DATETIME | NULL | |
| `created_at` / `updated_at` | DATETIME | NOT NULL | |

**首次初始化**（Web 服务启动时，在迁移之后）：表中无管理员行 → 读取环境变量 `FACE_ACCESS__ADMIN__INITIAL_PASSWORD`（或配置 `admin.initial_password`）：未提供则**拒绝启动并给出明确错误信息**（不生成默认口令、不打印随机口令到日志——日志可能被收集）；提供则校验长度（≥ 10 字符）并拒绝示例占位口令，通过后用 Argon2id 哈希写入，`must_change_password = 1`。已有管理员行则忽略该环境变量（之后在界面改密），避免配置文件残留明文口令持续生效。README 与部署文档提醒：改密后应从环境中移除初始口令。

#### `admin_session`（管理员会话）

| 字段 | 类型 | 约束 | 说明 |
| --- | --- | --- | --- |
| `id` | TEXT | PK | 会话令牌（`secrets.token_urlsafe(32)`）的 SHA-256 十六进制；**数据库不存明文令牌**，Cookie 被拖库也无法直接冒用 |
| `admin_id` | INTEGER | NOT NULL, FK → `admin_user.id` | |
| `created_at` | DATETIME | NOT NULL | |
| `expires_at` | DATETIME | NOT NULL | 绝对过期（创建 + `session.ttl_hours`，默认 12 h） |
| `last_seen_at` | DATETIME | NOT NULL | 每次请求更新；滑动过期 `last_seen_at + idle_timeout`（默认 2 h） |
| `revoked_at` | DATETIME | NULL | 登出、改密、停用时置位 |

索引：`INDEX(expires_at)`（清理）；`INDEX(admin_id)`。

#### `gallery_state`（人脸底库版本，单例）

`id INTEGER PK CHECK(id=1)`、`version INTEGER NOT NULL`、`updated_at DATETIME NOT NULL`。初始行 `version = 1`。凡是影响推理结果的数据变更都在**同一数据库事务**内执行 `UPDATE gallery_state SET version = version + 1, updated_at = ...`：人员新增/编辑/启停用/有效期或时段变化、模板新增/删除。推理服务靠它判断是否需要重载（推送 + 轮询双保险）。SQLite 触发器可以作为兜底，但第一版在仓储层显式递增，行为更可控、易测。

### 4.3 数据库并发与连接设置

- 每个进程创建自己的 SQLAlchemy `Engine`，URL：`sqlite:///{数据目录}/face_access.db`；连接参数 `timeout=5`、`check_same_thread=False`；连接事件里统一执行：`PRAGMA journal_mode=WAL`、`PRAGMA synchronous=NORMAL`、`PRAGMA busy_timeout=5000`、`PRAGMA foreign_keys=ON`、`PRAGMA temp_store=MEMORY`。（WAL 模式设置一次持久有效，其余每连接设置。）
- 写事务必须短：**禁止在事务中做推理、编解码、网络 IO、文件 IO**（文件先落盘、再开事务插入）。推理服务每事件一个事务；Web 服务每个请求一个事务；清理任务每批一个事务。
- 写冲突（`sqlite3.OperationalError: database is locked`）：仓储层统一重试策略，最多 3 次、间隔 50/150/400 ms 加抖动；仍失败则向上抛出由调用方记录。WAL 下读与写可并发，Web 查询不会阻塞推理写事件。
- 媒体目录写入采用"临时文件 + `os.replace` 原子改名"，避免半写文件被 Web 读到。
- 备份：单机部署可定期 `sqlite3 face_access.db ".backup ..."`（README 给出建议，不在第一版自动实现）。

---

## 5. 关键规则与边界用例

本章规则全部落在 `domain` 层并由单元测试逐条覆盖；"待校准"的数值是候选默认值，需要真机/小测试集实测后写入 `config.yaml`。

### 5.1 相似度阈值与连续帧确认

- **阈值判定**（`domain.recognition`）：
  1. 对快照中每个模板计算 `sim_i = dot(query, template_i)`（两者均已 L2 归一化，结果 ∈ [-1, 1]）。
  2. 同一人员多模板取最高：`person_sim[p] = max_{i ∈ p} sim_i`。
  3. 取全体最高：`top1 = max_p person_sim[p]`，对应 `p1`；第二高为 `top2`（若存在其他人员）。
  4. `top1 < similarity_threshold` → 陌生人。`ambiguity_margin > 0` 且 `top1 - top2 < ambiguity_margin` → 歧义拒绝（`ambiguous_match`）。否则匹配 `p1`。
  5. 空底库（无任何可用模板）→ 一律陌生人。
  6. 边界：`top1 == threshold` 判为匹配（`>=`），测试用例显式覆盖等号。
- **默认阈值**：`0.45` 为 ArcFace 类余弦相似度的经验**占位值**，不是实测结论；离线评测记录见 `docs/EVALUATION.md`（LFW 1:1 与基于 LFW 的开放集 1:N，后者并非门禁场景），上线前仍必须用 `scripts/evaluate_recognition.py open-set` 在自建门禁样本上按 5.10 流程校准。
- **连续帧确认**：不在"相似度"上做多帧投票，而是由**轨迹确认**提供时间稳定性：新轨迹累计命中 ≥ `confirm_hits`（默认 2，约 0.4 s）才触发事件与识别；轨迹存活期间按 `interval_ms` 重复识别并刷新身份，但每个轨迹只触发一次事件（见 5.2）。相似度只用于"这一次识别"的开放集判定。若实测发现单帧误匹配（同一张脸连续几帧在阈值上下抖动）导致问题，可选的增强是"确认时使用最近 K 次识别的身份一致才触发"，第一版不实现，按 YAGNI 留给实测数据决定。

### 5.2 冷却时间与 `track_id` 的交互

两种去重机制并存，职责不同：

| 机制 | 作用域 | 解决的问题 |
| --- | --- | --- |
| 轨迹标志 `event_emitted` | 单个 `track_id` 生命周期 | 同一张脸持续在画面里只记一次 |
| 冷却表（去重键 → 上次事件时间） | 身份级 | 轨迹 ID 切换（遮挡、出画再入画、跟踪丢失后重建）造成的同一人重复记录 |

规则：

1. 触发前检查：该轨迹 `event_emitted == False` **且** 去重键不在冷却期。
2. 去重键：匹配到**人员** → `("person", person_id)`；**陌生人** → `("stranger", None)`（全局一个键）。歧义拒绝 → `("ambiguous", None)`。
3. 一次触发后：置 `event_emitted = True`；更新冷却表 `last_triggered[key] = now`。之后同一轨迹的任何帧都不再触发，无论身份结果是否变化（即使该轨迹后来刷新成了另一身份，也不再产生第二条事件——每个物理出现只记录首帧识别结果）。
4. 冷却判断：`now - last_triggered[key] < cooldown_seconds`（默认 5，`0` 表示关闭冷却）→ 抑制触发。由于轨迹已标记 `event_emitted`，冷却只在"新轨迹"上起作用。**重要**：冷却抑制的是"重复记录"，不是"决策"——被冷却抑制的新轨迹不产生**通行事件**（不写库、不调用执行器），仅更新预览标注。这与"同一身份 5 秒内重复刷脸不重复记账"的业务直觉一致。
5. 冷却表只需保留最近 `cooldown_seconds` 内的条目（定期或写入时清理），随进程内存存在；进程重启后清空（可接受：重启后最多重复一条）。
6. 陌生人：因为所有陌生人共用一个去重键，5 秒内第二名陌生人不产生新事件——这是有意取舍（陌生人无稳定身份可区分），保证不刷屏；其识别结果仍显示在预览标注上。若业务要求"每个陌生人都记"，需要人脸聚类/照片比对才能区分，不属第一版。
7. 已确认轨迹连续未匹配超过 `track_buffer_frames` 帧被删除后其状态随之释放；若同一人 3 秒后重新出现（新轨迹）且冷却期内 → 不重复记录；超过冷却 → 记新事件。
8. 人员被停用后识别为同一 `person_id`，冷却键不变，行为一致。

**ByteTrack 关键参数（默认值，均可配置）**：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `high_thresh` | 0.5 | 一阶段匹配的检测置信度下限 |
| `low_thresh` | 0.1 | 二阶段（低分框挽回）下限；低于此值检测框直接丢弃 |
| `new_track_thresh` | 0.6 | 未匹配高分框新建轨迹所需置信度 |
| `match_iou_threshold` | 0.8 | 匹配代价 `1 - IoU` 的阈值（等价 IoU ≥ 0.2 可匹配） |
| `confirm_hits` | 2 | 新轨迹转确认所需累计命中 |
| `track_buffer_frames` | 30 | 丢失轨迹保留帧数：连续丢失 1..30 帧仍保留，第 31 帧仍未匹配才删除（5 FPS 下约 6 秒） |
| `min_box_side_px` | 20 | 小于此短边的检测框忽略（降噪） |
| 卡尔曼状态 | `[cx, cy, a, h, vcx, vcy, va, vh]` | 与 ByteTrack 论文/原实现一致的 8 维状态，观测为 4 维 `[cx, cy, a, h]`；噪声参数取常用初值，属实现细节并写入单测（匀速运动预测误差） |
| 分配算法 | 纯 NumPy 贪心（按代价升序取互不冲突的对） | 门禁场景同时人脸数少（≤ 10），贪心足够；保留 `tracking.matcher: greedy | hungarian` 配置项，`hungarian` 使用 `scipy.optimize.linear_sum_assignment`（可选依赖，不默认安装；配置为 `hungarian` 时启动/配置校验会检查 scipy 是否可用，缺失则拒绝启动并提示 `uv sync --extra hungarian`） |

### 5.3 多脸同框规则

- **计数口径**：`face_count` = 当前帧匹配到轨迹且状态为"已确认"的轨迹数（含质量不合格无法识别的、含陌生人、含停用人员）。刚出现未确认的轨迹（命中 1 帧）不计入，这是为了过滤单帧误检；代价是"第二人刚入画的第一帧"可能还没计入，但该第二人转确认后，其自身事件会被门控判为拒绝，同时不会追溯撤销第一人的允许事件（无物理开门，影响仅限于记录）。
- **门控**：`face_count == 1` 且唯一脸为已登记人员且权限通过 → `allowed`；否则该帧触发的所有事件均为 `denied`。
- **逐脸记录**：同一帧若有 N 条轨迹各自首次满足触发条件，则写 N 条事件，每条事件带各自的 `person_id/快照/相似度/原因码`，`face_count = N`，抓拍图为同一画面的 N 份标注图（各自的框高亮方式相同，标注包含所有框）。
- **原因码优先级**（一条事件只记一个主原因，按自上而下取第一个命中的）：

  | 优先级 | 条件 | 决策 | 原因码 |
  | --- | --- | --- | --- |
  | 1 | `face_count > 1` | denied | `multiple_faces` |
  | 2 | 活体未通过（第一版不触发） | denied | `liveness_failed` |
  | 3 | 开放集歧义（`ambiguity_margin > 0` 时） | denied | `ambiguous_match` |
  | 4 | 未匹配到任何人员 | denied | `stranger` |
  | 5 | 匹配人员 `status = disabled` | denied | `person_disabled` |
  | 6 | 本地日期 < `valid_from` | denied | `permission_not_yet_valid` |
  | 7 | 本地日期 > `valid_until` | denied | `permission_expired` |
  | 8 | 不在每日允许时段 | denied | `out_of_schedule` |
  | 9 | 以上都不是 | allowed | `allowed` |

  说明：`face_count > 1` 时即使某张脸是陌生人，也统一记 `multiple_faces`（画面层面不满足"唯一已登记人员"条件）；逐脸的具体身份仍记录在 `person_id` 与 `similarity` 字段中，查询界面可按 `multiple_faces` 筛选并看到每张脸是谁。质量不合格而无法识别的脸：如果它在多脸画面中，该脸自身不产生事件（未完成识别，没有身份结果），但它的存在使同帧其他人的事件 `face_count > 1` 而被拒绝——这满足"看不看得清都算有人"。若画面中唯一一张脸质量持续不合格直至轨迹消失，则没有事件产生（未完成**人脸识别**，无法给出**通行决策**）；这属于已知边界，调试时可在日志看到 `recognition_quality_rejected` 记录。
- 单脸 + 停用人员：即使有效期/时段都满足，也因优先级 5 记 `person_disabled`；单脸 + 有效期外但时段内：记 `permission_expired`（不再细分时段）。

### 5.4 通行权限规则（有效期 + 每日允许时段）

- **时区**：所有日期/时间判断使用设备本地时钟。`app.timezone` 为 `null`（默认）时取操作系统本地时区（Linux 需 systemd 环境正确设置时区，Windows 取系统时区）；也可配置 IANA 时区名（如 `Asia/Shanghai`）固定下来。实现上用 `zoneinfo` 在事件时刻 `now_utc.astimezone(tz)` 得到本地 `date` 与 `time`。不处理夏令时跳变（中国无夏令时；若部署在有 DST 地区，边界一小时内可能多/少一次允许窗口，记录为已知限制）。
- **启用状态**：`status != active` → 拒绝（`person_disabled`），先于有效期判断。
- **有效期**（`valid_from` / `valid_until`，无时刻，按本地自然日）：
  - 两者均空：不限；
  - 起点：`local_date >= valid_from`；终点：`local_date <= valid_until`（**含起止当日**）；
  - 起点晚于终点：保存时校验拒绝（422）。
- **每日允许时段**：
  - 该人员无任何规则 → 全天允许（仍受启用状态与有效期约束）；
  - 规则集合语义为"任一规则命中即允许"（并集）；
  - 每条规则对本地时间 `(weekday, minute)` 的命中条件（`minute` ∈ [0, 1439]，左闭右开）：
    - 普通时段 `start < end`：`weekday` 命中 `weekdays_mask` 且 `start <= minute < end`；
    - 跨午夜 `start > end`：分两段判断——① `weekday` 命中且 `minute >= start`（当天晚上段）；② **前一天**的星期几（`(weekday - 2) mod 7 + 1`）命中且 `minute < end`（凌晨段）。即 `weekdays_mask` 表示**时段开始那天**的星期几。例：周一 22:00–02:00（mask 仅周一）覆盖周一 22:00–23:59 与周二 00:00–01:59；不含周二 02:00 整。
  - 边界：恰好等于 `start` → 允许（含）；恰好等于 `end` → 拒绝（不含）。`start == end` 保存时拒绝。
- **判定输入**：使用推理服务内存快照中的**人员状态与权限**（来自最近一次重载），时间取事件时刻的设备时钟 `Clock.now()`。因此管理员修改权限后，最多 `poll_interval`（推送成功时近乎即时）生效；界面提示"权限变更约 2 秒内生效"。
- 判定函数为纯函数：`evaluate_permission(person_snapshot, now_local) -> PermissionResult(allowed, reason_code)`。

### 5.5 陌生人

- 定义：开放集比对最高分低于阈值（或底库为空）。无**通行权限**，一律 `denied` / `stranger`。
- 仍落库：`person_id`、两个快照字段为 NULL，`similarity` 记录最高分，失败时 `threshold_snapshot` 记录当时阈值，抓拍图同样纳入 30 天保留策略。
- 冷却：全局一个陌生人冷却键（见 5.2 第 6 条）。
- 预览标注：显示"陌生人"及相似度（如 `陌生人 0.31`），便于管理员调整阈值。

### 5.6 低质量帧与边界输入

- **帧级**：解码失败、尺寸为 0、帧龄 > `max_frame_age_ms` → 跳过记录调试日志并计入 `dropped_frames`。
- **检测级**：无检测框 → 跟踪器照常执行预测与丢失计数；轨迹过期删除。
- **识别级**（质量门槛，默认值待校准）：`min_det_score`（默认 0.6）、`min_face_size_px`（默认 80 px，对齐前在**原图坐标**下的框短边）、`min_face_ratio`（默认 0.03，框短边 / 画面短边）、`min_blur_score`（默认 60，对齐后 112×112 灰度图拉普拉斯方差；候选默认值）。任一不满足 → 本帧不识别、沿用/保持无身份状态、下个识别间隔重试；轨迹仍计入人数。
- **退化关键点**：对齐变换矩阵不可解或行列式异常 → 同质量不合格处理，绝不强行裁切。
- **人脸很小**：低于 `min_box_side_px` 的框在检测后直接丢弃，不建轨迹（不算人）；这是漏检风险点，通过 `min_box_side_px` 与摄像头安装距离/分辨率配合控制，写入部署文档。
- **极暗/过曝画面**：清晰度阈值会拦截，不会拿垃圾图去比对产生随机陌生人/误匹配。

### 5.7 摄像头断线重连与输入源切换

- **状态机**：`connecting → streaming → reconnecting(backoff) → connecting …`；`streaming` 下连续读帧超时（`camera.rtsp.read_timeout_s` 或 `camera.stall_timeout_s` 默认 3 s 无新帧）也转入 `reconnecting`。每次重连记录次数、时间、原因到结构化日志，并反映在健康检查中。
- **RTSP**：OpenCV `cv2.VideoCapture(url, cv2.CAP_FFMPEG)`；通过 `OPENCV_FFMPEG_CAPTURE_OPTIONS` 设置 `rtsp_transport;tcp`（UDP 丢包环境下更稳）与连接超时（`stimeout`/`timeout` 精确键名因 FFmpeg 版本而异，实现时以实际后端为准并做解码确认）。打开失败或读失败 → 释放句柄、退避重连（1 s 起，指数退避到 30 s，带 ±20% 抖动）。目标 IPC 摄像头常见要求：主/子码流选择建议用子码流（720p）做识别，降低解码与带宽压力，写入部署文档。
- **USB**：`cv2.VideoCapture(index, backend)`；设备不存在/被拔出 → 退避重连；设备重新枚举后索引可能变化，配置项 `camera.usb.index` 固定，文档提示多摄像头机器需确认索引。
- **视频文件**：按 `camera.file.fps`（默认 15）实时节奏读帧（`realtime: true`）模拟摄像头；读完时 `loop: true` 回到开头并**清空跟踪器状态**（避免片尾片头轨迹串接），`fps <= 0` 表示不限速（测试用）。文件读取出错按重连处理但退避上限较短（避免无意义的 30 s 等待）。
- **非 ASCII 视频路径（Windows 中文目录等）**：优先直接 `cv2.VideoCapture(str(path))` 并检查 `isOpened()`；仅在直接打开失败且平台为 Windows 或路径含非 ASCII 字符时，先尝试 Windows 8.3 短路径（`GetShortPathNameW`，失败则忽略），仍失败则把视频复制到路径全为 ASCII 的临时目录后再打开（Windows 依次尝试 `%ProgramData%\face-access-tmp`、`%PUBLIC%\face-access-tmp`、系统盘根目录；Linux 为 `tempfile.gettempdir()`/`/tmp`/`/var/tmp` 下的 `face-access-tmp`），临时副本在关闭/释放帧源时删除，不影响原文件。若找不到可写的 ASCII 临时目录或仍无法打开，抛出中文 `FrameSourceError`（含原路径、原因与"移至 ASCII 路径或改用 RTSP"建议）。该回退不新增配置项；Linux 下直接打开成功的行为保持不变。注意：临时副本会占用与源视频等量的磁盘空间，且启动/重开时多一次复制开销，因此 Windows 演示环境仍建议将视频放在纯 ASCII 路径。
- **重连后的处理**：释放旧输入源；清空 `FrameHub` 最新帧并将状态置为无帧（预览显示"等待画面"）；流水线在无新鲜帧时仅空转；**跟踪器与冷却表不跨断线保留**？——跟踪器必须重置（画面时间轴断裂，旧轨迹位置无意义）；冷却表**保留**，防止断线重连瞬间把同一人重新记一条（冷却仅 5 s，保留无害）。重连成功后第一帧从新检测开始。
- **健康语义**：`streaming` 且最近一帧不超过 `stall_timeout_s` → `ok`；重连中 → `degraded`；尚未配置/文件结束不循环 → `degraded`。内部健康接口始终返回 HTTP 200（详情在 JSON 的 `status` 字段），便于 Web 端区分"服务挂了"（连接失败）与"服务在但摄像头异常"（`degraded`）。

### 5.8 SQLite 并发要点汇总

| 场景 | 措施 |
| --- | --- |
| 推理写事件 vs Web 读列表 | WAL：读不阻塞写、写不阻塞读 |
| 推理写事件 vs Web 写人员 | 短事务 + `busy_timeout=5000` + 最多 3 次重试（50/150/400 ms 抖动） |
| 清理任务批量删 vs 推理写 | 小批次（500 行/事务）+ 批间让出 |
| Web 启动迁移 vs 推理启动 | 迁移只由 Web 执行；推理校验版本不符合即退出（D1） |
| 事务内不做慢操作 | 文件先写后开事务；HTTP 调用（重载推送）在事务提交之后 |
| 多线程连接 | 每线程独立连接（SQLAlchemy 连接池大小与 `check_same_thread=False`）；禁止跨线程共享 Session |
| 长时间读事务阻塞 checkpoint | 查询接口限制分页大小（`page_size ≤ 200`），导出 CSV 使用流式分批（每批 500 行）读取并短事务 |

### 5.9 配置错误的处理原则

- 启动时校验配置（pydantic 模型）：类型、范围、互斥项（如 `source_type=rtsp` 必须提供 `rtsp.url`；`valid_from <= valid_until` 属业务校验）以及所选功能的可选依赖（如 `tracking.matcher=hungarian` 要求 `scipy.optimize` 可用，否则提示执行 `uv sync --extra hungarian`）。校验失败 → 打印明确错误到 stderr 并以非零码退出（systemd 重启计数到上限后停止，运维可见）。
- 模型文件缺失或 sha256 不匹配 → 推理服务启动失败并退出（不带着错误模型勉强运行）。
- 管理员初始口令缺失且库中无管理员 → Web 服务启动失败并退出。
- 推理服务内部地址不可达 → Web 服务正常启动，健康接口报告 `inference: unavailable`，预览/抓拍类接口返回 503。

### 5.10 离线评测与阈值校准流程（`scripts/evaluate_recognition.py`）

`scripts/evaluate_recognition.py` 只读本地数据集目录（不联网、不写数据库），检测、五点对齐与特征提取复用运行时链路（`infrastructure.vision` 的 `load_vision_models` 与检测/对齐/嵌入实现）；随机抽样用 sha256 稳定键，保证同参数可复现。三种模式：

| 模式 | 任务 | 关键口径 | 主要输出 |
| --- | --- | --- | --- |
| `lfw-verify` | LFW 1:1 人脸验证 | 按 `pairs.txt` 同人/异人配对；默认 `--quality-mode off`（仅取最高分脸，不做运行时质量门控），`--quality-mode runtime` 为启用质量门控的对照 | 配置阈值下准确率 / TAR / FAR / FRR、EER 及其阈值、10 折交叉验证（每折用其余折选阈值）、准确率-阈值曲线 |
| `open-set` | 开放集 1:N 识别 | 确定性切分（`--seed`、`--min-images`、`--register-count`、`--max-identities`、`--stranger-count`，`--split-out` 导出切分清单与 `split_hash`）；同一查询集对照 `runtime`（运行时质量门控）与 `pure`（跳过质量门控）两口径 | 覆盖率与拒绝原因、底库模板数、Rank-1、TAR / FRR / FAR / 误识别率、真匹配与冒充 top1 分数分布（min/P5/median/mean 与 max/P95/P99/mean）、阈值扫描表、推荐阈值 |
| `benchmark` | 性能基准 | 默认 CPU 与 GPU 两组 EP（`--providers` 可自定义），加载后预热；`--samples` 控制样本数 | 每张 detect 与 align+embed 的均值 / P95 / 吞吐，及实际 providers、`dropped_providers`、`fell_back_to_cpu` |

指标口径：余弦相似度 `score >= threshold` 判为接受（同人/命中）；`TAR` 为同人被正确接受比例、`FRR = 1 - TAR`；`FAR` 对 LFW 为异人被接受比例、对开放集为陌生人 `top1 >= threshold` 的比例；开放集误识别率为可评估真匹配中 top1 错人且 `top1_score >= threshold` 的比例；Rank-1 与阈值无关。推荐阈值规则（误接受优先，`recommend_threshold`）：候选阈值 `candidate = clamp(round(冒充 top1 最高分 + safety_margin, 3), -1, 1)`（`--safety-margin` 默认 0.05）；若 `candidate <= 真匹配 P5` 视为安全，并报告该阈值下的 TAR / FRR / FAR / 误识别率；否则判定“分布重叠，无安全阈值，优先改进注册照质量”。

门禁样本上的校准步骤：

1. 准备自建测试集：每名测试人员 3~5 张不同姿态/光照照片，至少覆盖 5~10 人；其中每人留注册照（`--register-count` 张），其余作为真匹配查询；另取若干不在底库中的人员照片作为陌生人查询（`--stranger-count`）。测试集图片本身不入库（隐私与体积）。
2. 运行 `open-set`（至少比较 `runtime` 与 `pure` 两种口径，并记录 `split_hash` 与所用 `embedder_version`）。
3. 选择原则：门禁场景优先控制“陌生人被误认为某人”（误接受），阈值取冒充分布上沿之上并留出余量；若两分布重叠无法分开，先改进注册照质量（更大、更正、更清晰）再校准。`runtime` 口径的覆盖率同样需要关注：质量门控会拒绝部分低质量画面，覆盖率不足时应先排查摄像头取景与光照。
4. 把选定值与测试集说明（人数、图片数、日期、`split_hash`、所用模型 sha256 前 12 位）写入 `config.yaml` 注释与 `docs/` 评测记录；已完成的 LFW / 开放集 / 基准记录见 `docs/EVALUATION.md`。
5. 默认阈值 `0.45` 仍为占位值：`docs/EVALUATION.md` 中的 LFW 1:1 与基于 LFW 的开放集结果只能说明方法与下限，**不能替代**真实门禁样本（注册照 + 现场抓拍）上的校准；更换特征模型（`embedder_version` 变化）后需重新评测。

---

## 6. 接口清单

### 6.1 通用约定（Web 管理 API，前缀 `/api`）

- 请求/响应体均为 JSON（上传与图片接口除外），字段用 `snake_case`；时间为 ISO-8601 带时区（服务端输出本地时区偏移，如 `2026-12-22T09:30:05+08:00`），日期为 `YYYY-MM-DD`。
- 分页参数 `page`（从 1 起）、`page_size`（默认 20，最大 200）；分页响应统一 `{"items": [...], "total": 123, "page": 1, "page_size": 20}`。
- 错误响应统一结构：`{"error": {"code": "validation_error", "message": "人类可读说明", "details": {...可选字段级错误...}, "request_id": "..."}}`。HTTP 状态码：400 请求格式错误、401 未登录/会话失效、403 同源校验失败或已停用、404 不存在、409 冲突（如编号重复、模板数超限、保留期清理正在运行）、413 上传过大、415 不支持的媒体类型、422 业务校验失败、429 登录尝试过多、503 依赖的推理服务不可用。`code` 使用稳定的英文枚举（前端据此展示中文文案）。
- 鉴权：除 `POST /api/auth/login` 与 `GET /api/healthz` 外，全部要求有效会话 Cookie `fa_session`（`HttpOnly; SameSite=Lax; Path=/`，`Secure` 由配置决定）。
- 同源防护：所有变更类请求（POST/PATCH/DELETE）必须满足 `Origin`（或 `Referer`）与请求 `Host` 同源，且 `Content-Type` 为 JSON 或 `multipart/form-data`；不满足返回 403。依赖 `SameSite=Lax` Cookie + 同源校验防 CSRF，不引入额外 CSRF Token（SPA 为同源部署，简单可靠）。
- 请求体大小上限：JSON 1 MB；图片上传 10 MB（`web.max_upload_bytes`）。

### 6.2 Web 管理 API

#### 认证

| 方法与路径 | 请求要点 | 响应要点 |
| --- | --- | --- |
| `POST /api/auth/login` | `{"username": "...", "password": "..."}` | 200 `{"username": "admin", "must_change_password": false}`；设置 `Set-Cookie: fa_session=...; HttpOnly; SameSite=Lax; Path=/; Max-Age=...`。失败 401 `invalid_credentials`（不区分用户不存在/口令错误）；连续失败 5 次锁定 60 秒（内存计数，按用户名+来源 IP），返回 429 |
| `POST /api/auth/logout` | 无 | 204；撤销当前会话并清 Cookie |
| `GET /api/auth/me` | — | 200 `{"username", "must_change_password", "last_login_at"}` |
| `POST /api/auth/password` | `{"old_password", "new_password"}`（新口令 ≥ 10 字符，且不等于旧口令） | 204；更新哈希、清 `must_change_password`、撤销其他会话（保留当前会话） |

`must_change_password = true` 时，前端只允许访问改密与登出接口；后端对其他 `/api`（除 `auth/me`、`auth/logout`、`auth/password`、`healthz`）返回 403 `password_change_required`。

#### 人员与通行权限

| 方法与路径 | 请求要点 | 响应要点 |
| --- | --- | --- |
| `GET /api/persons` | 查询参数：`query`（匹配编号/姓名，模糊）、`status`（active/disabled）、`page`、`page_size` | 列表项：`id, person_no, name, status, valid_from, valid_until, schedule_count, template_count, usable_template_count, created_at, disabled_at` |
| `POST /api/persons` | `{"person_no": "E001", "name": "张三", "valid_from": "2026-01-01"|null, "valid_until": null, "schedules": [{"weekdays": [1,2,3,4,5], "start": "08:00", "end": "18:00"}], "note": ""}`。`weekdays` 为 ISO 星期 1=周一…7=周日；`schedules` 省略或空数组 = 全天 | 201 返回人员详情；编号重复 409 `person_no_conflict`；日期/时段非法 422（如 `end == start`、`weekdays` 为空、`valid_from > valid_until`、超过 50 条规则） |
| `GET /api/persons/{id}` | — | 200 人员详情（含 `schedules` 展开为 `weekdays` 数组与 `"HH:MM"`、`faces` 概要列表） |
| `PATCH /api/persons/{id}` | 可含 `person_no, name, valid_from, valid_until, schedules, note` 任意子集；`schedules` 出现即**整体替换** | 200 更新后详情；递增 `gallery_state.version` 并触发重载 |
| `POST /api/persons/{id}/disable` | 无 | 200；置 `status=disabled`、`disabled_at=now`；重复调用幂等。递增版本并重载 |
| `POST /api/persons/{id}/enable` | 无 | 200；置 `status=active`、`disabled_at=null`；递增版本并重载 |
| `DELETE /api/persons/{id}` | — | **不提供**（不注册该路由，或显式返回 405 `method_not_allowed` 并在 OpenAPI 说明"人员禁止删除，请停用"） |

#### 人脸注册（人脸模板）

| 方法与路径 | 请求要点 | 响应要点 |
| --- | --- | --- |
| `GET /api/persons/{id}/faces` | — | 200 模板列表：`id, image_url, embedder_version, is_usable（是否与当前模型版本一致）, det_score, blur_score, face_size_px, source, created_at` |
| `POST /api/persons/{id}/faces` | `multipart/form-data`，字段 `file`：JPEG/PNG/WebP，≤ 10 MB | 201 `{id, image_url, similarity_to_self: 1.0, metrics: {det_score, blur_score, face_size_px, face_ratio}}`；超过单人模板上限（`web.max_templates_per_person`，默认 20）返回 409 `template_limit_reached`（`details.limit`）；失败 422：`no_face` / `multiple_faces` / `face_too_small` / `face_ratio_too_small` / `blurry` / `low_detection_score`（`details` 带实际指标与阈值）；推理服务不可用 503 `inference_unavailable` |
| `POST /api/persons/{id}/faces/capture` | 无（空 JSON） | 201 同上；无新鲜帧 503 `camera_unavailable`；质量或人数不合格 422 同上 |
| `DELETE /api/persons/{id}/faces/{face_id}` | — | 204；删除模板行与图片；递增版本并重载 |

所有成功的模板增删都会在删除/新增后尽力调用推理服务重载；响应体附加 `gallery_reloaded: true|false`（false 时前端提示"约 2 秒内生效"）。

注册质量错误码映射（领域枚举 `FaceQualityRejection` → API 质量码，唯一定义于 `face_access.domain.enums.API_QUALITY_CODES` / `api_quality_code`）：

| 领域枚举值 | API 质量码 |
| --- | --- |
| `low_det_score` | `low_detection_score` |
| 其余 5 个成员（`no_face`、`multiple_faces`、`face_too_small`、`face_ratio_too_small`、`blurry`） | 与枚举值一致（直通） |

Web 管理服务与推理服务 `/internal/faces/extract` 共用同一映射；前端 `QUALITY_ERROR_HINTS` 覆盖全部 6 个 API 质量码。

#### 通行事件

| 方法与路径 | 请求要点 | 响应要点 |
| --- | --- | --- |
| `GET /api/events` | 查询参数：`from`、`to`（ISO 时间，左闭右开，按事件发生时间）、`person_id`、`decision`（allowed/denied）、`reason`（原因码，可多值逗号分隔）、`is_stranger`（true/false）、`query`（匹配编号/姓名快照，模糊）、`page`、`page_size`、`order`（默认 `occurred_at_desc`） | 分页列表：`id, occurred_at（本地时区）, person_id, person_no, person_name, is_stranger, decision, decision_reason, similarity, face_count, snapshot_url（无图或已清理为 null）, snapshot_status` |
| `GET /api/events/{id}` | — | 200 完整详情：上述字段 + `threshold_snapshot, track_id, created_at, snapshot_status` |
| `GET /api/events/{id}/snapshot` | — | 200 `image/jpeg`（`Cache-Control: private, max-age=3600` 可省略缓存）；无图/已清理 404 `snapshot_unavailable`（按 `snapshot_status` 区分 `expired`/`missing`） |
| `GET /api/events/export.csv` | 与列表相同筛选参数（忽略分页） | 200 `text/csv; charset=utf-8`，`Content-Disposition: attachment; filename="events_YYYYMMDD_HHMMSS.csv"`；UTF-8 带 BOM（便于 Excel 中文）；列为 `发生时间,人员编号,姓名,是否陌生人,决策,原因说明(中文),原因码,相似度,画面人数`；流式分批输出；单元格以 `= + - @` 开头时前置单引号以防公式注入 |

#### 预览与抓拍

| 方法与路径 | 请求要点 | 响应要点 |
| --- | --- | --- |
| `GET /api/preview/stream` | — | 200 `multipart/x-mixed-replace; boundary=frame`，持续推送标注 JPEG；推理服务不可用 503 `inference_unavailable`（在建立流之前判断）；浏览器断开时透传连接随之关闭 |
| `GET /api/preview/frame` | `annotated=1|0`（默认 1） | 200 `image/jpeg` 当前最新一帧（用于页面缩略/首帧占位）；无帧 503 `camera_unavailable` |

#### 系统

| 方法与路径 | 请求要点 | 响应要点 |
| --- | --- | --- |
| `GET /api/healthz` | 无需登录 | 200 `{"status": "ok"}`（仅表明 Web 进程存活，不查依赖） |
| `GET /api/system/status` | — | 200：`{"web": {"version", "time", "retention": {"last_run_at", "last_summary"}}, "inference": {"reachable": true, ...内部健康 JSON 原样透传...} | {"reachable": false, "error": "..."}}`。用于页面顶部状态条与排障；模型标识、执行器列表、模型版本不匹配的模板数均在内部健康 JSON 的 `models` / `gallery` 节中透传，不单设端点 |
| `POST /api/system/retention/run` | 需登录；无请求体（仍需同源 `Origin`/`Referer`） | 200 返回本次清理摘要（与 `last_summary` 同形，时间已转本地时区）：`{"started_at", "finished_at", "duration_ms", "snapshots_expired", "orphan_files_deleted", "events_deleted", "sessions_deleted", "errors"}`；与每日调度器互斥，已有清理运行时立即返回 409 `retention_already_running`（不等待）；未登录 401 `unauthenticated`，强制改密会话 403 `password_change_required`，跨源或缺少同源信息 403 `origin_check_failed`。清理在线程池执行，不阻塞事件循环；下次 `GET /api/system/status` 的 `retention.last_summary` 同步更新 |

#### 静态托管

非 `/api/*` 的 GET 请求：先尝试匹配 `frontend/dist` 下静态文件；未命中且路径不带扩展名时回退 `index.html`（SPA 路由）；`/api/*` 未匹配返回 404 JSON。

### 6.3 推理服务内部 API（`http://127.0.0.1:8100`，仅本机）

| 方法与路径 | 请求 | 响应 |
| --- | --- | --- |
| `GET /internal/health` | — | 200（始终 200，状态在字段中）：`{"status": "ok|degraded", "version", "uptime_s", "camera": {"state": "connecting|streaming|reconnecting|idle", "source_type", "last_frame_at", "fps_est", "reconnects_total", "stall_seconds"}, "pipeline": {"detect_fps_target", "avg_detect_ms", "avg_embed_ms", "avg_frame_ms", "frames_processed", "dropped_frames", "events_emitted_total"}, "gallery": {"version", "persons", "templates", "usable_templates", "skipped_model_mismatch", "loaded_at", "stale"}, "models": {"detector": {"id", "sha256_prefix", "input_size", "providers"}, "embedder": {"id", "sha256_prefix", "input_size", "dim", "providers"}}, "liveness": {"enabled": false, "provider": "noop"}, "actuator": {"type": "noop"}}` |
| `GET /internal/preview.mjpg` | 可选 `fps`（≤ `preview_fps` 配置上限）、`quality`（≤ 配置上限） | `multipart/x-mixed-replace` 标注 JPEG；无帧时每 500 ms 推送一张"无画面/重连中"占位图或空转维持连接（选定：**推占位 JPEG**，前端逻辑更简单） |
| `GET /internal/preview/frame` | `annotated=1|0` | 200 `image/jpeg`；无帧 503 `{"error": {"code": "no_frame"}}` |
| `POST /internal/faces/extract` | `multipart/form-data`，`file` 图片字节；可选 `save_aligned=false` | 200 `{"face_count": 1, "faces": [{"bbox": [x1,y1,x2,y2], "det_score": 0.93, "landmarks_valid": true}], "metrics": {"det_score", "blur_score", "face_size_px", "face_ratio"}, "aligned_jpeg_b64": "...", "embedding": [0.012, ... 512 个 float], "embedding_dim": 512, "embedder_version": "..."}`；`face_count != 1` 时 `metrics/aligned/embedding` 为 null 并返回 `"reason": "no_face"|"multiple_faces"`（仍为 200，由 Web 转 422）；图片无法解码 400 `invalid_image`；推理内部异常 500 |
| `POST /internal/faces/capture` | 空 JSON | 与 extract 相同的响应结构，但来源是当前最新原始帧；无新鲜帧 503 `camera_unavailable` |
| `POST /internal/gallery/reload` | 空 JSON | 200 `{"version", "persons", "templates", "usable_templates", "skipped_model_mismatch", "loaded_at"}`；加载失败 500 `gallery_load_failed`（旧快照保留） |
| `GET /internal/gallery/status` | — | 200 与健康中的 `gallery` 节相同（便于单独检查） |

说明：`embedding` 以 float 数组 JSON 传输（512 个数约 8~10 KB），实现简单且可读；如后续觉得开销大，可改为 base64 的 float32 字节串，属实现细节，不影响契约语义。`extract` 接口对图片尺寸设上限（解码后像素总数 ≤ 4000 万，防解压炸弹），超限 400 `image_too_large`。

---

## 7. 配置项清单（YAML + 环境变量）

- 配置文件路径：默认 `config/config.yaml`，可用环境变量 `FACE_ACCESS_CONFIG` 指定绝对路径。
- 环境变量覆盖规则：前缀 `FACE_ACCESS__`，双下划线分隔层级，键名大写，如 `FACE_ACCESS__RECOGNITION__SIMILARITY_THRESHOLD=0.5`、`FACE_ACCESS__CAMERA__RTSP__URL=rtsp://...`；优先级：环境变量 > YAML > 代码默认值。用 `pydantic-settings` 实现并做范围校验。
- 敏感项（管理员初始口令、RTSP 口令）建议只用环境变量提供；含口令的 RTSP URL 不要提交到 git，日志打印前做脱敏（只留 `rtsp://host/path`，隐藏 `user:pass@`）。

| 配置键（YAML 路径） | 默认值 | 说明 |
| --- | --- | --- |
| `app.data_dir` | `./data` | 数据根目录（相对路径相对配置文件所在目录或工作目录，实现时统一为相对配置文件目录） |
| `app.db_path` | `{data_dir}/face_access.db` | SQLite 文件路径 |
| `app.media_dir` | `{data_dir}/media` | 媒体目录（下含 `faces/`、`snapshots/`） |
| `app.models_dir` | `./models` | 模型目录 |
| `app.timezone` | `null` | `null` = 系统本地时区；或 IANA 名称如 `Asia/Shanghai` |
| `logging.level` | `INFO` | DEBUG/INFO/WARNING/ERROR |
| `logging.format` | `json` | `json`（生产，systemd/journald）或 `text`（开发可读） |
| `logging.file` | `null` | 非空则同时写该文件（`RotatingFileHandler`，10 MB×5）；默认只写 stdout |
| `web.host` | `0.0.0.0` | 监听地址 |
| `web.port` | `8000` | 监听端口 |
| `web.static_dir` | `./frontend/dist` | 前端构建产物目录 |
| `web.session.cookie_name` | `fa_session` | 会话 Cookie 名 |
| `web.session.ttl_hours` | `12` | 会话绝对有效期 |
| `web.session.idle_timeout_minutes` | `120` | 滑动空闲超时 |
| `web.session.secure` | `false` | HTTPS 部署时置 `true` |
| `web.max_upload_bytes` | `10485760` | 上传图片上限（10 MB） |
| `web.max_templates_per_person` | `20` | 单个人员最多人脸模板数（1~200） |
| `web.login_max_failures` / `web.login_lockout_seconds` | `5` / `60` | 登录失败锁定 |
| `admin.username` | `admin` | 初始管理员用户名（仅首次初始化生效） |
| `admin.initial_password` | `null`（推荐用环境变量 `FACE_ACCESS__ADMIN__INITIAL_PASSWORD`） | 首次启动创建管理员用；库中已有时忽略；缺失则启动失败 |
| `inference.host` | `127.0.0.1` | 推理服务监听地址（不要改为公网可达地址） |
| `inference.port` | `8100` | 推理服务端口 |
| `inference.internal_base_url` | `http://127.0.0.1:8100` | Web 服务访问推理服务的地址 |
| `inference.request_timeout_seconds` | `10` | Web → 推理普通请求超时（预览流除外，流式无总超时、连接超时 5 s） |
| `camera.source_type` | `file` | `rtsp` / `usb` / `file`（示例配置默认 file 便于首次体验；生产改为 rtsp） |
| `camera.rtsp.url` | `""` | RTSP 地址（`source_type=rtsp` 必填） |
| `camera.rtsp.transport` | `tcp` | `tcp` / `udp` |
| `camera.rtsp.open_timeout_s` / `camera.rtsp.read_timeout_s` | `5` / `5` | 打开与读帧超时 |
| `camera.usb.index` | `0` | USB 摄像头索引 |
| `camera.usb.width` / `height` / `fps` | `1280` / `720` / `15` | 采集参数（摄像头不支持时由驱动就近选择，实际值记录到日志） |
| `camera.file.path` | `./sample.mp4` | 视频文件路径 |
| `camera.file.loop` / `camera.file.realtime` / `camera.file.fps` | `true` / `true` / `15` | 循环、按实时节奏、模拟帧率（`realtime=false` 时尽快读，用于测试） |
| `camera.max_frame_age_ms` | `1500` | 帧龄超过即视为陈旧，流水线与抓拍跳过 |
| `camera.stall_timeout_s` | `3` | 无新帧判为卡死并重连 |
| `camera.reconnect.min_delay_s` / `max_delay_s` | `1` / `30` | 重连退避范围 |
| `pipeline.detect_fps` | `5` | 流水线处理帧率（目标性能指标） |
| `pipeline.preview_fps` | `10` | 预览标注帧发布与推送上限 |
| `pipeline.preview_jpeg_quality` | `80` | 预览 JPEG 质量（1~95） |
| `pipeline.snapshot_jpeg_quality` | `85` | 抓拍图 JPEG 质量；`snapshot_max_width_px`（默认 `1280`）超过则等比缩小 |
| `pipeline.annotation_font_path` | `null` | 标注中文字体文件（TTF/OTF）；`null` 时尝试系统常见字体，找不到则退回英文标注并记一次 WARNING（OpenCV `putText` 不支持中文） |
| `models.manifest_path` | `{models_dir}/manifest.json` | 模型清单路径 |
| `models.providers_priority` | `["CUDAExecutionProvider", "CPUExecutionProvider"]` | 按序尝试；仅有实际安装且可用的 EP 被选中；全部失败则启动失败。Linux CPU 设备可改为 `["CPUExecutionProvider"]` |
| `models.detector.file` / `models.detector.input_size` | manifest 指定 / `640` | 检测模型文件名与输入边长（须与 manifest 一致） |
| `models.detector.conf_threshold` / `models.detector.nms_iou` | `0.5` / `0.45` | 检测后处理（待校准） |
| `models.detector.max_detections` | `20` | 单帧最多保留人脸数 |
| `models.embedder.file` / `models.embedder.input_size` | manifest 指定 / `112` | 特征模型文件与输入边长 |
| `recognition.similarity_threshold` | `0.45`（**占位，待实测校准**） | 开放集余弦相似度阈值 |
| `recognition.ambiguity_margin` | `0.0` | `>0` 启用 top1-top2 歧义拒绝 |
| `recognition.interval_ms` | `500` | 同一轨迹重复识别间隔 |
| `quality.min_face_size_px` | `80` | 注册与识别共用的最小框短边（像素，原图坐标） |
| `quality.min_face_ratio` | `0.03` | 注册与识别共用的最小框短边占画面短边比例 |
| `quality.min_det_score` | `0.6` | 注册与识别共用的最低检测置信度（待校准） |
| `quality.min_blur_score` | `60` | 注册与识别共用的最低清晰度（拉普拉斯方差，待校准） |
| `quality.max_upload_pixels` | `40000000` | 解码后最大像素数（防解压炸弹） |
| `tracking.high_thresh` / `low_thresh` / `new_track_thresh` | `0.5` / `0.1` / `0.6` | ByteTrack 分数阈值 |
| `tracking.match_iou_threshold` | `0.8` | 匹配代价（1-IoU）阈值 |
| `tracking.confirm_hits` | `2` | 轨迹确认命中数 |
| `tracking.track_buffer_frames` | `30` | 丢失轨迹保留帧数：连续丢失不超过该值仍保留，超过（默认第 31 帧未匹配）才删除 |
| `tracking.min_box_side_px` | `20` | 检测框最小短边 |
| `tracking.matcher` | `greedy` | `greedy`（纯 NumPy）/ `hungarian`（需要可选依赖 scipy；启动时校验，缺失则配置校验失败并提示 `uv sync --extra hungarian`） |
| `dedup.cooldown_seconds` | `5` | 同一身份冷却时间；`0` 关闭 |
| `gallery.poll_interval_seconds` | `2` | 推理服务检查底库版本变化间隔 |
| `liveness.enabled` | `false` | 第一版固定 false；为 true 时若无可用实现启动失败（避免静默假防护） |
| `liveness.provider` | `noop` | 预留 |
| `actuator.type` | `noop` | 预留：`noop`（第一版只有该项） |
| `retention.events_days` | `90` | **通行事件**保留天数 |
| `retention.snapshots_days` | `30` | 抓拍图保留天数（应 ≤ `events_days`，校验） |
| `retention.cleanup_time` | `"03:00"` | 每日清理时刻（本地时间） |
| `retention.batch_size` | `500` | 清理每批行数（1~5000） |
| `retention.orphan_grace_hours` | `24` | 孤儿抓拍文件判断的最小年龄 |

部署环境变量示例（`deploy/face-access.env.example`，不入库真实值）：

```dotenv
FACE_ACCESS_CONFIG=/etc/face-access/config.yaml
FACE_ACCESS__APP__DATA_DIR=/var/lib/face-access
# 首次启动创建管理员用：取消注释并替换为至少 10 字符的真实初始口令
# （未设置或仍为占位值则 Web 服务拒绝启动）
# FACE_ACCESS__ADMIN__INITIAL_PASSWORD=请替换为至少 10 字符的初始口令
FACE_ACCESS__CAMERA__RTSP__URL=rtsp://user:pass@192.168.1.64:554/Streaming/Channels/102
FACE_ACCESS__MODELS__PROVIDERS_PRIORITY=["CPUExecutionProvider"]
```

---

## 8. 模型资产清单（全部 ONNX，运行时仅依赖 ONNX Runtime）

> 本节涉及的具体权重文件名、下载地址与许可条款均标注为**候选 / 待核实**：实施时必须在选定权重后核对实际输入输出规格与许可证，并把结果写入 `models/manifest.json` 与仓库文档，不得凭本文猜测。2026-12-22 的本机实测参考配置（含输入输出规格、关键点顺序与实测结果）见 `docs/MODEL_WEIGHTS.md` 6.5 节；权重文件本身仍不入库，部署时仍应自行核对许可证与规格。

### 8.1 模型角色与候选

| 角色 | 候选（待核实） | 输入 | 输出 | 体积量级（候选） | 备注 |
| --- | --- | --- | --- | --- | --- |
| 人脸检测 | `yolov8n-face` 或 `yolo11n-face` 的预训练人脸权重导出 ONNX（常见来源为社区基于 Ultralytics YOLOv8/YOLO11 训练的人脸权重，如 "yolov8n-face" / "yolo11n-face"） | 1×3×640×640，RGB，float32，像素值 0~1，letterbox（等比缩放，灰边 114） | 典型为 `(1, 20, 8400)`：4 个框坐标（cx, cy, w, h，输入图坐标）+ 1 个类别分数 + 15 个关键点坐标（5 点 × x,y，输入图坐标）；**通道顺序与是否含 objectness 必须按实际导出核对** | 约 5~12 MB | 每人脸 5 个关键点供对齐（ADR-0002）。单类别（人脸） |
| 人脸特征 | 轻量 ArcFace 类模型（MobileFaceNet / 类似 `w600k_mbf` 的 512 维模型）导出或官方提供的 ONNX | 1×3×112×112，RGB，float32，`(x - 127.5) / 127.5`（以原训练预处理为准） | `(1, 512)` float32（模型可能已内置 L2 归一化，程序一律再次归一化） | 约 4~13 MB | 输出维度、预处理、是否内置归一化须核对后写入 manifest |

**许可警示（待主代理/用户决策）**：

- Ultralytics YOLO 的代码与由其导出的权重通常受 **AGPL-3.0** 约束；本项目仓库声明 **MIT**。把 AGPL 权重当"模型资产"随文档分发或在部署中使用，可能产生许可证冲突/义务（尤其公开仓库与商业使用场景）。需要在实施前确认：所选检测权重的实际许可；必要时改选许可兼容的人脸检测权重，或由用户确认接受。
- InsightFace 的代码为 MIT，但其官方预训练模型（如 `buffalo_sc`/`buffalo_l` 中的检测/特征权重）的发布许可能注明为**仅限非商业研究**；本项目同样需要核实后再用于"正式生产规范"的演示/部署。
- 结论：**许可核实是模型选型的前置条件**，列入第 12 章开放问题。权重本身一律不入 git（`.gitignore` 忽略 `models/*.onnx`、`models/manifest.json`），仅在 `models/manifest.example.json` 记录规格模板。

### 8.2 检测模型规格（约定，以 manifest 为准）

- **预处理**：原图等比缩放（长边）到 `input_size`（默认 640），居中放置于 640×640 灰底（114,114,114）画布，记录缩放比与左上偏移；BGR → RGB；`/255.0`；HWC → CHW；加 batch 维。
- **输出解码**：遍历 8400 个候选（80×80 + 40×40 + 20×20 网格）；取类别分数（若布局含 objectness 则相乘，按实际核对）；分数 ≥ `models.detector.conf_threshold` 保留；框中心/宽高换算回输入图像素再还原到原图坐标；关键点同样映射。NMS：按分数降序，IoU > `models.detector.nms_iou` 抑制；最多保留 `max_detections`。
- **输出到领域**：`FaceDetection(bbox=(x1,y1,x2,y2), score, landmarks=(5×2) 或 None, source="yolo")`，坐标均为原图像素。
- 候选权重可先经 `ultralytics` 在开发机导出：`format=onnx, imgsz=640, opset=17, simplify=True, dynamic=False`；导出脚本放 `scripts/export/`，只属于开发依赖组 `export`（含 PyTorch/Ultralytics），**运行时依赖不包含**（ADR-0001）。

### 8.3 特征模型规格（约定，以 manifest 为准）

- **对齐参考点（ArcFace 标准 112×112 五点）**：

  | 点 | x | y |
  | --- | --- | --- |
  | 左眼 | 38.2946 | 51.6963 |
  | 右眼 | 73.5318 | 51.5014 |
  | 鼻尖 | 56.0252 | 71.7366 |
  | 左嘴角 | 41.5493 | 92.3655 |
  | 右嘴角 | 70.7299 | 92.2041 |

  说明："左/右"按**图像视角**（被摄者的右眼在画面左侧）。检测模型的关键点顺序必须与上表顺序一致；若候选检测模型关键点顺序不同（如先右眼后左眼），在 `face_aligner` 中按 manifest 声明的顺序映射，并写一个用样本人脸验证"对齐后双眼水平、鼻尖居中"的集成测试。
- **对齐算法**：`cv2.estimateAffinePartial2D(src=检测五点, dst=参考五点, method=cv2.LMEDS)`（相似变换：旋转+等比缩放+平移，不产生剪切变形）；行列式异常或点数不足则判质量不合格；`cv2.warpAffine` 输出 112×112（边界外填 0）。
- **预处理**：RGB；`(pixel.astype(float32) - 127.5) / 127.5`；HWC→CHW；加 batch。
- **后处理**：取 `(1, D)` 向量，`D` 须等于 manifest 声明的 `embedding_dim`（默认 512）；L2 归一化（模长过小视为失败）。
- **模型版本标识**：`embedder_version = "{manifest.id}:{sha256前12位}"`，写入每条 `face_template`；更换特征模型后旧模板被快照跳过（`skipped_model_mismatch`）并在管理界面列出不可用模板，管理员逐一重新注册。

### 8.4 模型清单与校验（`models/manifest.json`）

`models/manifest.example.json`（入库模板；实际 `manifest.json` 不入库，由部署者按核对结果生成或复制修改）：

```json
{
  "schema_version": 1,
  "models": {
    "detector": {
      "id": "yolo11n-face-640",
      "file": "yolo11n-face.onnx",
      "sha256": "<64位十六进制，放置权重后计算填入>",
      "size_bytes": 0,
      "input": {"name": "images", "shape": [1, 3, 640, 640], "layout": "NCHW", "color": "RGB", "scale": "0-1", "letterbox_pad_value": 114},
      "output": {"name": "output0", "shape": [1, 20, 8400], "layout": "yolov8-face-kpt20", "keypoint_order": ["left_eye", "right_eye", "nose", "left_mouth", "right_mouth"]},
      "source_url": "<待填写>",
      "license_note": "<待核实>"
    },
    "embedder": {
      "id": "arcface-mbf-512",
      "file": "arcface-mobilefacenet.onnx",
      "sha256": "<待填写>",
      "size_bytes": 0,
      "input": {"name": "input.1", "shape": [1, 3, 112, 112], "layout": "NCHW", "color": "RGB", "normalize": "minus127.5_div127.5"},
      "output": {"name": "output0", "shape": [1, 512], "embedding_dim": 512, "l2_normalized": false},
      "preprocess_ref": "arcface-112",
      "source_url": "<待填写>",
      "license_note": "<待核实>"
    }
  }
}
```

- 校验时机：推理服务启动时（必须全部通过才启动）；`scripts/verify_models.py` 可离线单独校验；清单 schema 校验（必填字段、输入尺寸与配置一致）。
- 校验内容：文件存在、`size_bytes` 与 `sha256` 一致、能创建 ONNX Runtime 会话、用一张 112×112/640×640 的零填充图试跑一次推理并核对输出维度与 manifest 一致。任何一项失败 → 进程退出并打印具体失败项。
- 清单文件名中的路径相对 `models_dir`，禁止绝对路径与 `..`。

### 8.5 执行器（ExecutionProvider）选择策略

```text
启动 → 读取 onnxruntime.get_available_providers()
     → 按 models.providers_priority 顺序保留"配置里写了且本机可用"的 EP（例如 CUDA 机器得到 [CUDA, CPU]）
     → 若一个都没有（本机只有 CPU 而配置只写了 CUDA）：自动补 CPUExecutionProvider 并记 WARNING（"CPU 兜底"）
     → 为每个模型依次尝试：用当前 EP 列表创建 InferenceSession
         成功 → 记录实际启用的 providers，INFO 日志；结束
         失败（如 CUDA 驱动/库缺失）→ WARNING 说明原因，去掉该 EP 重试
     → 全部失败 → 启动失败（非零退出）
```

- CUDA 选项（仅 `CUDAExecutionProvider`）：`device_id`（默认 0）、`arena_extend_strategy: kSameAsRequested`、`cudnn_conv_algo_search: HEURISTIC`（候选项，按 onnxruntime-gpu 文档核实参数名）。
- 安装方式：`uv sync` 安装 CPU 版 `onnxruntime`；开发机 GPU 用 `uv sync --extra gpu` 安装 `onnxruntime-gpu`（两组互斥，不同时安装同一虚拟环境；文档写明）。CPU 版与 GPU 版在 `pyproject.toml` 中作为互斥 extra，避免同名包冲突。
- 平台可移植性：Jetson Orin（`onnxruntime-gpu` 含 TensorRT EP）、RK3588（CPU EP，或社区 ONNX Runtime 构建）、x86 迷你主机（CPU EP / OpenVINO EP）都只通过 `providers_priority` 配置切换，**代码不出现任何平台/厂商条件分支**；测试只断言"返回的 providers 是可用列表的子集且非空"。
- `models` 节健康检查暴露每个模型实际使用的 providers，便于确认"以为在用 GPU，其实回退到了 CPU"。

### 8.6 推理线程与批处理约定

- 全部 ONNX 会话在流水线线程创建并只在该线程调用（`intra_op_num_threads` 默认由 ORT 决定，可加配置项 `models.intra_op_threads: 0` 表示自动；最小实现可不暴露）。Batch 固定为 1：门禁场景每帧人脸数少，批量收益低。
- 检测每帧 1 次；特征提取按需（每个到期的已确认轨迹 1 次）。同一帧多张脸时逐张提取，不拼 batch（简化对齐与失败隔离）。

---

## 9. 非功能设计

### 9.1 日志（结构化）

- 使用标准库 `logging` + 自定义 JSON formatter（不引入 structlog 等额外依赖，除非实现时认为划算）。每条日志一行 JSON：`{"ts": "ISO8601 本地+偏移", "level": "INFO", "logger": "face_access.pipeline", "event": "event_recorded", "message": "...", 其他上下文字段}`。
- 必带上下文字段：`service`（inference/web）、`request_id`（Web 请求，中间件生成 UUID，响应头 `X-Request-Id` 回传）、推理流水线中 `track_id`、`event_id`（事件）、`person_id`。**不记录**：口令、会话令牌、Cookie、完整 RTSP 凭据（脱敏）、特征向量的可还原内容。
- 关键日志事件（稳定 `event` 命名，便于检索与后续监控）：`service_started`、`config_loaded`（脱敏摘要）、`model_loaded`（id、sha256 前缀、providers）、`manifest_verified`、`camera_state_changed`（from/to/reason）、`camera_reconnect_scheduled`、`gallery_reloaded`（version、counts、耗时）、`gallery_reload_failed`、`event_recorded`（event_id、decision、reason、track_id、相似度）、`event_write_failed`、`snapshot_write_failed`、`actuator_invoked`（type=noop）、`retention_run_finished`（各阶段计数、耗时）、`login_failed`（username、来源 IP、累计失败数）、`login_locked`、`admin_password_changed`、`person_disabled`、`template_registered`、`template_deleted`、`unhandled_exception`（含堆栈）。
- 输出：stdout（systemd 下进 journald，按 9.6 轮转）；开发时 `logging.format: text`。
- 访问日志：Web 服务对每个请求记录一行（方法、路径、状态码、耗时、request_id）；不记录请求体。

### 9.2 监控与健康检查

第一版不引入 Prometheus/OpenTelemetry；以"健康接口 + 周期汇总日志 + 管理页面状态条"满足单人运维：

| 检查面 | 内容 | 暴露位置 |
| --- | --- | --- |
| 进程存活 | Web `/api/healthz`；systemd 直接看进程 | 外部探活/运维 |
| 推理依赖健康 | 摄像头状态、帧率、重连次数、流水线耗时、丢帧数、底库版本与不可用模板数、模型与 EP | `GET /api/system/status` → 透传 `/internal/health` |
| 资源 | CPU/内存/磁盘是否余量不足由运维脚本/README 指导检查；应用内检测：媒体目录所在磁盘剩余空间低于 500 MB 时在健康检查 `warnings` 中提示、写一次 WARNING 日志（每小时最多一次） | `/internal/health.warnings` → 状态条 |
| 数据保留 | 最近一次清理时间与各阶段结果 | `/api/system/status` → `web.retention` |
| 推理运行 | 每 60 秒一条 INFO 汇总：fps、平均检测/特征/帧耗时、已处理帧、丢帧、事件数、重连次数 | 日志 `pipeline_stats` |

状态条语义（前端展示）：`inference.reachable=false` → 红"推理服务不可用"；`health.status=degraded` → 黄，显示摄像头状态（重连中/无画面）与 `gallery.stale`；`warnings` 非空 → 黄；全部正常 → 绿。

### 9.3 错误处理与恢复

| 故障 | 检测 | 处理 | 对外表现 |
| --- | --- | --- | --- |
| 摄像头断线/拔出/RTSP 超时 | 读帧失败/无新帧 > `stall_timeout_s` | 释放源 → 退避重连（1→30 s 抖动）→ 重置跟踪器，保留冷却表 | 预览占位图；健康 `degraded`；恢复后自动出流 |
| 视频文件结束 | 读帧返回空 | 按 `loop` 循环（重置跟踪器）或置 `idle` | 健康 `degraded`（不循环时） |
| 单帧解码失败 | 解码返回空 | 丢弃该帧计数，继续 | 无 |
| 模型文件缺失/哈希不符/加载失败 | 启动时 | 推理服务启动失败退出（systemd 重启至上限） | 健康不可达；日志指明失败项 |
| CUDA 不可用/初始化失败 | 创建会话异常 | 自动降级 CPU EP 并记 WARNING | 健康显示实际 providers |
| SQLite 写锁竞争 | `database is locked` | 3 次重试（50/150/400 ms 抖动） | 正常；重试日志 DEBUG |
| SQLite 写入仍失败（磁盘满/损坏） | 重试耗尽 | 记录 `event_write_failed`（含事件关键字段与抓拍图路径，便于事后补录），跳过该事件继续处理；健康 `warnings` | 该条事件丢失（不静默）；告警在日志与状态条 |
| 抓拍图写入失败 | 文件异常 | 事件照常落库，`snapshot_status = missing`，`snapshot_path = null`；WARNING | 记录详情显示"抓拍图缺失" |
| 底库重载失败 | DB 异常/数据损坏 | 保留旧快照，`gallery.stale=true`，ERROR 日志；下次轮询重试 | 健康提示；管理端注册后 `gallery_reloaded=false` |
| Web 连不上推理服务 | httpx 连接错误/超时 | 预览/抓拍/提取类请求返回 503 `inference_unavailable`；状态接口返回 `reachable: false` | 页面提示，其他管理功能（人员、事件查询）不受影响 |
| Web 进程异常 | 未捕获异常 | 全局异常处理器返回统一错误 JSON + `request_id`；`unhandled_exception` 日志 | 500；systemd 重启 |
| 推理流水线线程异常 | 线程内捕获 | 单帧异常：记录并跳过该帧，连续异常 > 20 次则置健康 `degraded` 并继续尝试；致命异常（如 ONNX 会话失效）无法恢复时让进程退出由 systemd 重启（重启前刷新日志） | 健康/日志 |
| 端口被占用 | 启动绑定失败 | 进程退出，日志写明端口 | 运维处理 |
| 数据库结构版本不匹配 | 推理启动校验 | 推理退出并提示"等待 Web 服务完成迁移" | 见 D1 |
| 磁盘空间不足 | 写文件失败/健康检查阈值 | 见写失败处理；健康 `warnings` | 状态条提示 |

统一原则：**推理热路径上的任何单帧/单事件异常都不能让服务崩溃**；启动期配置/模型/迁移问题则**快速失败**并给出明确原因，不带着错误状态运行。

### 9.4 性能预算与容量

- 目标负载：单路摄像头 720p/1080p，抽帧 5 FPS；画面常驻 0~2 人，峰值 10 人；日通行事件假设 1,000~5,000 条；人员 100~1,000 人、模板 ≤ 4,000 张。
- 内存中底库：4,000 × 512 × 4 B ≈ 8 MB（float32 矩阵）；比对 4,000 次点积 < 2 ms（NumPy BLAS）。
- 磁盘：抓拍图 ~100~200 KB × 5,000 条/天 × 30 天 ≈ 15~30 GB；**必须在部署文档提示按实际日流量估算磁盘并配置清理保留天数**。
- 数据库：事件行约 0.5 KB，90 天 × 5,000 ≈ 45 万行 ≈ 250 MB，索引后 < 500 MB；查询列表强制走时间索引 + 分页。
- 事件写入速率上限：多脸同框每帧最多 `max_detections` 条，但受轨迹/冷却限制，稳态 ≤ 2~5 条/秒，SQLite 单写者绰绰有余。
- 延迟预算见 3.2；在开发机（RTX 4060）上 GPU EP 的目标是 ≤ 0.6 s 端到端并保留 CPU 测量对照，在目标边缘 CPU 上 ≤ 1 s（不达标时按 3.2 的优化顺序处理，并如实记录实测数据到 `docs/` 的性能记录）。
- 启动时间：Web ≤ 3 s、推理 ≤ 15 s（含模型加载与校验）；预热：启动后对检测/特征模型各跑 3 次零输入推理再开始取流，避免首帧耗时抖动。

### 9.5 安全

| 面 | 措施 |
| --- | --- |
| 管理员口令 | Argon2id（`argon2-cffi`，使用库默认参数并通过 `PasswordHasher` 的 `check_needs_rehash` 支持未来调参）；最短 10 字符；首次初始化强制改密；登录失败计数与临时锁定；口令永不明文落盘或写日志 |
| 会话 | 随机 256-bit 令牌，仅存 SHA-256 摘要；Cookie `HttpOnly; SameSite=Lax; Path=/`，HTTPS 时 `Secure`；绝对过期 12 h + 空闲 2 h；登出/改密撤销；改密撤销其他会话 |
| 传输 | 默认局域网 HTTP，属已声明边界（1.3）；提供 `web.session.secure` 与 README 反向代理 TLS 指引 |
| CSRF | `SameSite=Lax` + 变更请求同源校验（Origin/Referer）；不使用 GET 做变更 |
| 点击劫持 | 响应头 `X-Frame-Options: DENY`、`Content-Security-Policy: default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'`（Element Plus 内联样式需要）、`X-Content-Type-Options: nosniff`、`Referrer-Policy: same-origin` |
| 上传校验 | 大小上限（10 MB，流式计数 + 请求体限制）、类型白名单（按内容魔数而非扩展名：JPEG/PNG/WebP）、解码像素上限（4000 万）、解码失败拒绝；统一重编码为 JPEG；文件名由服务端生成（UUID），不采用用户文件名；路径一律由 ID 拼接并规范化校验必须在 `media_dir` 内 |
| 推理内部接口 | 仅绑定 `127.0.0.1`（D2）；不提供业务写接口；不返回管理数据 |
| 注入 | 全部 SQL 走 SQLAlchemy 参数化；CSV 公式注入防护（`= + - @` 开头单元格前置 `'`）；前端用 Vue 文本插值（不用 `v-html` 渲染用户数据） |
| 静态托管 | 仅托管 `frontend/dist`；SPA 回退只返回 `index.html`，不把任意路径当文件读 |
| 密钥与数据 | `config.yaml`、`.env`、`models/*.onnx`、`manifest.json`、`data/`、`frontend/dist` 入 `.gitignore`；仓库内只放 `config.example.yaml`、`face-access.env.example`、`manifest.example.json`，且示例中不含真实口令/地址 |
| 隐私 | 注册照、抓拍图、特征向量属个人敏感数据：仅局域网内访问、按保留期自动清理、导出仅在已登录会话下提供；README 提示部署者遵守当地个人信息保护要求（告知、最小化、到期删除） |
| 依赖与供应链 | `uv.lock` 锁定版本；权重以 sha256 校验；发布前 `pip-audit`/`npm audit` 为可选的开发检查，不在第一版 CI 强制 |

### 9.6 部署与运维要点（写入 README 的运维章节）

- **日志轮转**：默认 stdout → journald（`SystemMaxUse` 由系统配置控制）；如启用 `logging.file`，用 `RotatingFileHandler` 10 MB × 5。
- **启动顺序与失败**：Web 启动执行迁移并初始化管理员 → 监听；推理启动校验 DB 结构版本与模型清单 → 预热 → 取流。任一失败退出码非 0，systemd 3 秒后重启，60 秒内超过 5 次停止并留日志。
- **升级**：停服务（先推理后 Web）→ 更新代码、依赖（`uv sync`）与前端产物 → 先启动 Web（执行迁移）并确认 `/api/healthz` → 再启动推理；降级不保证（迁移向前）。升级前备份 `face_access.db`（`sqlite3 .backup`）与 `config.yaml`。替换特征模型属于破坏性变更：需重新注册全部模板，README 给出步骤（旧模板自动不可用并有计数提示）。
- **备份**：建议 cron 每日 `sqlite3 face_access.db ".backup '/var/backups/face_access-$(date +%F).db'"`；媒体目录单独备份可选（抓拍图可过期丢失，注册照可从数据库重建？不能——注册照文件丢失不影响识别，因为特征在库里；仅影响留档展示，因此媒体目录备份优先级低，README 说明）。
- **时区**：Linux 用 `timedatectl set-timezone` 设置设备时区；权限判定依据设备本地时钟，需要 NTP 同步（`systemd-timesyncd`），README 提醒时间漂移会导致时段规则误判。
- **凭据轮换**：首次登录后立即改密，并从 `/etc/face-access/face-access.env` 移除初始口令（数据库已有管理员行后该变量被忽略，但明文留在文件中仍是不必要的风险）。

---

---

## 10. 测试策略与开发里程碑

### 10.1 测试金字塔与可测性设计

| 层 | 范围 | 依赖 | 运行环境 |
| --- | --- | --- | --- |
| 单元测试 `tests/unit` | `domain` 全部规则、ByteTrack（卡尔曼/匹配/生命周期）、质量规则、保留期计算、`application` 用例（用假端口） | 无 | 快速（全量 < 5 s），每次提交运行 |
| 集成测试 `tests/integration` | 真实 SQLAlchemy + 临时 SQLite 文件；仓储与迁移（`alembic upgrade head` 后表结构断言）；用**假检测器/假特征提取器** + 样例图片/由图片生成的样例视频跑完整流水线；Web API 与真实（临时）数据库 | 无摄像头、无模型权重 | 秒级~十几秒，每次提交运行 |
| 端到端测试 `tests/e2e` | 通过 Web 管理 API：登录 → 改密 → 创建人员/权限 → 注册（上传，走假推理端口） → 注入模拟通行 → 查询事件 → 读取抓拍图 → 导出 CSV → 保留期清理后查询 | 假推理实现端口或进程内组装 | 每次提交运行 |
| 模型冒烟（可选标记 `@pytest.mark.models`） | 若 `models/manifest.json` 存在：校验 sha256、加载 ONNX、对样例图检测并断言人脸数、对同一人两张图断言相似度 > 陌生人；无权重则跳过 | 真实权重（不入库、CI 不跑） | 开发者本机 |

**可测性设计（实现时必须遵守）**：

1. **时钟注入**：所有"现在"来自 `Clock` 端口（`SystemClock` / `FakeClock`）；领域函数接受 `now` 参数。权限时段、有效期、冷却、保留期清理全部用假时钟测边界。
2. **推理可替换**：`FaceDetector`、`FaceAligner`、`FaceEmbedder`、`LivenessChecker`、`Tracker` 都是 `application.ports` 中的 Protocol；集成测试给假实现（例如按测试用例返回预置框/预置特征向量的 `ScriptedDetector`、`HashEmbedder`——把图片内容映射成固定向量以构造"同人同向量"）。
3. **输入源可替换**：`FrameSource` 端口 + `FileFrameSource`（样例视频），测试中可用"逐帧推送"的 `FakeFrameSource`；不依赖真实摄像头。
4. **AABB 不依赖网络**：`InferenceClient` 是端口，集成测试用进程内假实现（`FakeInferenceClient` 直接调用 `extract` 逻辑）或 `httpx.MockTransport`；真实 HTTP 用 `httpx.ASGITransport` 测内部路由。
5. **测试夹具（`tests/fixtures/`）**：少量许可清晰的样例人脸图（建议使用可自由再分发的合成/公开数据集样例，并在 `fixtures/README.md` 注明来源与许可；不要放真实同事照片）；样例视频由脚本从样例图合成（如 2 张图各停 2 秒），避免二进制大文件入库；图片体积控制在几十 KB。
6. **TDD 推进**：先写领域测试（红）→ 实现至绿 → 重构；每个里程碑的验收条目对应至少一个自动化测试或明确的手工演示步骤。

### 10.2 关键测试用例清单（最小集合）

| 模块 | 用例（均为"给定…当…则…"） |
| --- | --- |
| 权限—有效期 | 起止均空 = 不限；当天 = `valid_from` 允许、前一天拒绝；当天 = `valid_until` 允许、后一天拒绝；`valid_from > valid_until` 保存被拒 |
| 权限—时段 | 无规则 = 全天；普通时段 `[08:00, 18:00)`：07:59 拒、08:00 允、17:59 允、18:00 拒；星期位掩码：仅周一规则周二同一时刻拒；跨午夜周一 22:00–02:00：周一 21:59 拒、22:00 允、23:59 允、周二 00:00 允、01:59 允、02:00 拒、周日 23:00（仅周一掩码）拒；多条规则并集；**时区**：UTC 时间 2026-12-22T00:30Z 在 `Asia/Shanghai` 为 08:30 本地，按本地判断；夏令时边界仅记录为已知限制不测跳变 |
| 权限—状态 | `disabled` 即使时段与有效期都满足仍拒，原因 `person_disabled` |
| 开放集匹配 | 空底库 → 陌生人；`top1 == threshold` → 匹配；`top1 < threshold` → 陌生人；同人多模板取最高（模板分数 [0.30, 0.62] → 0.62）；top1 与 top2 差 < `ambiguity_margin` → `ambiguous_match`（开启时）；margin 为 0 时取 top1 |
| 多人同框决策 | 1 张已授权脸 = `allowed`；2 张脸（均授权）= 均 `denied/multiple_faces`，`face_count=2`；1 授权 + 1 陌生人 = 均 `denied/multiple_faces`；2 张（1 授权 + 1 质量不合格轨迹）= 授权者 `denied/multiple_faces`；质量不合格脸不单独产生事件；单人停用 = `person_disabled`；陌生人单人 = `stranger` |
| 原因码优先级 | 多脸 + 陌生 → `multiple_faces`；停用 + 过期 → `person_disabled`；过期 + 时段外 → `permission_expired` |
| 去重—轨迹 | 同一轨迹多帧只触发一次；轨迹内身份刷新不再触发 |
| 去重—冷却 | 轨迹 A 触发人员 P 后 3 s 内新轨迹 B（再次识别为 P）不触发；5 s 后触发；`cooldown=0` 时立即触发；陌生人全局键：2 s 内第二个陌生轨迹不触发；冷却表过期条目清理 |
| ByteTrack | 匀速运动轨迹预测误差在阈值内；高分框匹配、低分框二阶段挽回、未匹配高分框新建；新轨迹命中 2 次才确认、命中 1 次丢失不确认；丢失 1..30 帧保留、第 31 帧仍未匹配才删除；匹配拒绝（IoU 低于阈值）不产生错误匹配；空检测输入不报错；贪心匹配与暴力最优在构造的 3×3 小例上一致 |
| 质量规则 | 恰好 1 张脸通过；0 张/2 张拒绝并返回原因；框短边 < 80、比例 < 0.03、检测分 < 0.6、清晰度 < 60 分别拒绝；边界等号（如尺寸恰为 80）按配置定义测试 |
| 人脸对齐 | 用合成五点（已知仿射变换）验证输出 112×112 后五点贴近参考点（误差 < 1 px）；退化点集返回失败 |
| 流水线集成 | 样例视频（含 1 人停留 3 s）跑假检测/假特征：恰好 1 条事件、`allowed`、抓拍图存在；随后第二人进入画面：新事件 `multiple_faces`；同一人再次出现（冷却内）不重复；陌生人出现记录 `stranger` 且有图 |
| 底库快照 | 人员停用进入快照且保留身份；模型版本不匹配模板被跳过并计数；重载后新快照原子生效；版本轮询发现变更触发重载；重载失败保留旧快照并置 `stale` |
| 数据库 | 迁移从空库升到 head 成功；唯一约束（person_no）；外键；WAL 生效；写锁竞争下重试成功（可用并发线程模拟）；事件按 `occurred_at` 与 `person_id` 查询走索引（`EXPLAIN QUERY PLAN` 断言，可选） |
| 保留期 | 假时钟：31 天前事件的图被清、事件仍在且 `snapshot_status=expired`；91 天前事件被删；昨天事件不受影响；孤儿文件（无事件行、25 小时前）被删、新文件（1 小时内）保留；分批与重复执行幂等；`snapshots_days > events_days` 配置被拒 |
| 认证 | 错误口令 401；5 次失败后 429；首次 `must_change_password=true` 时其他接口 403；改密旧会话失效、当前保留；登出后 401；会话空闲超时；Cookie 无明文令牌入库 |
| 回归 | 上传非图片（魔数校验）415；超大文件 413；`person_no` 重复 409；删除人员路由 405；CSV 含 `=1+1` 姓名时输出前置 `'`；抓拍图已过期时 404 |

### 10.3 开发里程碑（每阶段可演示的增量）

依赖关系：M1 与 M2 可并行；M3 依赖 M1、M2 的端口定义；M4 依赖 M3；M5 依赖 M2（人员/事件仓储）并可在 M3 完成后联调注册与预览；M6 依赖 M5 的 API 契约（可先用 Mock 提前做页面）；M7 依赖 M4、M5、M6。

| 阶段 | 内容 | 完成标志（演示/验证） |
| --- | --- | --- |
| **M0 工程骨架** | 仓库初始化（MIT、`.gitignore`、README 骨架、CONTRIBUTING、CHANGELOG）、uv 与 `pyproject.toml`、配置加载 + 校验 + 示例配置、结构化日志、Alembic 初始空迁移、pytest/ruff 配置、import-linter 规则 | `uv run pytest` 与 `ruff check` 通过；`python -m face_access.web --check-config` 能给出清晰配置错误；CI（可选 GitHub Actions）跑 lint + 单测 |
| **M1 领域核心** | `domain`：人员、权限判定、开放集匹配、决策与原因码、去重、质量规则、保留期计算；ByteTrack 全实现；全部单测 | `pytest tests/unit` 全绿；示例：命令行打印"某人员在某时刻某画面人数下的通行决策"演示用例 |
| **M2 存储与媒体** | ORM + 完整迁移、仓储、媒体存储（原子写、路径安全）、schema 版本常量、SQLite PRAGMA/WAL/重试 | 迁移到 head 后表/索引与第 4 章一致；仓储 CRUD 与并发重试集成测试通过 |
| **M3 推理引擎与流水线** | 配置驱动的 EP 选择与回退、清单校验、YOLO 检测、对齐、特征提取、参数化假实现、跟踪器接入、`pipeline_service` 单帧编排、`GallerySnapshot` 与重载、文件/样例视频输入源 | 本机（开发机）对样例视频真实模型跑通：事件写入数据库、抓拍图生成；`@pytest.mark.models` 冒烟通过；用假模型的全链路集成测试通过；打印单帧各阶段耗时 |
| **M4 推理服务进程** | 内部 HTTP（健康、MJPEG、抓拍/提取、底库重载/状态）、取流线程（RTSP/USB/文件 + 重连）、流水线线程、FrameHub、事件写入含重试与抓拍、Noop 执行器、liveness 空实现、运行状态统计、systemd unit 草稿 | `uvicorn` 启动后：浏览器打开 `/internal/preview.mjpg` 看到标注画面；拔掉/断开输入源后自动重连且健康显示 `reconnecting`；`/internal/health` 返回完整字段 |
| **M5 Web 管理服务** | 迁移执行、管理员初始化与改密、会话与安全检查、人员/权限/模板/事件/导出/预览/状态全部路由、推理客户端、保留期清理调度、静态托管、错误信封 | 用 `curl`/OpenAPI 页面完成：登录 → 建人员 → 上传注册（触发重载） → 查询事件 → 导出 CSV；首次启动未配初始口令时报错清晰；清理任务日志可见 |
| **M6 前端 SPA** | Vue 3 + Vite + TS + Element Plus：登录/强制改密、布局与状态条、实时预览 + 抓拍注册、人员列表/新增/编辑/停用/权限时段编辑（含跨午夜提示）、人脸注册与模板管理、通行事件查询（筛选/详情/抓拍图）、CSV 导出 | `npm run build` 产物由 Web 服务托管，浏览器完整走通全部页面；开发期 `npm run dev` 代理正常 |
| **M7 联调与生产化** | 真实 RTSP 源（IPC 或本机 `ffmpeg`/`mediamtx` 模拟 RTSP 流）联调；小测试集阈值校准并写回配置；性能测量（GPU/CPU 两种，记录实测）；systemd 两服务在 Linux 上实际托管验证；断网/断电/磁盘满/模型缺失故障演练；README 与运维文档 | 演示脚本：真实摄像头前 1 人刷脸 ≤ 1 s 内出现 `allowed` 事件与抓拍图；2 人同框均 `denied/multiple_faces`；重启设备后两服务自启、事件可查；清理任务按配置生效 |
| **M8（后续，不在第一版范围）** | 活体检测接入、电锁/韦根执行器、多摄像头、Prometheus 指标、人员批量导入等 | 接口已在 M1/M4 预留，按需另立 ADR |

---

## 11. 待补充术语清单（已补充至 `GLOSSARY.md`）

以下术语已按现有格式（术语 + 释义 + 可选 `_Avoid_`）补充进 `GLOSSARY.md`，保留原清单供对照：

| 建议术语 | 建议释义（草案） | 备注 |
| --- | --- | --- |
| 人脸模板 | 一名**人员**的一张注册照经**人脸检测**、对齐、特征提取后得到的特征向量及留档人脸图 | 对应 `face_template`；`_Avoid_`: 人脸样本 |
| 人脸特征 | **人脸检测**框出并对齐后由人脸特征模型提取的定长向量（512 维），用于余弦相似度比对 | `_Avoid_`: 特征码 |
| 人脸对齐 | 利用五点关键点将人脸做旋转/缩放/平移变换到统一 112×112 标准姿态的预处理步骤 | 本文新引入，实现中大量出现 |
| 抓拍图 | **通行事件**（或注册）发生时保存的标注画面或对齐人脸图 | 本文已使用"抓拍图"；`_Avoid_`: 截图、快照图 |
| 推理服务 | 独占摄像头、执行人脸检测/跟踪/识别与**通行决策**并写**通行事件**的进程 | ADR-0004 中的进程，需固定名称 |
| Web 管理服务 | 提供管理员登录、人员/**人脸注册**管理、**通行事件**查询导出并托管前端的进程 | ADR-0004 中的进程，需固定名称 |
| 跟踪轨迹 | 目标跟踪器对同一张连续出现的人脸维护的状态，以 `track_id` 标识，跨帧存活直至丢失超时 | 与"人员"（已登记身份）区分 |
| 冷却时间 | 同一身份在一次**通行事件**后，再次出现时被抑制重复记录的时长（默认 5 秒） | 去重规则术语 |
| 人脸质量校验 | **人脸注册**（及识别）前对图像做人脸数、尺寸、检测置信度、清晰度检查的规则 | 注册校验的正式名称 |

另：`GLOSSARY.md` 已有的"**陌生人**""**通行权限**""**通行决策**""**通行事件**"在本文中均按原义使用。本文未使用"人脸库""录入""刷脸"等同义词。

---

## 12. 开放问题与确认结果

以下事项已于 2026-12-22 由用户全部确认，均按"默认/倾向"方案执行（其中 Q1 形成 ADR-0006）；第 11 章待补充术语已同步写入 `GLOSSARY.md`。保留原始问题供追溯：

| # | 问题 | 本文默认/倾向 | 需在何时决定 |
| --- | --- | --- | --- |
| Q1 | **模型权重许可证**：检测候选权重（Ultralytics 系）通常为 AGPL-3.0，特征候选（InsightFace 系）可能限非商业；而仓库为 MIT。是否接受、或改选许可兼容权重？ | 倾向先核实并优先选 MIT/Apache/BSD 许可且质量相当的权重；如无合适替代，由用户明确接受许可条款并调整仓库许可声明或使用范围 | M3 拉取权重前（M0 可先继续） |
| Q2 | **相似度阈值默认值与确认次数**：`0.45` / `confirm_hits=2` / 质量阈值均为占位 | 按 5.10 在自建小测试集上校准，写入 `config.yaml` 与校准记录 | M7 上线前；M3 可用占位值跑通 |
| Q3 | 注册照是否只保留**对齐后 112×112 人脸图**（本文默认），还是需要同时保留原始上传图用于人工留档？ | 只保留对齐图（省空间、与特征一致）；原图可另存需增加字段与清理策略 | M2 定表结构前（影响 `face_template` 字段） |
| Q4 | **陌生人的冷却口径**：所有陌生人共用一个冷却键（默认，5 秒内最多记一条陌生人事件）是否满足审计需求？若要求"每个陌生人都记录"，需引入陌生人照片聚类/去重，成本显著上升 | 全局冷却键，简单可解释 | M1 领域实现前 |
| Q5 | 管理后台是否强制 HTTPS（自签名证书）而非默认 HTTP？本文默认 HTTP + 局域网边界声明，提供 `web.session.secure` 开关 | HTTP + 文档声明；若用户局域网不可信，建议加反向代理 TLS | M5/M7 部署前 |
| Q6 | 检测模型输入尺寸与 `detect_fps` 在目标边缘 CPU 上能否满足 ≤ 1 s 端到端（3.2 预算合计约 0.7~1.0 s 最坏）？目标边缘设备型号与实测需在 M7 完成 | 先用 640 / 5 FPS；超标则按 3.2 优化顺序调整（降输入尺寸、提 fps、`confirm_hits=1`） | M7 |
| Q7 | `hungarian` 可选依赖 scipy 是否随默认安装？本文默认只用纯 NumPy 贪心，scipy 为可选 extra | 不默认安装 scipy；若测试显示贪心匹配质量不可接受再启用 | M1 实现时即可确认（当前默认已明确） |
| Q8 | 标注中文文字需要字体文件（OpenCV 的 `putText` 不支持中文）；Linux 边缘设备需安装字体并配置 `pipeline.annotation_font_path`，找不到时退回英文标注 | 新增配置项；找不到中文字体时降级为英文/编号标注并 WARNING，不阻塞运行 | M4 实现标注前 |
| Q9 | 事件列表是否需要"最近 N 天"快捷筛选、今日统计看板？ | 第一版只做筛选 + 分页 + 导出；看板列为可选增强 | M6 前端设计前（非阻塞） |

---

*文档结束。图表源文件见 `docs/diagrams/`：`01-system-architecture.drawio`、`02-recognition-pipeline-flow.drawio`、`03-registration-flow.drawio`、`04-sequence-recognition.drawio`、`05-retention-cleanup.drawio`、`06-er-diagram.drawio`。*





