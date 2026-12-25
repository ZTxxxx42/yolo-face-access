# YOLO 门禁人脸识别系统（yolo-face-access）

> **用途声明**：本项目仅用于个人学习与工程实践（非商业用途）。仓库代码采用 MIT 许可；所使用的人脸检测 / 识别模型权重**不随仓库分发**，其许可可能包含 AGPL-3.0 或非商业条款，使用前请自行核实，详见 [ADR-0006](docs/adr/0006-model-weights-license.md)。

在边缘设备上运行的**门禁人脸识别系统**：接入 IPC 摄像头（RTSP）实时视频与单张图片，完成人脸检测、1:N 身份识别、通行决策、通行记录与人员管理，以无人值守后台服务运行。

## 文档

| 文档 | 说明 |
| --- | --- |
| [docs/DESIGN.md](docs/DESIGN.md) | 系统设计文档（v1.0，已确认） |
| [docs/MODEL_WEIGHTS.md](docs/MODEL_WEIGHTS.md) | 模型权重下载、清单填写与校验指引 |
| [docs/EVALUATION.md](docs/EVALUATION.md) | 人脸识别离线评测记录（LFW 1:1、开放集 1:N、CPU/GPU 性能基准）与本机端到端功能验证 |
| [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) | 业务流程演示指南（非技术人员版）：演示前准备、分幕操作脚本、常见问题与恢复现场 |
| [GLOSSARY.md](GLOSSARY.md) | 领域术语表（规范用语） |
| [docs/adr/](docs/adr/) | 架构决策记录（ADR-0001 ~ ADR-0006） |
| [docs/diagrams/](docs/diagrams/) | 架构 / 流程 / 时序 / ER 图（.drawio 源文件） |
| [deploy/](deploy/) | systemd unit 与部署环境变量示例（见“部署与运维”） |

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
- 社区权重在自有数据上的准确率有限，默认阈值 `0.45` 为经验占位值；上线前需在真实门禁样本上重新校准（评测工具与已测得结果见 [docs/EVALUATION.md](docs/EVALUATION.md)）。本机 USB 摄像头端到端实测中同一人的相似度在 0.4094~0.9529 间波动，0.4094 低于 `0.45` 被判为陌生人，存在误拒风险（见 [docs/EVALUATION.md](docs/EVALUATION.md) 第 5.4 节）。

## 开发状态

当前版本 **v1.0.0**（变更记录见 [CHANGELOG.md](CHANGELOG.md)），按 [docs/DESIGN.md](docs/DESIGN.md) 第 10 章的里程碑 M0 ~ M7 完成第一版实现：

- [x] 需求追问与设计确认（DESIGN v1.0、ADR 0001~0006、GLOSSARY）
- [x] M0 工程骨架
- [x] M1 领域核心
- [x] M2 存储与媒体
- [x] M3 推理引擎与流水线
- [x] M4 推理服务进程
- [x] M5 Web 管理服务
- [x] M6 前端 SPA
- [x] M7 联调与生产化（软件部分：CI、Docker 中 systemd unit 静态校验、部署与运维文档、模型离线校验脚本、离线评测脚本、真实权重 CPU/GPU 路径冒烟与双进程 E2E、CPU/GPU 性能基准、LFW 1:1 与开放集 1:N 离线评测、本机 USB 摄像头端到端验证（CPU 路径））
  - 待真机验证项（由 [issue #13](https://github.com/ZTxxxx42/yolo-face-access/issues/13) 跟踪）：真实 RTSP/IPC 摄像头联调、GPU 下端到端验证、真实门禁样本阈值校准、真实 Linux 目标机 systemd 启动验证（含 GPU 场景）。

前端依赖安装、开发、构建、单元测试与 Playwright E2E 的运行命令见 [CONTRIBUTING.md](CONTRIBUTING.md) 第 3 节。

## 模型权重

模型权重不随仓库分发。请先阅读 [ADR-0006](docs/adr/0006-model-weights-license.md) 了解许可边界，再按 [docs/MODEL_WEIGHTS.md](docs/MODEL_WEIGHTS.md) 下载权重、计算 `size_bytes` 与 `sha256`、填写 `models/manifest.json` 并校验（`uv run pytest -m models tests/unit/inference/test_models_smoke.py -v`）。`models/*.onnx`、`models/manifest.json` 与 `config/config.yaml` 均不入库，请勿提交。

## 评测与性能基准

`scripts/evaluate_recognition.py` 提供离线评测（只读本地数据集目录，不联网、不写数据库；检测、对齐与特征提取复用运行时链路）：

```bash
uv run python scripts/evaluate_recognition.py --help          # 三种模式：lfw-verify / open-set / benchmark

# LFW 1:1 验证（可选 --quality-mode runtime 观察质量门控影响）
uv run python scripts/evaluate_recognition.py lfw-verify --dataset-dir <LFW 目录> --json-out <输出.json>

# 开放集 1:N（切分确定可复现；--register-count 每身份注册张数，--split-out 导出切分清单）
uv run python scripts/evaluate_recognition.py open-set --dataset-dir <数据集目录> --register-count 1 --json-out <输出.json>

# 性能基准（默认 CPU 与 GPU 两组提供者，--samples 控制样本数）
uv run python scripts/evaluate_recognition.py benchmark --dataset-dir <数据集目录> --samples 100 --json-out <输出.json>
```

数据集来源、参数含义、指标口径与已测得结果（LFW、开放集、CPU/GPU 耗时及局限）见 [docs/EVALUATION.md](docs/EVALUATION.md)；默认阈值 `0.45` 仍为占位值。

## 部署与运维

系统面向 Linux 边缘设备部署，由两个 systemd 服务组成（`face-access-web.service` 与 `face-access-inference.service`），共用服务用户 `faceaccess` 与同一 SQLite 数据库。部署前请先阅读 [docs/DESIGN.md](docs/DESIGN.md) 第 2.5 节与第 9.6 节；unit 文件位于 [`deploy/systemd/`](deploy/systemd/)，环境变量模板见 [`deploy/face-access.env.example`](deploy/face-access.env.example)。

> 注册照、抓拍图与人脸特征向量属于个人敏感信息：系统仅应在受信任局域网内运行，部署者应遵守当地个人信息保护要求（告知、最小化、按保留期自动删除）。

### 1. 目标主机准备

目录与权限约定：

```text
/opt/face-access/                 # 代码、.venv、models/、frontend/dist/（root 所有，faceaccess 只读可执行）
/etc/face-access/config.yaml      # 主配置（root:faceaccess，640）
/etc/face-access/face-access.env  # 环境变量（root:faceaccess，600）
/var/lib/face-access/             # 数据目录：face_access.db、media/（faceaccess:faceaccess，750，可写）
```

目标机需先安装 [uv](https://docs.astral.sh/uv/)（Python 由 uv 管理）；以下命令以 root 或具备对应目录写权限的部署账户执行。

**服务用户**（USB 摄像头需要 `video` 组；系统用户、不可登录）：

```bash
sudo useradd --system --no-create-home --shell /usr/sbin/nologin --groups video faceaccess
# 若用户已存在：sudo usermod -aG video faceaccess
# 用 ls -l /dev/video* 核对设备属组；GPU 场景另见下文“GPU 组配置”
```

**代码、依赖与前端构建产物**（`/opt/face-access` 对服务用户保持只读）：

```bash
sudo install -d -m 755 -o root -g root /opt/face-access
sudo git clone <仓库地址> /opt/face-access        # 或把发布代码同步到该目录
cd /opt/face-access
sudo uv sync --extra cpu                          # 无 GPU / CPU 推理；GPU 用 --extra gpu（互斥，见下文）
# 生产环境可加 --no-dev 不安装测试/开发依赖；严格按锁文件安装可加 --frozen

# 前端静态资源：在 /opt/face-access/frontend 构建（或在开发机构建后把 dist/ 同步到 /opt/face-access/frontend/dist/）
cd /opt/face-access/frontend && npm ci && npm run build
sudo chown -R root:root /opt/face-access
sudo chmod -R a+rX /opt/face-access               # 确保 faceaccess 可读可执行
```

**数据目录与配置目录**：

```bash
# 数据目录：服务以 faceaccess 身份写入 SQLite 与 media/
sudo install -d -m 750 -o faceaccess -g faceaccess /var/lib/face-access

# 配置目录与主配置
sudo install -d -m 750 -o root -g faceaccess /etc/face-access
sudo install -m 640 -o root -g faceaccess /opt/face-access/config/config.example.yaml /etc/face-access/config.yaml
sudo editor /etc/face-access/config.yaml
```

`/etc/face-access/config.yaml` 至少确认以下项（**相对路径相对配置文件所在目录解析**，集中部署时请写绝对路径）：

```yaml
app:
  data_dir: /var/lib/face-access
  models_dir: /opt/face-access/models
web:
  static_dir: /opt/face-access/frontend/dist
camera:
  source_type: rtsp          # 按实际改为 rtsp / usb / file；RTSP 地址与口令用环境变量提供
logging:
  file: null                 # 默认写 stdout 由 journald 收集；如需写文件见下文
admin:
  initial_password: null     # 初始口令只通过环境变量提供
```

**模型权重**（不入库）：按 [docs/MODEL_WEIGHTS.md](docs/MODEL_WEIGHTS.md) 下载权重、填写 `manifest.json`，放到 `/opt/face-access/models/`（默认读取 `manifest_path: {models_dir}/manifest.json`），并确认 `faceaccess` 可读：

```bash
sudo install -d -m 755 -o root -g root /opt/face-access/models
# 放入 *.onnx 与 manifest.json（权限 644，属主 root）
```

**环境变量文件**（权限必须 600，真实口令与 RTSP 凭据不入库）：

```bash
sudo install -m 600 -o root -g faceaccess /opt/face-access/deploy/face-access.env.example /etc/face-access/face-access.env
sudo editor /etc/face-access/face-access.env
```

按文件内注释替换所有示例值：`FACE_ACCESS_CONFIG=/etc/face-access/config.yaml`、`FACE_ACCESS__APP__DATA_DIR=/var/lib/face-access`、管理员初始口令 `FACE_ACCESS__ADMIN__INITIAL_PASSWORD`（≥ 10 字符，未提供时 Web 服务拒绝启动）；使用 RTSP 时填写 `FACE_ACCESS__CAMERA__RTSP__URL`，未使用时删除或注释。CPU 设备建议保留 `FACE_ACCESS__MODELS__PROVIDERS_PRIORITY='["CPUExecutionProvider"]'`（外层单引号用于保护 systemd EnvironmentFile 解析，见示例文件说明）。

首次登录管理后台并完成强制改密后，请删除 `/etc/face-access/face-access.env` 中的 `FACE_ACCESS__ADMIN__INITIAL_PASSWORD` 行（数据库已有管理员记录后该变量会被忽略，但明文留存没有必要）。修改环境变量文件后需重启相关服务才会生效。

**安装并启动 systemd 服务**：

```bash
sudo install -m 644 -o root -g root /opt/face-access/deploy/systemd/face-access-web.service /etc/systemd/system/
sudo install -m 644 -o root -g root /opt/face-access/deploy/systemd/face-access-inference.service /etc/systemd/system/
sudo systemctl daemon-reload

# 先启动 Web：它是数据库迁移（alembic upgrade head）的唯一执行者，并负责首次初始化管理员
sudo systemctl enable --now face-access-web.service
curl -fsS http://127.0.0.1:8000/api/healthz     # 期望 {"status":"ok"}；刚启动时迁移可能尚未完成，可稍候重试或查看 journalctl

# 确认 Web 就绪后再启动推理服务
sudo systemctl enable --now face-access-inference.service
```

顺序原因（DESIGN 决策 D1）：Web 启动时独占执行 Alembic 迁移；推理服务启动时只校验数据库 schema 版本与模型清单，不执行迁移。若 Web 尚未完成迁移，推理服务以非零码退出并按 `Restart=always` 每 3 秒重试；60 秒内失败超过 5 次会触及 `StartLimit` 停止重试，此时先修复 Web，再执行 `sudo systemctl reset-failed face-access-inference.service && sudo systemctl start face-access-inference.service`。

### 2. 升级顺序

迁移只向前，降级不保证；升级前先备份数据库与配置（`sqlite3` 由 `sqlite3` 软件包提供）：

```bash
sudo sqlite3 /var/lib/face-access/face_access.db ".backup '/var/backups/face-access-$(date +%F).db'"
sudo cp -a /etc/face-access/config.yaml /etc/face-access/face-access.env /var/backups/
```

```bash
# 1. 停止服务（先推理后 Web）
sudo systemctl stop face-access-inference.service face-access-web.service

# 2. 更新代码与依赖
cd /opt/face-access && sudo git pull --ff-only
sudo uv sync --extra cpu                  # GPU 主机用 --extra gpu；CPU/GPU 切换时先删除 .venv/ 再同步

# 3. 更新前端静态资源：在 /opt/face-access/frontend 下 npm ci && npm run build，
#    或把开发机构建的 dist/ 同步到 /opt/face-access/frontend/dist/
sudo chown -R root:root /opt/face-access && sudo chmod -R a+rX /opt/face-access

# 4. 如 unit 文件有改动：重新复制到 /etc/systemd/system/ 后执行
sudo systemctl daemon-reload

# 5. 先启动 Web（执行新的数据库迁移），确认健康后再启动推理
sudo systemctl start face-access-web.service
curl -fsS http://127.0.0.1:8000/api/healthz
sudo systemctl start face-access-inference.service

# 6. 查看日志确认迁移、模型加载与取流均正常
sudo journalctl -u face-access-web -u face-access-inference -n 100 --no-pager
```

替换特征模型（embedder）属于破坏性变更：旧模板因模型标识不匹配会被跳过，需要重新注册全部人脸模板。

### 3. GPU 组配置

- **x86 + NVIDIA（onnxruntime-gpu / CUDAExecutionProvider）**
  - 安装 GPU 版运行时：`sudo rm -rf /opt/face-access/.venv && cd /opt/face-access && sudo uv sync --extra gpu`（与 `--extra cpu` 互斥，不可混装）；需本机具备与 `onnxruntime-gpu` 版本匹配的 NVIDIA 驱动与 CUDA/cuDNN 运行库，并让推理服务进程的库搜索路径包含运行库目录（如 systemd `Environment=LD_LIBRARY_PATH=...`）。**缺失 cuDNN 等运行库时不会回退 CPU**：CUDA EP 会话创建成功但首次推理失败，推理服务以 `ModelLoadError` 启动失败；仅在配置的 EP 均不可用或会话创建阶段失败时才回退 CPU（详见 [docs/MODEL_WEIGHTS.md](docs/MODEL_WEIGHTS.md) 第 7 章，Windows 开发机实测步骤见 7.1.1 节）。
  - 在 `/etc/face-access/config.yaml` 或环境变量中将 `models.providers_priority` 设为 `["CUDAExecutionProvider","CPUExecutionProvider"]`。
  - 在 `/etc/systemd/system/face-access-inference.service` 中将 `SupplementaryGroups=video` 改为 `SupplementaryGroups=video render`（组名按发行版与 `ls -l /dev/video* /dev/nvidia*` 的属组调整；缺少 `render` 组可省略或按发行版创建）；确认 `/dev/nvidia*`、`/dev/nvidiactl`、`/dev/nvidia-uvm` 对 `faceaccess` 可读写（必要时用 udev 规则调整属组）。不要添加 `PrivateDevices=yes`，否则会隐藏摄像头与 GPU 设备节点。修改后执行 `sudo systemctl daemon-reload && sudo systemctl restart face-access-inference.service`。
  - 验证实际执行器：`sudo journalctl -u face-access-inference -g model_loaded`，或查看 `curl -sS http://127.0.0.1:8100/internal/health` 的 `models.*.providers`；若配置的 EP 均不可用或会话创建失败会记录 `model_provider_fallback` 告警并回退 CPU，若 CUDA 会话创建成功但运行库缺失则启动失败（见上一条）。开发机（Windows 11 + RTX 4060）上的实测性能与离线评测见 [docs/EVALUATION.md](docs/EVALUATION.md)，Linux GPU 主机与 GPU 端到端仍属待验证项。
- **Jetson Orin（CUDA / TensorRT EP）**：同样使用 `SupplementaryGroups=video render`；需选择与 JetPack/L4T 版本匹配的 `onnxruntime-gpu` 构建（PyPI 默认轮子可能不适用于 aarch64 Jetson，必要时将 NVIDIA 提供的对应 wheel 安装进 `.venv`）。`nvpmodel`、`jetson_clocks` 属系统层配置，本 unit 不涉及。
- **RK3588 / 无 GPU 的 x86**：保持 `uv sync --extra cpu` 与 unit 默认配置（`SupplementaryGroups=video`、`providers_priority` 仅 CPU）。

**日志写到 `/var/log/face-access`**：默认日志为 stdout → journald；若在 `config.yaml` 设置 `logging.file: /var/log/face-access/face-access.log`（应用按 10 MB × 5 自动轮转），由于 `ProtectSystem=strict` 将系统目录挂为只读，需要：

```bash
sudo install -d -m 750 -o faceaccess -g faceaccess /var/log/face-access
```

并分别在两个 unit 中把 `ReadWritePaths=/var/lib/face-access` 改为 `ReadWritePaths=/var/lib/face-access /var/log/face-access`，然后 `sudo systemctl daemon-reload` 并重启两个服务。（也可以只写 journald，不改 unit。）

### 4. 常用运维命令

```bash
# 服务状态与重启（修改配置或代码后：先重启 Web，再重启推理）
systemctl status face-access-web.service face-access-inference.service
sudo systemctl restart face-access-web.service
sudo systemctl restart face-access-inference.service
sudo systemctl daemon-reload                                 # 修改 unit 文件后执行
sudo systemctl reset-failed face-access-inference.service    # 触发 StartLimit 后重置计数

# 日志（json 结构化日志，默认由 journald 收集）
sudo journalctl -u face-access-web -u face-access-inference -f
sudo journalctl -u face-access-inference -n 200 --no-pager
sudo journalctl -u face-access-web -p warning --since "24 hours ago"
sudo journalctl -u face-access-web -u face-access-inference --disk-usage
sudo journalctl --vacuum-time=30d                    # 清理 journal 历史日志（按时间）
sudo journalctl --vacuum-size=500M                   # 或按大小；全局上限见 /etc/systemd/journald.conf 的 SystemMaxUse
```

**保留期清理**：Web 服务每日按 `retention.cleanup_time`（默认 03:00 本地时间）自动清理过期通行事件（`retention.events_days`，默认 90 天）与抓拍图（`retention.snapshots_days`，默认 30 天，须 ≤ 事件天数）；启动后延迟 60 秒也会执行一次。也可在管理界面手动触发（或登录后调用 `POST /api/system/retention/run`），结果见 `GET /api/system/status` 的 `web.retention`，日志事件为 `retention_run_finished`。请按实际日通行量估算磁盘（抓拍图约 100~200 KB/张）并据此调整保留天数。

**健康检查**：

```bash
# Web 进程存活探针（无需登录，仅表示 Web 进程存活）
curl -fsS http://127.0.0.1:8000/api/healthz                         # {"status":"ok"}

# 推理服务内部健康（仅绑定 127.0.0.1:8100，需在设备本机执行；始终返回 200，看字段）
curl -sS http://127.0.0.1:8100/internal/health | /opt/face-access/.venv/bin/python -m json.tool
```

关注 `/internal/health` 的 `status`（`ok` / `degraded`）、`camera.state`（`streaming` / `reconnecting`）、`gallery.stale`、`models.*.providers` 与 `warnings`（例如媒体目录磁盘剩余 < 500 MB）。登录管理后台后，`GET /api/system/status` 会聚合 Web 与推理状态（页面顶部状态条同源）。

**时区与时间**：权限判定依据设备本地时钟，请设置时区并保持 NTP 同步，时间漂移会导致有效期/允许时段误判：

```bash
sudo timedatectl set-timezone Asia/Shanghai
timedatectl status        # 确认 System clock synchronized: yes
```

**备份建议**：每日用 `sqlite3 face_access.db ".backup ..."` 备份数据库并另行备份 `/etc/face-access/`（含凭据，备份文件权限须收紧）；`/var/lib/face-access/media/` 中的注册照与抓拍图可按需备份，其中特征已存于数据库，抓拍图按保留期清理、优先级较低。

## 许可

代码以 [MIT License](LICENSE) 发布；模型权重不包含在本仓库内，受其各自许可约束。
