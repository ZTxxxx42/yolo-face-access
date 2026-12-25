# 模型权重下载与配置指引

本文面向在本机或边缘设备上部署本项目的使用者与开发者，说明如何获取、放置、登记并校验人脸检测与特征提取两个 ONNX 模型权重。

- 适用范围：本地开发、个人学习与自托管部署。
- 相关文档：[docs/DESIGN.md](DESIGN.md) 第 8 章（模型资产清单与校验）、[ADR-0006](adr/0006-model-weights-license.md)（权重不入库与许可边界）、[models/manifest.example.json](../models/manifest.example.json)（清单模板）。
- 实现约定以代码为准：清单字段解析见 `src/face_access/infrastructure/vision/model_manifest.py`，加载与运行时校验见 `src/face_access/infrastructure/vision/loader.py`，执行器选择见 `src/face_access/infrastructure/vision/onnx_session.py`。

> 本文不提供任何权重下载直链，也不保证某个第三方权重的输入输出规格。候选权重需自行核实：下载后请用 ONNX 工具（如 `onnx`、Netron、`onnxruntime`）核对输入输出名称、形状、通道布局、关键点顺序与许可证，再据实填写 `models/manifest.json`。**清单与实际权重不一致时，启动校验会失败或识别结果错误。**
>
> 另附本仓库在 2026-12-22 / 2026-12-26 对一组实际权重的**本机实测记录**（见 6.5 节，不含权重文件与下载直链）与离线评测结果（[docs/EVALUATION.md](EVALUATION.md)）作为选型与排错参考；该记录不是仓库附带资产，权重与 `models/manifest.json` 仍须由你自行准备并核对许可证。

---

## 1. 为什么权重不入库与许可证警示

### 1.1 权重不入库

仓库代码采用 MIT 许可，但预训练模型权重体积大、来源与许可各不相同，因此**不随仓库分发**。`.gitignore` 已忽略以下本地文件：

```text
models/*.onnx
models/*.pt
models/manifest.json
config/config.yaml
```

仓库内仅保留模板文件 `models/manifest.example.json`、`config/config.example.yaml` 等示例。实际权重、实际清单与本地配置由部署者自行准备并校验 sha256。

### 1.2 许可证警示

| 模型类别 | 候选来源 | 可能适用的许可 | 对本项目的含义 |
| --- | --- | --- | --- |
| 人脸检测（YOLO face ONNX） | 基于 Ultralytics YOLOv8 / YOLO11 训练的社区人脸权重（如 `yolov8n-face`、`yolo11n-face` 一类） | 代码与由其导出的权重通常受 **AGPL-3.0** 约束 | 与仓库 MIT 声明存在潜在冲突；公开分发、对外提供服务或商业使用前必须核实并处理 |
| 人脸特征（ArcFace 类 ONNX） | InsightFace 系模型（如 MobileFaceNet / `w600k_mbf` 类）或其他开源 ArcFace 权重 | InsightFace 代码为 MIT，但官方预训练权重可能标注**仅限非商业研究** | 同样需逐个核实权重发布页的实际许可条款 |

- 本项目定位为**个人学习与工程实践（非商业用途）**，这是 ADR-0006 接受候选权重许可边界的前提。
- **商用、对外分发或对外提供服务前**，必须重新核实每个权重的许可，替换为许可兼容的权重或取得授权，并新写 ADR 取代 ADR-0006。
- 在 `models/manifest.json` 的 `license_note` 中记录你核实到的许可结论，在 `source_url` 中记录实际下载来源，便于日后追溯。
- 不要凭本文或候选名称推断许可；以权重发布方页面与实际附带文件为准。
- 一组实际核实的参考权重及其实测结论见 6.5 节；其中同样只记录来源类别与许可风险，不提供下载直链。

---

## 2. 两个模型角色与规格要求

运行时仅依赖 ONNX Runtime，两个模型必须是 `.onnx` 格式。**具体输入输出以 `models/manifest.json` 声明为准，而清单必须与实际权重完全一致。**

### 2.1 人脸检测模型（detector）

| 项目 | 约定 | 说明 |
| --- | --- | --- |
| 候选来源 | 基于 Ultralytics YOLOv8 / YOLO11 的人脸检测权重导出的 ONNX（常见社区名称如 `yolov8n-face`、`yolo11n-face`） | 需自行核对实际输入输出规格与许可证。也可在开发机用 Ultralytics 导出：`format=onnx, imgsz=640, opset=17, simplify=True, dynamic=False`（导出依赖属于 `export` extra，运行时不含 PyTorch / Ultralytics） |
| 示例文件名 | `yolo11n-face.onnx` | 取自 `models/manifest.example.json` 的示例值，可替换为实际文件名，但需同步修改清单 |
| 输入 | `1×3×640×640`，NCHW，RGB，float32，像素值 `0~1`，letterbox 等比缩放、灰边填充 `114` | 代码按 manifest 的 `input` 规格做预处理；输入边长须与 `models.detector.input_size` 一致 |
| 输出布局 | `yolov8-face-kpt20`：20 通道 = 4 框（`cx, cy, w, h`）+ 1 类别分数 + 5 个关键点 ×（`x, y, conf`）；`yolov5-face-kpt16`：16 通道 = 4 框 + 1 objectness + 1 类别分数 + 5 个关键点 ×（`x, y`） | 通道顺序与是否含 objectness 必须按实际导出核对，并在 manifest 中选择对应 `layout` |
| 输出形状 | 典型为 `(1, 20, 8400)`（或 `(1, 16, 8400)`）；若导出为 `(1, 8400, C)` 也可识别 | `manifest.output.shape` 必须与 ONNX 实际输出形状**完全一致** |
| 分值约定 | 解码器假定类别分数已过 sigmoid，位于 `[0, 1]`，不再重复做 sigmoid | 若权重输出的是原始 logits，分数阈值与 NMS 会失真，需核对导出设置 |
| 关键点 | 每人脸 5 个关键点，供 ArcFace 对齐使用 | 顺序见 2.3；与模型实际顺序不一致时通过 `keypoint_order` 声明 |

检测后处理（固定行为，无需配置）：按 `models.detector.conf_threshold` 过滤，IoU 超过 `models.detector.nms_iou` 抑制，最多保留 `models.detector.max_detections` 个目标；坐标反映射回原图像素。

### 2.2 人脸特征模型（embedder）

| 项目 | 约定 | 说明 |
| --- | --- | --- |
| 候选来源 | 轻量 ArcFace 类模型（MobileFaceNet 或类似 `w600k_mbf` 的 512 维模型）的 ONNX 导出或官方 ONNX | 需自行核对实际输入输出规格、预处理与许可证 |
| 示例文件名 | `arcface-mobilefacenet.onnx` | 取自 `models/manifest.example.json` 的示例值，可替换为实际文件名 |
| 输入 | `1×3×112×112`，NCHW，RGB，float32，归一化 `(x - 127.5) / 127.5` | 清单解析器硬性要求输入形状恰为 `[1, 3, 112, 112]`，`layout` 仅支持 `NCHW`，`color` 仅支持 `RGB`，`normalize` 目前仅支持 `minus127.5_div127.5` |
| 输出 | `(1, D)` float32，常见 `D = 512` | `D` 必须等于 manifest 的 `embedding_dim` 且与 `output.shape[1]` 一致 |
| L2 归一化 | 程序**一律再次做 L2 归一化**；`l2_normalized` 仅用于说明模型自身是否已归一化 | 模长过小或含 NaN / Inf 会抛出 `EmbeddingError` |

> 变更特征模型（文件名、sha256 或 `id` 变化）会改变 `embedder_version = "{manifest.id}:{sha256前12位}"`。已注册人脸模板记录的是旧版本，更换后旧模板会被底库快照跳过（`skipped_model_mismatch`），需要在管理界面重新注册。请先确定权重版本再注册人员。

### 2.3 五点关键点规范顺序

清单中的 `keypoint_order` 必须是以下 5 个名称的一个排列，顺序按**图像视角**（被摄者的右眼出现在画面左侧）：

```text
left_eye, right_eye, nose, left_mouth, right_mouth
```

对应 ArcFace 112×112 标准参考坐标：

| 点 | x | y |
| --- | --- | --- |
| 左眼 `left_eye` | 38.2946 | 51.6963 |
| 右眼 `right_eye` | 73.5318 | 51.5014 |
| 鼻尖 `nose` | 56.0252 | 71.7366 |
| 左嘴角 `left_mouth` | 41.5493 | 92.3655 |
| 右嘴角 `right_mouth` | 70.7299 | 92.2041 |

若候选检测模型的关键点顺序不同（例如先输出画面右眼），应把**模型实际顺序**填入 `keypoint_order`，代码会按名称重排为规范顺序；同时请用真实人脸图目视确认对齐后双眼水平、鼻尖居中。仅把顺序改对并不代表语义正确：清单校验只能检查 `keypoint_order` 是否为合法排列，无法自动识别模型真实语义。

---

## 3. 放置权重与准备配置

### 3.1 放置文件

1. 将两个 `.onnx` 文件放入模型目录，默认是仓库根目录下的 `models/`：

   ```text
   models/
   ├── manifest.example.json        # 仓库自带模板（入库）
   ├── manifest.json                # 由你复制并填写（不入库）
   ├── yolo11n-face.onnx            # 示例文件名，以实际为准（不入库）
   └── arcface-mobilefacenet.onnx   # 示例文件名，以实际为准（不入库）
   ```

2. 复制清单模板并修改：

   ```bash
   cp models/manifest.example.json models/manifest.json
   ```

   实际 `models/manifest.json` 已被 `.gitignore` 忽略，禁止提交入库。

3. `manifest.file` 必须是相对 `models_dir` 的 POSIX 风格路径（用 `/` 分隔），不能是绝对路径、不能含盘符、反斜杠、`.` 或 `..`。两个权重直接放在模型目录下时，填文件名即可（如 `yolo11n-face.onnx`）。一般不建议放子目录；如确需分组，可写 `detector/yolo11n-face.onnx`，但目录必须真实存在。

### 3.2 配置中的模型目录与路径（重要）

配置文件中的相对路径**统一相对于配置文件所在目录解析**（见 `docs/DESIGN.md` 第 7 章与 `config/config.example.yaml` 顶部说明）。因此：

- 若直接复制 `config/config.example.yaml` 为 `config/config.yaml`，其中 `app.models_dir: ./models` 会解析为 `config/models`，而**不是**仓库根目录的 `models/`。
- 请显式改为绝对路径（推荐，Windows 使用正斜杠或加引号），或相对 `config/` 的 `../models`。

推荐在 `config/config.yaml` 中这样配置模型相关项：

```yaml
app:
  # 相对路径相对 config.yaml 所在目录解析；也可写绝对路径
  models_dir: ../models
  # Windows 绝对路径示例（YAML 建议用正斜杠或加引号）：
  # models_dir: "C:/Users/你的用户名/Desktop/YOLO图像识别/models"

models:
  manifest_path: null               # 默认 {models_dir}/manifest.json
  providers_priority:               # 按序选择本机可用的 ExecutionProvider
    - CUDAExecutionProvider
    - CPUExecutionProvider          # 无 GPU 的机器会自动跳过 CUDA，见第 7 节
  detector:
    file: null                      # 留空 = 以 manifest 为准；填写时必须与 manifest.file 完全一致
    input_size: 640                 # 必须与 manifest.detector.input.shape 的边长一致
    conf_threshold: 0.5             # 检测置信度阈值（需按实际权重校准）
    nms_iou: 0.45
    max_detections: 20
  embedder:
    file: null                      # 留空 = 以 manifest 为准；填写时必须与 manifest.file 完全一致
    input_size: 112                 # 必须与 manifest.embedder.input.shape 的边长一致
```

> 说明：`app.models_dir` 与 `models.manifest_path` 均可通过环境变量覆盖，例如 `FACE_ACCESS__APP__MODELS_DIR=/opt/face-access/models`。未设置 `manifest_path`（或设为 `null`）时，默认使用 `{models_dir}/manifest.json`。

---

## 4. 计算文件大小与 sha256

清单要求：

- `size_bytes`：文件精确字节数，必须 ≥ 1；
- `sha256`：64 位**小写**十六进制字符串，不能保留模板中的 `<...>` 占位符。

以下命令对每个权重文件分别执行。

### Windows PowerShell

```powershell
# 查看文件字节数
Get-Item .\models\yolo11n-face.onnx | Select-Object Name, Length

# 计算 SHA256（默认输出大写，转小写以符合清单要求）
(Get-FileHash .\models\yolo11n-face.onnx -Algorithm SHA256).Hash.ToLower()

# 一步打印清单所需的两项
$f = ".\models\yolo11n-face.onnx"
"size_bytes = $((Get-Item $f).Length)"
"sha256     = $((Get-FileHash $f -Algorithm SHA256).Hash.ToLower())"

# 也可用系统自带 certutil（输出为小写，去掉空格后使用）
certutil -hashfile .\models\yolo11n-face.onnx SHA256
```

### Linux / macOS

```bash
stat -c '%s %n' models/yolo11n-face.onnx    # macOS 可用: stat -f '%z %N' models/yolo11n-face.onnx
sha256sum models/yolo11n-face.onnx

# 一步打印清单所需的两项
f=models/yolo11n-face.onnx
echo "size_bytes = $(stat -c %s "$f")"
echo "sha256     = $(sha256sum "$f" | awk '{print $1}')"
```

---

## 5. 填写或生成 `models/manifest.json`

清单根对象需要 `schema_version` 与 `models` 两个字段（`schema_version` 必须为 `1`），`models` 下必须同时存在 `detector` 与 `embedder`。字段解析以 `model_manifest.py` 为准，未知字段会被忽略而不报错，因此拼写错误的字段不会生效，建议严格按模板填写。

### 5.1 根字段

| 字段 | 必填 | 要求 | 说明 |
| --- | --- | --- | --- |
| `schema_version` | 是 | 整数 `1` | 其他值直接失败 |
| `models` | 是 | JSON 对象 | 必须同时包含 `detector` 与 `embedder` |

### 5.2 `models.detector`

| 字段 | 必填 | 类型 / 约束 | 说明 |
| --- | --- | --- | --- |
| `id` | 是 | 非空字符串 | 模型标识，用于日志与诊断；建议含模型名与输入尺寸（如 `yolo11n-face-640`） |
| `file` | 是 | 相对 `models_dir` 的 POSIX 路径 | 禁止绝对路径、盘符、反斜杠、`.`、`..` |
| `sha256` | 是 | 64 位小写十六进制 | 对实际权重文件计算后填写；保留 `<...>` 占位符会校验失败 |
| `size_bytes` | 是 | ≥ 1 的整数 | 文件精确字节数 |
| `input.name` | 是 | 非空字符串 | 必须与 ONNX 模型实际输入名一致（如 `images`） |
| `input.shape` | 是 | 长度为 4 的整数数组 | 必须为 `[1, 3, S, S]`（batch=1、3 通道、高宽相等），且 `S` 必须等于配置 `models.detector.input_size` |
| `input.layout` | 是 | 字符串 | 仅支持 `NCHW` |
| `input.color` | 是 | 字符串 | 仅支持 `RGB` |
| `input.scale` | 是 | 字符串 | 仅支持 `0-1` |
| `input.letterbox_pad_value` | 否 | 0~255 的整数，默认 `114` | letterbox 灰边填充值 |
| `output.name` | 是 | 非空字符串 | 必须与 ONNX 模型实际输出名一致（如 `output0`） |
| `output.shape` | 是 | 长度为 3 的整数数组 | batch 维必须为 1；通道维必须与 `layout` 的通道数一致；且须与运行时实际输出形状完全一致 |
| `output.layout` | 是 | 字符串 | 仅支持 `yolov8-face-kpt20`（20 通道）或 `yolov5-face-kpt16`（16 通道） |
| `output.keypoint_order` | 是 | 5 个字符串的数组 | 必须是 `left_eye, right_eye, nose, left_mouth, right_mouth` 的一个排列，按模型实际输出顺序填写 |
| `source_url` | 否（建议填写） | 字符串，默认 `""` | 实际下载来源，用于追溯与许可核查 |
| `license_note` | 否（建议填写） | 字符串，默认 `""` | 实际核实后的许可备注（如 `AGPL-3.0（仅个人学习、非商业使用）`） |

### 5.3 `models.embedder`

| 字段 | 必填 | 类型 / 约束 | 说明 |
| --- | --- | --- | --- |
| `id` | 是 | 非空字符串 | 与 sha256 前 12 位共同组成 `embedder_version`，写入每条人脸模板 |
| `file` | 是 | 相对 `models_dir` 的 POSIX 路径 | 同 detector 的路径限制 |
| `sha256` | 是 | 64 位小写十六进制 | 对实际权重文件计算后填写 |
| `size_bytes` | 是 | ≥ 1 的整数 | 文件精确字节数 |
| `input.name` | 是 | 非空字符串 | 必须与 ONNX 模型实际输入名一致（如 `input.1` 或 `input`） |
| `input.shape` | 是 | 长度为 4 的整数数组 | 硬性要求恰为 `[1, 3, 112, 112]` |
| `input.layout` | 是 | 字符串 | 仅支持 `NCHW` |
| `input.color` | 是 | 字符串 | 仅支持 `RGB` |
| `input.normalize` | 是 | 字符串 | 仅支持 `minus127.5_div127.5` |
| `output.name` | 是 | 非空字符串 | 必须与 ONNX 模型实际输出名一致 |
| `output.shape` | 是 | 长度为 2 的整数数组 | batch 维必须为 1；常见 `[1, 512]`；须与运行时实际输出形状一致 |
| `output.embedding_dim` | 是 | ≥ 1 的整数 | 必须等于 `output.shape[1]`；常见 `512` |
| `output.l2_normalized` | 否 | 布尔值，默认 `false` | 仅描述模型输出是否已 L2 归一化；程序仍会再次归一化 |
| `preprocess_ref` | 是 | 字符串 | 仅支持 `arcface-112` |
| `source_url` | 否（建议填写） | 字符串，默认 `""` | 实际下载来源 |
| `license_note` | 否（建议填写） | 字符串，默认 `""` | 实际核实后的许可备注 |

### 5.4 完整示例

以下文件名沿用 `models/manifest.example.json` 的示例名称；占位值 `<...>` **不能直接用于校验**，必须替换为第 4 节计算出的真实值。

```json
{
  "schema_version": 1,
  "models": {
    "detector": {
      "id": "yolo11n-face-640",
      "file": "yolo11n-face.onnx",
      "sha256": "<64位小写十六进制，计算后替换>",
      "size_bytes": 12345678,
      "input": {
        "name": "images",
        "shape": [1, 3, 640, 640],
        "layout": "NCHW",
        "color": "RGB",
        "scale": "0-1",
        "letterbox_pad_value": 114
      },
      "output": {
        "name": "output0",
        "shape": [1, 20, 8400],
        "layout": "yolov8-face-kpt20",
        "keypoint_order": ["left_eye", "right_eye", "nose", "left_mouth", "right_mouth"]
      },
      "source_url": "<实际下载来源>",
      "license_note": "<核实后的许可结论，如 AGPL-3.0，仅个人学习非商业使用>"
    },
    "embedder": {
      "id": "arcface-mbf-512",
      "file": "arcface-mobilefacenet.onnx",
      "sha256": "<64位小写十六进制，计算后替换>",
      "size_bytes": 12345678,
      "input": {
        "name": "input.1",
        "shape": [1, 3, 112, 112],
        "layout": "NCHW",
        "color": "RGB",
        "normalize": "minus127.5_div127.5"
      },
      "output": {
        "name": "output0",
        "shape": [1, 512],
        "embedding_dim": 512,
        "l2_normalized": false
      },
      "preprocess_ref": "arcface-112",
      "source_url": "<实际下载来源>",
      "license_note": "<核实后的许可结论，如非商业研究许可>"
    }
  }
}
```

> 输入/输出名称与形状务必以实际 ONNX 文件为准：不同导出工具可能把输入命名为 `images`、`input`、`input.1`，输出命名为 `output0`、`output` 等。用 Netron 打开模型即可查看；若名称不同，改清单而不是改代码。

---

## 6. 生效与校验

### 6.1 先检查配置（不检查权重文件）

项目没有名为 `face-access` 的控制台命令（`pyproject.toml` 未定义 `[project.scripts]`），实际入口是 Python 模块：

```bash
uv run python -m face_access.inference --check-config
```

该命令**只做 YAML 与环境变量校验**，打印脱敏配置摘要后退出，**不会读取或校验 `models/manifest.json` 与权重文件**。它可用于确认 `app.models_dir`、`models.manifest_path`、`models.detector.input_size`、`models.embedder.input_size` 等路径与取值是否符合预期，即使权重尚未放置也会通过。

配置校验失败时退出码为 1，并逐项输出中文错误（如 `models.detector.file: 必须是 models_dir 下的相对文件名，禁止绝对路径与 '..'`）。配置文件默认路径为 `config/config.yaml`，也可用 `--config PATH` 或环境变量 `FACE_ACCESS_CONFIG` 指定。

### 6.2 离线校验脚本与真实权重冒烟测试（推荐）

#### 离线校验脚本 `scripts/verify_models.py`

用于在启动服务前快速校验本机模型资产，不需要摄像头、数据库与 Web 服务：

```bash
# 默认离线校验：清单 schema、权重存在性/大小/sha256，以及清单输入尺寸与配置是否一致
uv run python scripts/verify_models.py

# 指定配置文件路径
uv run python scripts/verify_models.py --config config/config.yaml

# 额外做 ONNX Runtime 会话与输入输出签名校验
uv run python scripts/verify_models.py --runtime
```

- `--config PATH`：指定读取的配置文件，用于核对清单输入尺寸与配置 `models.detector.input_size` / `models.embedder.input_size` 是否一致；
- `--runtime`：在离线校验之外额外创建 ONNX Runtime 会话，校验模型实际输入输出名称与形状、试跑零输入并核对输出维度（会暴露执行器/运行库问题，耗时略长）；
- 校验成功退出码为 `0`，并在 stdout 打印中文摘要；校验失败退出码为 `1`，并在 stderr 打印中文错误；
- 脚本只读取本机 `models/` 下的清单与权重并校验，**不会**修改数据库、写入事件或注册人脸。

#### 真实权重冒烟测试

```bash
uv run pytest -m models tests/unit/inference/test_models_smoke.py -v
```

测试文件为 `tests/unit/inference/test_models_smoke.py`，触发条件如下：

- 固定检查仓库根目录下的 `models/manifest.json`（注意：**不是** `config/models/`，与测试独立的 `Settings` 无关）；
- 仅当 `models/manifest.json` 存在、可解析、且其中 `detector` 与 `embedder` 声明的两个权重文件都存在且大小非零时才执行；
- 任一条件不满足时测试被 **skip**（退出码仍为 0）。请加 `-v`（或 `-rs`）确认显示的是 passed 而非 skipped：

```text
未找到模型清单 ...\models\manifest.json，跳过真实权重冒烟测试
未找到 detector 权重文件 ...，跳过真实权重冒烟测试
```

测试实际执行内容：

1. 读取并校验清单 schema；
2. `verify_manifest` 校验文件存在、`size_bytes`、流式 `sha256`，并核对清单输入尺寸与默认配置（detector 640 / embedder 112）一致；
3. `load_vision_models` 以 `CPUExecutionProvider` 创建 ONNX Runtime 会话，核对输入输出名称与形状，做零填充试跑并核对输出维度，预热 1 次；
4. 断言两个模型实际启用的 providers 非空、`embedder_version` 格式正确；
5. 在合成图像上运行检测（返回 `FaceDetection` 列表），并对零填充 112×112 图像提取特征，断言输出长度为 `embedding_dim`、类型 float32、数值有限且 L2 范数为 1。

> 两个命令都不需要摄像头、数据库与 Web 服务。推荐顺序：先运行 `scripts/verify_models.py --runtime` 做快速校验，再运行真实权重冒烟测试做端到端冒烟；前者侧重清单与文件完整性，后者额外覆盖检测器解码、嵌入器 L2 归一化等行为断言。

### 6.3 启动推理服务做启动期校验

```bash
uv run python -m face_access.inference
```

推理服务启动时会依次执行：绑定地址检查（仅允许 `127.0.0.1`）→ 数据库 schema 版本校验（需先由 Web 服务完成迁移）→ 数据库/仓储/媒体存储 → **模型加载** → 底库初始化 → 其余组件。

模型加载阶段会执行与冒烟测试相同的清单校验，并额外完成：

- 校验配置中显式填写的 `models.detector.file` / `models.embedder.file` 与清单一致（留空则跳过）；
- 按 `models.providers_priority` 创建 ONNX Runtime 会话，处理 EP 回退（见第 7 节）；
- 核对会话输入输出名称和声明形状（模型声明为动态维时仅对固定维比对）；
- 零填充输入试跑一次，要求实际输出形状与清单完全一致；
- 构造 `YoloFaceDetector` / `ArcFaceEmbedder` 并预热 3 次。

任一环节失败，进程以退出码 1 结束，并在 stderr 输出形如以下的错误，不打印 Traceback：

```text
推理服务启动失败：模型加载失败：模型清单校验失败：
- detector 模型文件不存在：...（manifest.file=yolo11n-face.onnx）；请将权重放到 models_dir 下并核对 models/manifest.example.json（ModelManifestError）
```

启动成功后，日志中会出现 `manifest_verified`、`model_loaded`（含最终实际启用的 `providers`）与 `model_warmup_finished` 事件，可用于确认模型与执行器是否按预期生效。

### 6.4 常见失败原因与处理

| 现象 / 报错关键文案 | 原因 | 处理 |
| --- | --- | --- |
| `未找到模型清单：...。请参考 models/manifest.example.json 复制为 models/manifest.json` | `manifest.json` 不存在，或 `models.manifest_path` 指向了别处 | 复制模板到实际 `models_dir`；核对配置路径（注意相对路径相对配置文件目录解析） |
| `模型清单 JSON 解析失败：... 第 X 行第 Y 列` | JSON 语法错误（多余逗号、注释、中文引号等） | 用 JSON 校验工具检查 |
| `... sha256 无效：必须为 64 位小写十六进制 sha256（不能保留 '<...>' 占位符）` | 仍保留模板占位符，或填入了大写/带空格/长度不对的哈希 | 按第 4 节重新计算并转小写 |
| `... size_bytes 无效：应为整数` / `应不小于 1` | 仍为模板的 `0` 或类型不对 | 填真实文件字节数 |
| `... 模型文件不存在：...（manifest.file=...）` | 文件未放到 `models_dir`、文件名拼写或扩展名不一致 | 核对 `app.models_dir` 与 `file`；文件名区分大小写时注意 Linux 环境 |
| `... 模型文件大小不一致：manifest.size_bytes=...，实际 ...` | 清单尺寸与实际文件不符 | 重新计算并更新 `size_bytes` |
| `... 模型文件 sha256 不一致：manifest.sha256=...，实际 ...` | 权重文件版本不同、下载不完整或清单未更新 | 确认权重来源与版本；重新计算 sha256 并更新清单 |
| `模型清单字段 models.detector.input.shape 无效：必须为 [1, 3, S, S]` | 输入形状不是方形、通道数不是 3 或 batch 不是 1 | 确认模型输入；检测模型可用 640×640 固定输入导出 |
| `detector 输入尺寸不一致：manifest=...，配置 models.detector.input_size=...` | 清单输入尺寸与配置不一致 | 调整 `models.detector.input_size` 或改用匹配尺寸的权重 |
| `embedder 输入尺寸不一致：...` / `ArcFace 112 预处理约定要求 [1, 3, 112, 112]` | 特征模型输入不是 112×112，或配置 `models.embedder.input_size` 非 112 | 换用 112×112 输入的 ArcFace 类模型，或修改配置 |
| `detector 模型文件名不一致：配置 models.detector.file=...，manifest.file=...` | 配置中写死了文件名且与清单不同 | 将配置 `file` 置为 `null`，或两处改为一致 |
| `detector 无法创建 ONNX Runtime 会话：模型 xxx 无法创建 ONNX Runtime 会话（providers=[...]）：...` | 文件损坏或不是合法 ONNX；或所有 EP 均创建失败（如仅配置 CUDA 但驱动/库不可用） | 用 `onnx`/Netron 验证文件；检查 `providers_priority`；必要时配置 `CPUExecutionProvider` 并确认 `onnxruntime` 已安装 |
| `detector 输入名与 manifest 不一致：...` / `输出名与 manifest 不一致` | 清单中的 `input.name` / `output.name` 与实际模型不符 | 用 Netron 或 `onnxruntime` 查看实际名称并更新清单 |
| `detector 输入形状与 manifest 不一致` / `输出形状与 manifest 不一致` | 清单声明的形状与模型固定维度不符（如 `[1, 20, 8400]` 写成 `[1, 16, 8400]`，或动态/固定导出不一致） | 按模型实际固定形状修改清单；确保导出时 `dynamic=False` |
| `detector 零输入试跑失败：...` | 模型能加载但无法用清单输入形状推理（常见于输入名/形状声明不符） | 核对输入名、输入形状与 dtype（应为 float32） |
| `detector 输出维度与 manifest 不一致：期望 [...]，实际 [...]` | 清单 `output.shape` 与实际推理输出不同（如通道位置 `[1, 8400, 20]` 与 `[1, 20, 8400]`） | 按实际输出形状填写；并确认 `layout` 与通道数匹配 |
| `模型清单字段 models.detector.output.layout 无效：不支持的布局 ...` | 布局名拼写错误或模型不属于支持的两种布局 | 仅支持 `yolov8-face-kpt20`、`yolov5-face-kpt16`；其他导出布局需先转换 |
| `布局 yolov8-face-kpt20 需要 20 个通道，实际形状 ...` | `layout` 与输出通道数不匹配 | 20 通道用 `yolov8-face-kpt20`，16 通道用 `yolov5-face-kpt16` |
| `关键点顺序非法：需要 [...] 的排列，实际 [...]` | `keypoint_order` 不是 5 个规范名称的排列 | 检查名称拼写与数量 |
| `输出维度与 manifest 不一致`（embedder）或 `EmbeddingError` | 特征模型输出不是声明的 `(1, D)`，或 `embedding_dim` 与 `shape[1]` 不一致、输出含 NaN/零向量 | 核对模型输出维度并更新 `embedding_dim` 与 `shape` |
| 对齐结果明显扭曲、眼睛不水平、识别率异常偏低 | 检测模型关键点语义顺序与 `keypoint_order` 不符（启动校验发现不了） | 对照模型说明文档确认五点顺序；用真实人脸图对齐测试；必要时换权重 |
| 冒烟测试显示 `skipped` | `models/manifest.json` 或任一权重文件缺失/为空 | 按提示补齐；用 `-v` 检查跳过原因 |
| 文件明明存在却报“未找到模型清单/文件” | `app.models_dir` 相对路径按**配置文件所在目录**解析，误以为相对仓库根目录 | 改为绝对路径或相对配置文件的正确相对路径（见 3.2） |

### 6.5 本机实测参考配置与结果（CPU 2026-12-22，GPU 2026-12-26 补充）

> 以下为项目维护者在开发机上的实测记录，**不是仓库附带资产**：实测用的 `models/manifest.json` 与权重文件均在仓库外或已被 `.gitignore` 忽略，未入库；本文不提供任何下载直链。你仍需自行准备权重、核对规格与许可，并生成自己的 `models/manifest.json`。本节仅作选型与排错参考，不构成对任何第三方权重许可或规格的保证。

#### 实测环境

- Windows 11，`.venv` CPython 3.14.11，OpenCV 5.1.0。CPU 记录（2026-12-22）使用 `onnxruntime` 1.32.0（`CPUExecutionProvider`）；GPU 补充记录（2026-12-26）使用 `onnxruntime-gpu` 1.32.0（`CUDAExecutionProvider`，CUDA 13 / cuDNN 9 运行库），GPU 为 NVIDIA GeForce RTX 4060 Laptop GPU（8 GB），详见第 7 章与 [docs/EVALUATION.md](EVALUATION.md) 第 1 章。
- 权重放入本地 `models/`（`git check-ignore` 确认被仓库忽略），`models/manifest.json` 为本地自建文件。
- 本机无真实 RTSP/IPC 摄像头，端到端验证使用由一张公有领域人像合成的本地 mp4 文件源；**未用真机摄像头联调**。GPU（RTX 4060）路径已于 2026-12-26 实测（见第 7 章），性能与识别效果离线评测数字见 [docs/EVALUATION.md](EVALUATION.md)。

#### 参考清单配置

以下是实测时 `models/manifest.json` 的模型声明（可作为对照模板；`source_url` 请按第 1.2 节自行记录实际来源，本文不提供直链）：

```json
{
  "schema_version": 1,
  "models": {
    "detector": {
      "id": "yolov8n-face-640",
      "file": "yolov8n-face.onnx",
      "sha256": "8a44c310a73b95492c7e5d73999305692ff053f7c2a33dbbeb4677b45ba675a0",
      "size_bytes": 12639790,
      "input": {
        "name": "images",
        "shape": [1, 3, 640, 640],
        "layout": "NCHW",
        "color": "RGB",
        "scale": "0-1",
        "letterbox_pad_value": 114
      },
      "output": {
        "name": "output0",
        "shape": [1, 20, 8400],
        "layout": "yolov8-face-kpt20",
        "keypoint_order": ["left_eye", "right_eye", "nose", "left_mouth", "right_mouth"]
      },
      "source_url": "",
      "license_note": "可能受 AGPL-3.0 约束，仅限个人学习、非商业使用"
    },
    "embedder": {
      "id": "arcface-w600k-mbf-512",
      "file": "w600k_mbf.onnx",
      "sha256": "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f",
      "size_bytes": 13616099,
      "input": {
        "name": "input.1",
        "shape": [1, 3, 112, 112],
        "layout": "NCHW",
        "color": "RGB",
        "normalize": "minus127.5_div127.5"
      },
      "output": {
        "name": "516",
        "shape": [1, 512],
        "embedding_dim": 512,
        "l2_normalized": false
      },
      "preprocess_ref": "arcface-112",
      "source_url": "",
      "license_note": "官方权重可能仅限非商业研究使用"
    }
  }
}
```

实测要点：

- **detector**：溯源为 Ultralytics YOLOv8 系社区转换权重，可能受 AGPL-3.0 约束，仅限个人学习非商业使用；输出布局为 `yolov8-face-kpt20`，20 通道含 5 个关键点。`keypoint_order` 已用真实人像核实：按图像视角左眼 x 小于右眼 x，双眼在鼻上方、鼻在嘴上方，与规范顺序一致。
- **embedder**：从 InsightFace 官方模型包提取，官方权重可能仅限非商业研究使用；ONNX 实际输入形状为 `[None, 3, 112, 112]`（batch 动态），清单按解析器要求写 `[1, 3, 112, 112]`，启动校验只比对固定维；输出名为 `516`、形状 `[1, 512]`，`l2_normalized` 为 `false`（程序仍会再次做 L2 归一化）。
- 由于 `embedder` 的 `id` 与 `sha256` 决定 `embedder_version`，更换权重后需要在管理界面重新注册人脸模板（见 2.2 节提示）。

#### 实测结果

1. **冒烟测试**：`uv run pytest -m models tests/unit/inference/test_models_smoke.py -v` → **3 passed**（不再 skip）：清单与 providers、检测器合成图、嵌入器归一化向量。
2. **端到端联调**（仓库外临时目录；播放由一张公有领域人像合成的本地 mp4 文件源；真实 SQLite + Alembic；Web 与推理服务双进程 HTTP 联调；CPU EP）：
   - 登录、首次改密、创建人员、上传人脸注册：注册接口返回 `201`，耗时约 205 ms，`det_score` 0.8456，`face_size_px` 160，`face_ratio` 0.309；
   - 注册前推理服务对同一张脸判定为陌生人（`denied` / `stranger`）；注册后底库自动重载成功（`version` 3，`persons` 1，`templates` 1，`usable_templates` 1），循环文件源下一事件为 `allowed`、人员匹配，`similarity` 0.9849，抓拍快照返回 `200 image/jpeg`（75,626 字节）；`/api/system/status` 返回推理可达、模型 id / sha256 前缀 / EP 与预期一致；
   - 说明：本机无摄像头，尚未用真实 RTSP/IPC 摄像头联调，该项待真机验证；本地文件源已验证“双进程识别 → 事件 → 抓拍”链路。
3. **CPU 性能**（同一张 606×517 人像，含字母框 letterbox 的 640 输入，重复 15 次）：

   | 阶段 | 均值 | p95 |
   | --- | --- | --- |
   | detect | 约 102 ms | 约 139 ms |
   | embed | 约 19.7 ms | 约 37.5 ms |
   | detect + align + embed | 约 122 ms | 约 159 ms |

   - 推理服务运行中 `/internal/health` 观测：`avg_detect_ms` 约 87–90 ms，`avg_embed_ms` 约 4–11 ms，`avg_frame_ms` 约 107 ms；
   - `detect_fps: 5`（200 ms 预算）在 CPU 上可满足；文件源以 10 fps 输入时会按 `detect_fps` 丢帧，属预期行为。
4. **余弦阈值小样本交叉验证**（公有领域人像样本，仅本机临时目录，不入库）：
   - 正样本代理（同一张人脸做缩放 0.8 / 1.2、旋转 ±10°、亮度 ±40、JPEG q35 扰动）：余弦相似度最小 0.9652、中位 0.9811；
   - 负样本（4 位不同人物的公有领域肖像两两比较，共 6 对）：最大 0.1713；
   - 默认阈值 `0.45` 位于两者间隙内，但样本量小，且正样本是同图扰动而非不同照片或真机画面，**不能替代真机部署时用实际摄像头样本进行的阈值校准**。
5. **GPU（RTX 4060）与离线评测（2026-12-26 补充）**：
   - `scripts/evaluate_recognition.py benchmark` 对 100 张 LFW 图像（640 输入）计时：GPU 组 detect 均值 10.54 ms / p95 11.96 ms、align+embed 2.07 ms / 3.38 ms、合计 12.62 ms / 14.38 ms（79.23 帧/秒）；CPU 组对应 detect 104.01 ms / 173.76 ms、align+embed 17.04 ms / 33.97 ms、合计 119.47 ms / 197.15 ms（8.37 帧/秒），合计约 9.5 倍加速。GPU 组实际 providers 均为 `["CUDAExecutionProvider", "CPUExecutionProvider"]`，`dropped_providers=[]`，`fell_back_to_cpu=false`。
   - LFW 1:1 验证（6,000 对）与开放集 1:N（注册 1 张/人、3 张/人，运行时质量门控与跳过门控两口径对照）的完整结果、口径与局限见 [docs/EVALUATION.md](EVALUATION.md)；默认阈值 `0.45` 仍为占位值，未据评测结果改动。
   - Windows 实测启用步骤见 7.1.1 节，复现命令见 [docs/EVALUATION.md](EVALUATION.md) 第 4 章。

---

## 7. 可选 GPU（NVIDIA RTX 4060）与执行器回退

> 实测状态（2026-12-26）：CPU 与 GPU 路径均已实测。GPU 路径在本机 Windows 11 + NVIDIA GeForce RTX 4060 Laptop GPU（8 GB）上使用 `onnxruntime-gpu` 1.32.0（CUDA 13.0 / cuDNN 9 构建）与 CUDA 13 / cuDNN 9 运行库；`benchmark` 实测实际 providers 含 `CUDAExecutionProvider`、`dropped_providers=[]`、`fell_back_to_cpu=false`，检测+对齐+嵌入合计约 12.6 ms/张（CPU 约 119.5 ms/张，约 9.5 倍，见 [docs/EVALUATION.md](EVALUATION.md) 第 5.1 节）。Windows 实测步骤见 7.1.1 节。以下为安装步骤与代码既定行为说明；启用 GPU 后请以推理服务启动日志 `model_loaded` 中的 `providers` 字段确认是否真正使用 `CUDAExecutionProvider`。

### 7.1 安装互斥的 ONNX Runtime extra

`pyproject.toml` 中 `onnxruntime`（CPU）与 `onnxruntime-gpu`（GPU）是**互斥 extra**，不能装在同一虚拟环境：

```powershell
# CPU 版（默认边缘设备、无 NVIDIA GPU 的机器）
uv sync --extra cpu

# GPU 版（如 NVIDIA RTX 4060 开发机，使用 CUDAExecutionProvider）
uv sync --extra gpu
```

- 仅执行 `uv sync` 不会安装任一 ONNX Runtime，因为两者都在可选 extra 中。
- 从 CPU 切换到 GPU（或反之）时，建议删除 `.venv/` 后重新执行对应的 `uv sync --extra ...`，避免同名模块冲突。
- GPU 版仍需本机具备与所装 `onnxruntime-gpu` 版本兼容的 NVIDIA 驱动与 CUDA/cuDNN 运行库。**缺失 cuDNN 等运行库时不会静默回退 CPU**：CUDA EP 会话可创建成功（运行库惰性加载），但首次推理失败，`load_vision_models` 的零输入试跑会将其转为 `ModelLoadError`，推理服务启动失败（见 7.2 节注意）；只有配置的 EP 全不可用或会话创建阶段失败时才会按 7.2 回退 CPU。

#### 7.1.1 Windows 开发机实测步骤（RTX 4060，2026-12-26 补充）

> 以下为本机实测可用的步骤，仅作参考；其他机器请以所用 `onnxruntime-gpu` 版本声明的 CUDA/cuDNN 主版本为准。

1. 确认 `.venv` 只装了 GPU 版运行时：删除旧 `.venv/` 后执行 `uv sync --extra gpu`（不要与 `--extra cpu` 混装；本机 `onnxruntime-gpu` 1.32.0 的构建信息为 CUDA 13.0.88 / cuDNN 9）。
2. 准备与 `onnxruntime-gpu` 匹配的 CUDA / cuDNN 运行库。本机系统原有的 CUDA Toolkit 安装不完整（无 cuDNN 9、无 `cudart64_13`），因此按 ORT 元数据把运行库装到仓库与 `.venv` 之外（`--target` 不改 `.venv`），再把 DLL 汇总到一个目录：

   ```powershell
   uv pip install --target "C:\Users\<用户名>\AppData\Local\face-access\cuda13-stage" `
     --python "<仓库路径>\.venv\Scripts\python.exe" `
     "nvidia-cuda-runtime~=13.0" "nvidia-cuda-nvrtc~=13.0" "nvidia-cublas~=13.0" `
     "nvidia-cufft~=12.0" "nvidia-curand~=10.0" "nvidia-cudnn-cu13~=9.0"

   New-Item -ItemType Directory -Force "C:\Users\<用户名>\AppData\Local\face-access\cuda13\bin"
   Get-ChildItem -Path "C:\Users\<用户名>\AppData\Local\face-access\cuda13-stage\nvidia" -Recurse -Filter *.dll |
     Copy-Item -Destination "C:\Users\<用户名>\AppData\Local\face-access\cuda13\bin"
   ```

   本机实际装入：`nvidia-cuda-runtime==13.5.76`、`nvidia-cuda-nvrtc==13.5.79`、`nvidia-cublas==13.11.0.59`、`nvidia-cufft==12.5.0.65`、`nvidia-curand==10.4.5.76`、`nvidia-cudnn-cu13==9.29.0.40`（另带入 `nvidia-nvjitlink==13.5.79`）；汇总目录共 20 个 DLL，仓库外占用约 2.6 GB（`cuda13-stage` 仅作溯源保留，确认可用后可删除）。
3. 每次运行前把该目录前置到 `PATH`（本机未写持久 PATH；系统原有 CUDA Toolkit 安装残缺且不被依赖）：

   ```powershell
   # PowerShell
   $env:PATH = "C:\Users\<用户名>\AppData\Local\face-access\cuda13\bin;" + $env:PATH
   uv run python scripts/evaluate_recognition.py benchmark --dataset-dir <数据集目录> --samples 100
   ```

   ```bash
   # Git Bash
   export PATH="/c/Users/<用户名>/AppData/Local/face-access/cuda13/bin:$PATH"
   uv run python scripts/evaluate_recognition.py benchmark --dataset-dir <数据集目录> --samples 100
   ```

   项目默认 `models.providers_priority` 已是 `["CUDAExecutionProvider", "CPUExecutionProvider"]`，无需改配置。
4. 验证是否真的走 CUDA：
   - `uv run python scripts/verify_models.py --runtime` 应输出“模型校验通过（模式：含运行时校验）”并以 0 退出；
   - 运行 `scripts/evaluate_recognition.py benchmark`，检查 JSON `specs` 中 GPU 组的 `actual_detector_providers` / `actual_embedder_providers` 含 `CUDAExecutionProvider`、`dropped_providers=[]`、`fell_back_to_cpu=false`；
   - 推理服务启动日志 `model_loaded` 的 `providers` 字段，或 `/internal/health` 的 `models.*.providers`。
5. 升级 `onnxruntime-gpu` 主/次版本时，需重新核对其要求的 CUDA/cuDNN 主版本并替换该目录中的 DLL。

### 7.2 ExecutionProvider 选择与回退

启动逻辑只依赖配置，不含平台判断（`onnx_session.py`）：

1. 读取 `onnxruntime.get_available_providers()`；
2. 按 `models.providers_priority` 顺序保留“配置里写了且本机可用”的 EP（支持 `cuda`、`cpu` 等简写别名）；默认配置为 `[CUDAExecutionProvider, CPUExecutionProvider]`；
3. 若配置的 EP 一个都不可用（例如本机只有 CPU，而配置仅写 CUDA）：自动补 `CPUExecutionProvider` 并记录 WARNING（事件 `model_provider_fallback`，文案“配置的 ExecutionProvider 在本机均不可用，自动使用 CPUExecutionProvider 兜底”）；
4. 逐个模型创建会话：当前 EP 列表失败时记录 WARNING 并去掉该 EP 重试；全部失败则启动失败（非零退出）。注意：会话创建成功不代表 CUDA/cuDNN 运行库齐全，见下方注意；
5. 最终实际启用的 providers 写入 `model_loaded` 日志字段，也可通过管理界面状态查看。

因此，在只有 CPU 的机器上保留默认 `providers_priority` 也能正常以 CPU 运行；若希望显式只用 CPU，可设为 `["CPUExecutionProvider"]` 或通过环境变量 `FACE_ACCESS__MODELS__PROVIDERS_PRIORITY=["CPUExecutionProvider"]` 覆盖。

> 注意：
>
> - `tests/unit/inference/test_models_smoke.py` 固定使用 `["CPUExecutionProvider"]`，即使安装了 GPU 版，冒烟测试也只验证 CPU 路径。要确认 GPU 是否正确启用，请查看推理服务启动日志中 `model_loaded` 的 `providers` 字段，或使用 `verify_manifest(..., verify_runtime=True, providers_priority=[...])` 按配置校验（`scripts/verify_models.py --runtime` 即走该路径）。
> - **缺 cuDNN 等运行库时的真实行为（2026-12-26 实测）**：`onnxruntime-gpu` 1.32.0 在会话创建阶段不加载 cuDNN，CUDA EP 会话会“创建成功”；首次推理才报 `RequireCudnnHandle ... LoadLibrary failed for cudnn64_9.dll with error 2`。模型加载器 `load_vision_models` 的零输入试跑（`_zero_run_check`）会把它转为 `ModelLoadError`，推理服务启动失败并退出，**不会静默回退 CPU**。这与第 3、4 步描述的“EP 不可用或会话创建失败时回退 CPU”是两回事；因此启用 GPU 时务必确认 `PATH`（Linux 为库搜索路径）已包含运行库目录。
> - **无害的 stderr 提示**：ORT 1.32 创建 CUDA 会话时会向 stderr 打印 `No registered plugin EP device found for 'CUDAExecutionProvider' with device_id=0`（新插件 EP API 探测），随后仍使用经典 CUDA EP；只要 `model_loaded` 的 `providers` 含 `CUDAExecutionProvider` 即可忽略。
> - **Linux 目标机**：把 CUDA/cuDNN 共享库目录加入推理服务进程的库搜索路径（如 systemd 的 `Environment=LD_LIBRARY_PATH=...` 或 `ldconfig` 注册），并确认版本与 `onnxruntime-gpu` 要求匹配。本仓库目前只在 Windows 开发机上实测过 GPU 路径，Linux GPU 主机仍属待验证项。

---

## 8. 再次强调：以下文件禁止提交入库

以下文件均属于本地资产或本地配置，已被 `.gitignore` 忽略，**不得 `git add` / `git commit`**：

```text
models/*.onnx
models/*.pt
models/manifest.json
config/config.yaml
```

可选自查命令：

```bash
git status --short
git check-ignore -v models/manifest.json models/yolo11n-face.onnx config/config.yaml
```

仓库内只应存在模板文件 `models/manifest.example.json` 与 `config/config.example.yaml`。如不慎已提交权重或真实配置，应将其从暂存区移除并清理提交历史，同时按许可要求评估是否需要轮换配置中的口令/摄像头凭据。权重许可与仓库 MIT 许可的边界见 [ADR-0006](adr/0006-model-weights-license.md)。
