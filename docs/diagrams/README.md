# 架构图表（draw.io 源文件）

本目录存放设计的 `.drawio` 源文件（未压缩的标准 mxGraph XML），与 `docs/DESIGN.md` 中的 Mermaid 图一一对应。所有文件均可用 [app.diagrams.net](https://app.diagrams.net)（draw.io 网页版，「文件 → 打开」）或 draw.io desktop 直接打开编辑。

| 文件 | 图类型 | 对应设计章节 | 内容 |
| --- | --- | --- | --- |
| `01-system-architecture.drawio` | 部署/组件图 | 2.1、2.2、2.5 | 边缘设备边界、推理服务与 Web 服务双进程、SQLite/媒体/模型/配置、输入源与管理员浏览器、预留电锁接口 |
| `02-recognition-pipeline-flow.drawio` | 流程图 | 3.1、5.2、5.3 | 取帧 → 检测 → ByteTrack → 确认/去重/节流 → 对齐/质量/活体/特征 → 开放集比对 → 逐脸评估 → 整帧门控 → 抓拍/落库/执行器 |
| `03-registration-flow.drawio` | 流程图 | 3.3、3.5 | 上传与摄像头抓拍两条注册入口、人脸数与质量校验、写库与 `gallery_state.version` 递增、底库重载 |
| `04-sequence-recognition.drawio` | 时序图 | 3.2、3.4、3.5 | 浏览器 / Web 服务 / 推理服务 / SQLite / 媒体目录 之间的抓拍注册、预览 MJPEG 长连接、底库版本轮询 |
| `05-retention-cleanup.drawio` | 流程图 | 3.6 | 会话清理 → 过期抓拍图（先图后事件）→ 过期事件 → 孤儿文件回收，分批短事务与幂等说明 |
| `06-er-diagram.drawio` | ER 图 | 4.1、4.2 | person、access_schedule、face_template、access_event、admin_user、admin_session、gallery_state 及基数关系 |

## 导出图片

本机未安装 draw.io desktop 时无法自动导出 PNG/SVG/PDF。安装后（Windows 默认 `C:\Program Files\draw.io\draw.io.exe`）可执行：

```powershell
& "C:\Program Files\draw.io\draw.io.exe" -x -f png -o "docs\diagrams\01-system-architecture.png" "docs\diagrams\01-system-architecture.drawio"
```

或在网页版中打开后「文件 → 导出为 PNG/SVG/PDF」。注意：图表为手工编写的 mxGraph XML，未经桌面端渲染校验；如发现连线走线或中文换行不理想，在 draw.io 中拖动微调后保存即可。
