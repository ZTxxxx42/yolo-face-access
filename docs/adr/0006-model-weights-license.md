# 模型权重不入库，仓库代码 MIT，接受候选权重的许可边界

仓库代码采用 MIT 许可证；人脸检测与特征提取的预训练权重（候选：Ultralytics 系 `yolo*n-face`，AGPL-3.0；InsightFace 系 ArcFace 类权重，可能限非商业研究用途）**不提交入库**，由部署者通过 `models/manifest.json` 自行下载或放置并校验 sha256。README 显著声明权重的来源许可与"本项目仅用于个人学习、非商业用途"范围。

## Considered Options

- 立即改用 MIT/Apache/BSD 许可的替代权重：许可最干净，但偏离"YOLO 做人脸检测"的项目定位，且质量与资料成熟度需重新评估。
- 将仓库许可证改为 AGPL-3.0：与 Ultralytics 权重一致，但限制了学习项目引入其他 MIT 代码与使用方式。

## Consequences

商用、对外分发或对外提供服务前，必须重新核实每个权重的许可，替换为许可兼容的权重或取得授权，并新写 ADR 取代本条目。
