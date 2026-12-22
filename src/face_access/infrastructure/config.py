"""配置加载与校验（YAML + 环境变量，DESIGN 第 7 章）。

规则：

- 配置文件路径：显式参数 > 环境变量 ``FACE_ACCESS_CONFIG`` > 默认 ``config/config.yaml``；
  配置文件不存在或 YAML 非法时快速失败（抛出 :class:`ConfigError`）。
- 环境变量覆盖：前缀 ``FACE_ACCESS__``，双下划线分隔层级，键名大写，
  如 ``FACE_ACCESS__RECOGNITION__SIMILARITY_THRESHOLD=0.5``、
  ``FACE_ACCESS__CAMERA__RTSP__URL=rtsp://...``；列表值用 JSON 写法。
- 优先级：环境变量 > YAML > 代码默认值。
- 相对路径统一相对**配置文件所在目录**解析为绝对路径。
- 派生默认值：``app.db_path = {data_dir}/face_access.db``、
  ``app.media_dir = {data_dir}/media``、``models.manifest_path = {models_dir}/manifest.json``
  （在 YAML 中写 ``null`` 或省略该键即使用派生默认值）。
- 敏感项（``admin.initial_password``、RTSP URL 凭据）在日志与摘要中脱敏；
  :func:`config_summary` 返回可直接 JSON 序列化的脱敏摘要。
- 可选依赖校验：``tracking.matcher = "hungarian"`` 时在配置校验阶段检查
  ``scipy.optimize`` 是否可用，缺失时立即抛出 :class:`ConfigError`（Web 与推理服务启动均生效）。
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)
from pydantic_settings.exceptions import SettingsError

from face_access.application.services.auth_service import initial_password_policy_error
from face_access.infrastructure.logging_setup import redact_rtsp_url


class ConfigError(Exception):
    """配置加载或校验失败；``errors`` 为逐项中文错误信息。"""

    def __init__(self, errors: list[str] | str) -> None:
        if isinstance(errors, str):
            errors = [errors]
        self.errors: list[str] = list(errors)
        super().__init__("\n".join(self.errors))


@dataclass(frozen=True)
class _LoadContext:
    """一次 ``load_config`` 调用的上下文（配置文件路径与已解析的 YAML 数据）。"""

    config_path: Path
    yaml_data: dict[str, Any]


_LOAD_CONTEXT: ContextVar[_LoadContext | None] = ContextVar(
    "face_access_config_load_context", default=None
)


def _base_dir() -> Path:
    """相对路径解析基准：配置文件所在目录（直接实例化 Settings 时为当前工作目录）。"""
    context = _LOAD_CONTEXT.get()
    return context.config_path.parent if context is not None else Path.cwd()


def _resolve_path(value: Path | str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = _base_dir() / path
    return path.resolve()


def _blank_to_none(value: Any) -> Any:
    if isinstance(value, str) and not value.strip():
        return None
    return value


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _resolve_required_path(value: Any) -> Any:
    if isinstance(value, str) and not value.strip():
        raise ValueError("路径不能为空字符串")
    if isinstance(value, (str, Path)):
        return _resolve_path(value)
    return value


def _resolve_optional_path(value: Any) -> Any:
    value = _blank_to_none(value)
    if isinstance(value, (str, Path)):
        return _resolve_path(value)
    return value


def _validate_relative_model_file(value: Any) -> Any:
    if value is None:
        return None
    if not isinstance(value, str):
        return value
    value = value.strip()
    if not value:
        return None
    win_path = PureWindowsPath(value)
    posix_path = PurePosixPath(value)
    if (
        win_path.is_absolute()
        or posix_path.is_absolute()
        or win_path.drive
        or ".." in win_path.parts
        or ".." in posix_path.parts
    ):
        raise ValueError("必须是 models_dir 下的相对文件名，禁止绝对路径与 '..'")
    return value


# ---------------------------------------------------------------------------
# 各配置节
# ---------------------------------------------------------------------------
class AppConfig(BaseModel):
    """``app.*``：数据/模型目录、数据库路径与时区。"""

    model_config = ConfigDict(extra="forbid", validate_default=True)

    data_dir: Path = Path("./data")
    db_path: Path = Path("./data/face_access.db")
    media_dir: Path = Path("./data/media")
    models_dir: Path = Path("./models")
    timezone: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _derive_paths(cls, data: Any) -> Any:
        """``db_path`` / ``media_dir`` 缺省或为 null 时由 ``data_dir`` 推导。"""
        if not isinstance(data, Mapping):
            return data
        data = dict(data)
        raw_data_dir = data.get("data_dir")
        if raw_data_dir is None:
            raw_data_dir = Path("./data")
        elif isinstance(raw_data_dir, str) and not raw_data_dir.strip():
            raise ValueError("data_dir 路径不能为空字符串")
        if isinstance(raw_data_dir, (str, Path)):
            for key, default_name in (("db_path", "face_access.db"), ("media_dir", "media")):
                if _is_blank(data.get(key)):
                    data[key] = Path(raw_data_dir) / default_name
        return data

    @field_validator("data_dir", "db_path", "media_dir", "models_dir", mode="before")
    @classmethod
    def _resolve_paths(cls, value: Any) -> Any:
        return _resolve_required_path(value)

    @field_validator("timezone")
    @classmethod
    def _valid_timezone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            return None
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(
                f"不是合法的 IANA 时区名称: {value!r}（设为 null 使用系统本地时区）"
            ) from exc
        return value


class LoggingConfig(BaseModel):
    """``logging.*``：日志级别、格式与可选轮转文件。"""

    model_config = ConfigDict(extra="forbid", validate_default=True)

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    format: Literal["json", "text"] = "json"
    file: Path | None = None

    @field_validator("level", mode="before")
    @classmethod
    def _normalize_level(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("file", mode="before")
    @classmethod
    def _resolve_file(cls, value: Any) -> Any:
        return _resolve_optional_path(value)


class SessionConfig(BaseModel):
    """``web.session.*``：管理员会话 Cookie 参数。"""

    model_config = ConfigDict(extra="forbid")

    cookie_name: str = "fa_session"
    ttl_hours: int = Field(default=12, ge=1, le=8760)
    idle_timeout_minutes: int = Field(default=120, ge=1, le=525600)
    secure: bool = False

    @field_validator("cookie_name")
    @classmethod
    def _non_empty_cookie_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("不能为空")
        return value


class WebConfig(BaseModel):
    """``web.*``：Web 管理服务监听地址、静态目录、上传、模板数与登录限制。"""

    model_config = ConfigDict(extra="forbid", validate_default=True)

    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    static_dir: Path = Path("./frontend/dist")
    session: SessionConfig = Field(default_factory=SessionConfig)
    max_upload_bytes: int = Field(default=10485760, ge=1)
    max_templates_per_person: int = Field(default=20, ge=1, le=200)
    login_max_failures: int = Field(default=5, ge=1)
    login_lockout_seconds: int = Field(default=60, ge=1)

    @field_validator("host")
    @classmethod
    def _non_empty_host(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("不能为空")
        return value

    @field_validator("static_dir", mode="before")
    @classmethod
    def _resolve_static_dir(cls, value: Any) -> Any:
        return _resolve_required_path(value)


class AdminConfig(BaseModel):
    """``admin.*``：单管理员账号与首次启动口令。"""

    model_config = ConfigDict(extra="forbid")

    username: str = "admin"
    initial_password: str | None = None

    @field_validator("username")
    @classmethod
    def _non_empty_username(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("不能为空")
        return value

    @field_validator("initial_password", mode="before")
    @classmethod
    def _blank_password_to_none(cls, value: Any) -> Any:
        return _blank_to_none(value)

    @field_validator("initial_password")
    @classmethod
    def _valid_initial_password(cls, value: str | None) -> str | None:
        """初始口令非空时校验策略（长度 ≥ 10、拒绝示例占位值），与 ``AuthService`` 一致。"""
        if value is None:
            return None
        error = initial_password_policy_error(value)
        if error is not None:
            raise ValueError(error)
        return value


class InferenceConfig(BaseModel):
    """``inference.*``：推理服务监听地址与 Web → 推理服务的内部客户端参数。"""

    model_config = ConfigDict(extra="forbid")

    host: str = "127.0.0.1"
    port: int = Field(default=8100, ge=1, le=65535)
    internal_base_url: str = "http://127.0.0.1:8100"
    request_timeout_seconds: float = Field(default=10.0, gt=0)

    @field_validator("host")
    @classmethod
    def _non_empty_host(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("不能为空")
        return value

    @field_validator("internal_base_url")
    @classmethod
    def _valid_base_url(cls, value: str) -> str:
        value = value.strip()
        parts = urlsplit(value)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError("必须是 http(s)://host[:port] 形式的 URL")
        return value


class RtspConfig(BaseModel):
    """``camera.rtsp.*``：RTSP 输入源参数。"""

    model_config = ConfigDict(extra="forbid")

    url: str = ""
    transport: Literal["tcp", "udp"] = "tcp"
    open_timeout_s: float = Field(default=5.0, gt=0)
    read_timeout_s: float = Field(default=5.0, gt=0)

    @field_validator("url")
    @classmethod
    def _valid_rtsp_url(cls, value: str) -> str:
        value = value.strip()
        if value and not value.lower().startswith(("rtsp://", "rtsps://")):
            raise ValueError("必须以 rtsp:// 或 rtsps:// 开头")
        return value


class UsbConfig(BaseModel):
    """``camera.usb.*``：USB 摄像头采集参数。"""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(default=0, ge=0)
    width: int = Field(default=1280, ge=1, le=16384)
    height: int = Field(default=720, ge=1, le=16384)
    fps: float = Field(default=15.0, gt=0, le=240)


class CameraFileConfig(BaseModel):
    """``camera.file.*``：本地视频文件输入源参数（开发与测试用）。"""

    model_config = ConfigDict(extra="forbid", validate_default=True)

    path: Path = Path("./sample.mp4")
    loop: bool = True
    realtime: bool = True
    fps: float = Field(default=15.0, gt=0, le=240)

    @field_validator("path", mode="before")
    @classmethod
    def _resolve_path(cls, value: Any) -> Any:
        return _resolve_required_path(value)


class ReconnectConfig(BaseModel):
    """``camera.reconnect.*``：取流断线重连退避范围。"""

    model_config = ConfigDict(extra="forbid")

    min_delay_s: float = Field(default=1.0, gt=0)
    max_delay_s: float = Field(default=30.0, gt=0)

    @model_validator(mode="after")
    def _check_range(self) -> ReconnectConfig:
        if self.max_delay_s < self.min_delay_s:
            raise ValueError("max_delay_s 不能小于 min_delay_s")
        return self


class CameraConfig(BaseModel):
    """``camera.*``：输入源类型与公共取流参数。"""

    model_config = ConfigDict(extra="forbid")

    source_type: Literal["rtsp", "usb", "file"] = "file"
    rtsp: RtspConfig = Field(default_factory=RtspConfig)
    usb: UsbConfig = Field(default_factory=UsbConfig)
    file: CameraFileConfig = Field(default_factory=CameraFileConfig)
    max_frame_age_ms: int = Field(default=1500, ge=1)
    stall_timeout_s: float = Field(default=3.0, gt=0)
    reconnect: ReconnectConfig = Field(default_factory=ReconnectConfig)

    @model_validator(mode="after")
    def _check_source(self) -> CameraConfig:
        if self.source_type == "rtsp" and not self.rtsp.url:
            raise ValueError(
                "source_type='rtsp' 时必须配置 rtsp.url"
                "（可通过环境变量 FACE_ACCESS__CAMERA__RTSP__URL 提供）"
            )
        return self


class PipelineConfig(BaseModel):
    """``pipeline.*``：推理流水线与预览/抓拍参数。"""

    model_config = ConfigDict(extra="forbid", validate_default=True)

    detect_fps: float = Field(default=5.0, gt=0, le=120)
    preview_fps: float = Field(default=10.0, gt=0, le=120)
    preview_jpeg_quality: int = Field(default=80, ge=1, le=95)
    snapshot_jpeg_quality: int = Field(default=85, ge=1, le=100)
    snapshot_max_width_px: int = Field(default=1280, ge=1, le=16384)
    annotation_font_path: Path | None = None

    @field_validator("annotation_font_path", mode="before")
    @classmethod
    def _resolve_font(cls, value: Any) -> Any:
        return _resolve_optional_path(value)


class DetectorConfig(BaseModel):
    """``models.detector.*``：人脸检测模型与后处理参数。"""

    model_config = ConfigDict(extra="forbid")

    file: str | None = None
    input_size: int = Field(default=640, ge=32, le=4096)
    conf_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    nms_iou: float = Field(default=0.45, ge=0.0, le=1.0)
    max_detections: int = Field(default=20, ge=1, le=1000)

    @field_validator("file", mode="before")
    @classmethod
    def _valid_file(cls, value: Any) -> Any:
        return _validate_relative_model_file(value)


class EmbedderConfig(BaseModel):
    """``models.embedder.*``：人脸特征模型参数。"""

    model_config = ConfigDict(extra="forbid")

    file: str | None = None
    input_size: int = Field(default=112, ge=16, le=2048)

    @field_validator("file", mode="before")
    @classmethod
    def _valid_file(cls, value: Any) -> Any:
        return _validate_relative_model_file(value)


class ModelsConfig(BaseModel):
    """``models.*``：模型清单路径、执行器优先级与模型参数。"""

    model_config = ConfigDict(extra="forbid", validate_default=True)

    manifest_path: Path = Path("./models/manifest.json")
    providers_priority: list[str] = Field(
        default_factory=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)

    @model_validator(mode="before")
    @classmethod
    def _default_manifest(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        data = dict(data)
        if _is_blank(data.get("manifest_path")):
            data["manifest_path"] = Path("./models/manifest.json")
        return data

    @field_validator("manifest_path", mode="before")
    @classmethod
    def _resolve_manifest(cls, value: Any) -> Any:
        return _resolve_required_path(value)

    @field_validator("providers_priority")
    @classmethod
    def _valid_providers(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("至少需要一个执行器名称，例如 ['CPUExecutionProvider']")
        cleaned: list[str] = []
        for item in value:
            name = item.strip()
            if not name:
                raise ValueError("执行器名称不能为空")
            cleaned.append(name)
        return cleaned


class RecognitionConfig(BaseModel):
    """``recognition.*``：开放集 1:N 比对参数。"""

    model_config = ConfigDict(extra="forbid")

    similarity_threshold: float = Field(default=0.45, ge=-1.0, le=1.0)
    ambiguity_margin: float = Field(default=0.0, ge=0.0, le=2.0)
    interval_ms: int = Field(default=500, ge=0)


class QualityConfig(BaseModel):
    """``quality.*``：注册与识别共用的人脸质量阈值。"""

    model_config = ConfigDict(extra="forbid")

    min_face_size_px: int = Field(default=80, ge=0)
    min_face_ratio: float = Field(default=0.03, ge=0.0, le=1.0)
    min_det_score: float = Field(default=0.6, ge=0.0, le=1.0)
    min_blur_score: float = Field(default=60.0, ge=0.0)
    max_upload_pixels: int = Field(default=40_000_000, ge=1)


def _scipy_optimize_available() -> bool:
    """检测可选依赖 scipy 的 ``scipy.optimize`` 是否可用（hungarian 匹配需要）。"""
    try:
        return importlib.util.find_spec("scipy.optimize") is not None
    except (ImportError, ValueError):
        # 父包 scipy 不存在时 find_spec 可能抛 ModuleNotFoundError（ImportError 子类）
        return False


class TrackingConfig(BaseModel):
    """``tracking.*``：ByteTrack 跟踪器参数。"""

    model_config = ConfigDict(extra="forbid")

    high_thresh: float = Field(default=0.5, ge=0.0, le=1.0)
    low_thresh: float = Field(default=0.1, ge=0.0, le=1.0)
    new_track_thresh: float = Field(default=0.6, ge=0.0, le=1.0)
    match_iou_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    confirm_hits: int = Field(default=2, ge=1)
    track_buffer_frames: int = Field(default=30, ge=0)
    min_box_side_px: int = Field(default=20, ge=1)
    matcher: Literal["greedy", "hungarian"] = "greedy"

    @model_validator(mode="after")
    def _check_thresholds(self) -> TrackingConfig:
        if self.low_thresh > self.high_thresh:
            raise ValueError("low_thresh 不能大于 high_thresh")
        return self

    @model_validator(mode="after")
    def _check_matcher_dependency(self) -> TrackingConfig:
        if self.matcher == "hungarian" and not _scipy_optimize_available():
            raise ValueError(
                "tracking.matcher='hungarian' 需要可选依赖 scipy"
                "（未检测到 scipy.optimize）；请先执行 `uv sync --extra hungarian` 安装，"
                "或将 tracking.matcher 改回 greedy"
            )
        return self


class DedupConfig(BaseModel):
    """``dedup.*``：通行事件去重（冷却时间）。"""

    model_config = ConfigDict(extra="forbid")

    cooldown_seconds: float = Field(default=5.0, ge=0)


class GalleryConfig(BaseModel):
    """``gallery.*``：人脸底库版本轮询参数。"""

    model_config = ConfigDict(extra="forbid")

    poll_interval_seconds: float = Field(default=2.0, gt=0)


class LivenessConfig(BaseModel):
    """``liveness.*``：活体检测（第一版仅 noop 空实现）。"""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    provider: Literal["noop"] = "noop"

    @model_validator(mode="after")
    def _reject_enabled(self) -> LivenessConfig:
        if self.enabled:
            raise ValueError(
                "enabled=true 不受支持：第一版仅有 noop 空实现，开启会形成静默假防护；"
                "请保持 enabled=false"
            )
        return self


class ActuatorConfig(BaseModel):
    """``actuator.*``：通行执行器（第一版仅 noop）。"""

    model_config = ConfigDict(extra="forbid")

    type: Literal["noop"] = "noop"


class RetentionConfig(BaseModel):
    """``retention.*``：通行事件与抓拍图保留期清理参数。"""

    model_config = ConfigDict(extra="forbid")

    events_days: int = Field(default=90, ge=1)
    snapshots_days: int = Field(default=30, ge=1)
    cleanup_time: str = "03:00"
    batch_size: int = Field(default=500, ge=1, le=5000)
    orphan_grace_hours: float = Field(default=24.0, ge=0)

    @field_validator("cleanup_time")
    @classmethod
    def _valid_cleanup_time(cls, value: str) -> str:
        value = value.strip()
        parts = value.split(":")
        if len(parts) != 2 or not all(part.isdigit() for part in parts):
            raise ValueError("必须是 HH:MM 24 小时制格式（如 03:00）")
        hour, minute = int(parts[0]), int(parts[1])
        if not (0 <= hour <= 23 and 0 <= minute <= 59) or len(parts[0]) != 2 or len(parts[1]) != 2:
            raise ValueError("必须是 HH:MM 24 小时制格式（如 03:00）")
        return value

    @model_validator(mode="after")
    def _check_days(self) -> RetentionConfig:
        if self.snapshots_days > self.events_days:
            raise ValueError(
                "snapshots_days（抓拍图保留天数）不能大于 events_days（通行事件保留天数）"
            )
        return self


# ---------------------------------------------------------------------------
# YAML 配置源
# ---------------------------------------------------------------------------
class _YamlSettingsSource(PydanticBaseSettingsSource):
    """把已解析的 YAML 字典作为 pydantic-settings 数据源（优先级低于环境变量）。"""

    def __init__(self, settings_cls: type[BaseSettings], data: dict[str, Any]) -> None:
        super().__init__(settings_cls)
        self._data = data

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        return self._data.get(field_name), field_name, False

    def __call__(self) -> dict[str, Any]:
        return dict(self._data)


class Settings(BaseSettings):
    """应用配置根对象（所有配置节）。"""

    model_config = SettingsConfigDict(
        env_prefix="FACE_ACCESS__",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="forbid",
    )

    app: AppConfig = Field(default_factory=AppConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    web: WebConfig = Field(default_factory=WebConfig)
    admin: AdminConfig = Field(default_factory=AdminConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    recognition: RecognitionConfig = Field(default_factory=RecognitionConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    dedup: DedupConfig = Field(default_factory=DedupConfig)
    gallery: GalleryConfig = Field(default_factory=GalleryConfig)
    liveness: LivenessConfig = Field(default_factory=LivenessConfig)
    actuator: ActuatorConfig = Field(default_factory=ActuatorConfig)
    retention: RetentionConfig = Field(default_factory=RetentionConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # 优先级从高到低：init > 环境变量 > YAML > secrets > 代码默认值
        sources: list[PydanticBaseSettingsSource] = [init_settings, env_settings]
        context = _LOAD_CONTEXT.get()
        if context is not None:
            sources.append(_YamlSettingsSource(settings_cls, context.yaml_data))
        sources.append(file_secret_settings)
        return tuple(sources)

    @model_validator(mode="before")
    @classmethod
    def _fill_manifest_path(cls, data: Any) -> Any:
        """``models.manifest_path`` 缺省或为 null 时默认 ``{app.models_dir}/manifest.json``。"""
        if not isinstance(data, Mapping):
            return data
        data = dict(data)
        models_raw = data.get("models")
        if models_raw is None:
            models_dict: dict[str, Any] = {}
        elif isinstance(models_raw, Mapping):
            models_dict = dict(models_raw)
        else:
            return data  # 类型错误交给 pydantic 报告
        if _is_blank(models_dict.get("manifest_path")):
            app_raw = data.get("app")
            models_dir: Any = (
                app_raw.get("models_dir") if isinstance(app_raw, Mapping) else None
            )
            if _is_blank(models_dir):
                models_dir = Path("./models")
            if isinstance(models_dir, (str, Path)):
                models_dict["manifest_path"] = Path(models_dir) / "manifest.json"
            else:
                models_dict.pop("manifest_path", None)
        data["models"] = models_dict
        return data


# ---------------------------------------------------------------------------
# 加载
# ---------------------------------------------------------------------------
def resolve_config_path(path: str | Path | None = None) -> Path:
    """按"显式参数 > FACE_ACCESS_CONFIG > config/config.yaml"解析配置文件绝对路径。"""
    if path is not None:
        raw = str(path)
    else:
        raw = os.environ.get("FACE_ACCESS_CONFIG") or "config/config.yaml"
    resolved = Path(raw).expanduser()
    if not resolved.is_absolute():
        resolved = Path.cwd() / resolved
    return resolved.resolve()


def load_config(path: str | Path | None = None) -> Settings:
    """加载并校验配置；失败时抛出 :class:`ConfigError`（逐项中文错误）。"""
    config_path = resolve_config_path(path)
    if not config_path.exists():
        raise ConfigError(
            f"配置文件不存在: {config_path}"
            "（可将 config/config.example.yaml 复制为 config/config.yaml，"
            "或用环境变量 FACE_ACCESS_CONFIG 指定配置文件路径）"
        )
    if not config_path.is_file():
        raise ConfigError(f"配置路径不是文件: {config_path}")
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"无法读取配置文件 {config_path}: {exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"配置文件 YAML 语法错误（{config_path}）: {exc}") from exc
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(
            f"配置文件顶层必须是键值映射（key: value），实际为 {type(data).__name__}: {config_path}"
        )

    token = _LOAD_CONTEXT.set(_LoadContext(config_path=config_path, yaml_data=data))
    try:
        try:
            return Settings()
        except ValidationError as exc:
            raise ConfigError(format_validation_errors(exc)) from exc
        except SettingsError as exc:
            raise ConfigError(_describe_settings_error(exc)) from exc
    finally:
        _LOAD_CONTEXT.reset(token)


_ENV_FIELD_RE = re.compile(r'field "([^"]+)"')
_JSON_HINT = '列表/对象类配置需使用 JSON 写法，例如 ["CPUExecutionProvider"]'


def _describe_settings_error(exc: SettingsError) -> list[str]:
    """把 pydantic-settings 的环境变量解析错误补全为可定位到具体变量的中文信息。"""
    message = str(exc)
    match = _ENV_FIELD_RE.search(message)
    if match is None:
        return [f"环境变量解析失败: {message}"]
    field = match.group(1)
    prefix = f"FACE_ACCESS__{field.replace('.', '__')}__".upper()
    errors: list[str] = []
    for name in sorted(os.environ):
        if not name.upper().startswith(prefix):
            continue
        value = os.environ[name]
        try:
            json.loads(value)
        except json.JSONDecodeError:
            dotted = ".".join(name[len("FACE_ACCESS__") :].split("__")).lower()
            errors.append(
                f"{dotted}（环境变量 {name}）的值不是合法 JSON"
                f"（当前值 {value!r}）；{_JSON_HINT}"
            )
    if errors:
        return errors
    cause = exc.__cause__ or exc.__context__
    detail = f"{message}（{cause}）" if cause is not None else message
    return [f"环境变量解析失败: {detail}；{_JSON_HINT}"]


# ---------------------------------------------------------------------------
# 错误信息格式化
# ---------------------------------------------------------------------------
def _translate_error(error_type: str, message: str, ctx: Mapping[str, Any]) -> str:
    if message.startswith("Value error, "):
        message = message[len("Value error, ") :]
    if error_type == "missing":
        return "缺少必填配置项"
    if error_type == "extra_forbidden":
        return "未知配置项（请检查拼写，配置键必须与配置项清单一致）"
    if error_type in ("int_parsing", "int_type"):
        return "必须是整数"
    if error_type in ("float_parsing", "float_type"):
        return "必须是数字"
    if error_type in ("bool_parsing", "bool_type"):
        return "必须是布尔值（true/false）"
    if error_type == "string_type":
        return "必须是字符串"
    if error_type == "path_type":
        return "必须是合法的文件路径"
    if error_type == "model_type":
        return "必须是键值映射（key: value）结构"
    if error_type == "json_invalid":
        return '环境变量值不是合法 JSON（列表请写成 ["CPUExecutionProvider"] 形式）'
    if error_type == "literal_error":
        return f"取值不在允许范围内（期望 {ctx.get('expected', '允许值之一')}）"
    if error_type == "greater_than":
        return f"必须大于 {ctx.get('gt')}"
    if error_type == "greater_than_equal":
        return f"必须大于等于 {ctx.get('ge')}"
    if error_type == "less_than":
        return f"必须小于 {ctx.get('lt')}"
    if error_type == "less_than_equal":
        return f"必须小于等于 {ctx.get('le')}"
    if error_type == "string_too_short":
        return f"长度不能小于 {ctx.get('min_length')}"
    return message


def format_validation_errors(exc: ValidationError) -> list[str]:
    """把 pydantic 校验错误转换为逐项中文错误信息列表。"""
    messages: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ()))
        detail = _translate_error(
            str(error.get("type", "")),
            str(error.get("msg", "")),
            error.get("ctx") or {},
        )
        messages.append(f"{location}: {detail}" if location else detail)
    return messages


# ---------------------------------------------------------------------------
# 脱敏摘要
# ---------------------------------------------------------------------------
def config_summary(settings: Settings) -> dict[str, Any]:
    """返回配置的脱敏摘要（嵌套字典，可直接 JSON 序列化）。

    隐藏值：``admin.initial_password`` → ``***``（未设置时为 ``null``）；
    ``camera.rtsp.url`` 去掉 ``user:pass@`` 凭据部分。
    """
    app = settings.app
    logging_cfg = settings.logging
    web = settings.web
    admin = settings.admin
    inference = settings.inference
    camera = settings.camera
    pipeline = settings.pipeline
    models_cfg = settings.models
    return {
        "app": {
            "data_dir": str(app.data_dir),
            "db_path": str(app.db_path),
            "media_dir": str(app.media_dir),
            "models_dir": str(app.models_dir),
            "timezone": app.timezone,
        },
        "logging": {
            "level": logging_cfg.level,
            "format": logging_cfg.format,
            "file": str(logging_cfg.file) if logging_cfg.file is not None else None,
        },
        "web": {
            "host": web.host,
            "port": web.port,
            "static_dir": str(web.static_dir),
            "session": {
                "cookie_name": web.session.cookie_name,
                "ttl_hours": web.session.ttl_hours,
                "idle_timeout_minutes": web.session.idle_timeout_minutes,
                "secure": web.session.secure,
            },
            "max_upload_bytes": web.max_upload_bytes,
            "max_templates_per_person": web.max_templates_per_person,
            "login_max_failures": web.login_max_failures,
            "login_lockout_seconds": web.login_lockout_seconds,
        },
        "admin": {
            "username": admin.username,
            "initial_password": "***" if admin.initial_password else None,
        },
        "inference": {
            "host": inference.host,
            "port": inference.port,
            "internal_base_url": inference.internal_base_url,
            "request_timeout_seconds": inference.request_timeout_seconds,
        },
        "camera": {
            "source_type": camera.source_type,
            "rtsp": {
                "url": redact_rtsp_url(camera.rtsp.url) if camera.rtsp.url else "",
                "transport": camera.rtsp.transport,
                "open_timeout_s": camera.rtsp.open_timeout_s,
                "read_timeout_s": camera.rtsp.read_timeout_s,
            },
            "usb": {
                "index": camera.usb.index,
                "width": camera.usb.width,
                "height": camera.usb.height,
                "fps": camera.usb.fps,
            },
            "file": {
                "path": str(camera.file.path),
                "loop": camera.file.loop,
                "realtime": camera.file.realtime,
                "fps": camera.file.fps,
            },
            "max_frame_age_ms": camera.max_frame_age_ms,
            "stall_timeout_s": camera.stall_timeout_s,
            "reconnect": {
                "min_delay_s": camera.reconnect.min_delay_s,
                "max_delay_s": camera.reconnect.max_delay_s,
            },
        },
        "pipeline": {
            "detect_fps": pipeline.detect_fps,
            "preview_fps": pipeline.preview_fps,
            "preview_jpeg_quality": pipeline.preview_jpeg_quality,
            "snapshot_jpeg_quality": pipeline.snapshot_jpeg_quality,
            "snapshot_max_width_px": pipeline.snapshot_max_width_px,
            "annotation_font_path": (
                str(pipeline.annotation_font_path)
                if pipeline.annotation_font_path is not None
                else None
            ),
        },
        "models": {
            "manifest_path": str(models_cfg.manifest_path),
            "providers_priority": list(models_cfg.providers_priority),
            "detector": {
                "file": models_cfg.detector.file,
                "input_size": models_cfg.detector.input_size,
                "conf_threshold": models_cfg.detector.conf_threshold,
                "nms_iou": models_cfg.detector.nms_iou,
                "max_detections": models_cfg.detector.max_detections,
            },
            "embedder": {
                "file": models_cfg.embedder.file,
                "input_size": models_cfg.embedder.input_size,
            },
        },
        "recognition": {
            "similarity_threshold": settings.recognition.similarity_threshold,
            "ambiguity_margin": settings.recognition.ambiguity_margin,
            "interval_ms": settings.recognition.interval_ms,
        },
        "quality": {
            "min_face_size_px": settings.quality.min_face_size_px,
            "min_face_ratio": settings.quality.min_face_ratio,
            "min_det_score": settings.quality.min_det_score,
            "min_blur_score": settings.quality.min_blur_score,
            "max_upload_pixels": settings.quality.max_upload_pixels,
        },
        "tracking": {
            "high_thresh": settings.tracking.high_thresh,
            "low_thresh": settings.tracking.low_thresh,
            "new_track_thresh": settings.tracking.new_track_thresh,
            "match_iou_threshold": settings.tracking.match_iou_threshold,
            "confirm_hits": settings.tracking.confirm_hits,
            "track_buffer_frames": settings.tracking.track_buffer_frames,
            "min_box_side_px": settings.tracking.min_box_side_px,
            "matcher": settings.tracking.matcher,
        },
        "dedup": {"cooldown_seconds": settings.dedup.cooldown_seconds},
        "gallery": {"poll_interval_seconds": settings.gallery.poll_interval_seconds},
        "liveness": {
            "enabled": settings.liveness.enabled,
            "provider": settings.liveness.provider,
        },
        "actuator": {"type": settings.actuator.type},
        "retention": {
            "events_days": settings.retention.events_days,
            "snapshots_days": settings.retention.snapshots_days,
            "cleanup_time": settings.retention.cleanup_time,
            "batch_size": settings.retention.batch_size,
            "orphan_grace_hours": settings.retention.orphan_grace_hours,
        },
    }


__all__ = [
    "ConfigError",
    "Settings",
    "config_summary",
    "format_validation_errors",
    "load_config",
    "resolve_config_path",
]
