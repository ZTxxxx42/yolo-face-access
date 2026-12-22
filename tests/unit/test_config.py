"""配置加载与校验测试（DESIGN 第 7 章）。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from face_access.infrastructure.config import (
    ConfigError,
    Settings,
    config_summary,
    load_config,
    resolve_config_path,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _leaf_paths(data: Any, prefix: str = "") -> set[str]:
    """把嵌套 dict 的叶子键展开为点分路径集合（list 视为叶子）。"""
    if isinstance(data, dict):
        result: set[str] = set()
        for key, value in data.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            result |= _leaf_paths(value, path)
        return result
    return {prefix}


def _errors(path: Path) -> list[str]:
    with pytest.raises(ConfigError) as exc_info:
        load_config(path)
    return exc_info.value.errors


# ---------------------------------------------------------------------------
# 默认值与加载来源
# ---------------------------------------------------------------------------
def test_defaults(write_config: Any, config_dir: Path) -> None:
    settings = load_config(write_config({}))
    base = config_dir.resolve()

    assert settings.app.data_dir == base / "data"
    assert settings.app.db_path == base / "data" / "face_access.db"
    assert settings.app.media_dir == base / "data" / "media"
    assert settings.app.models_dir == base / "models"
    assert settings.app.timezone is None

    assert settings.logging.level == "INFO"
    assert settings.logging.format == "json"
    assert settings.logging.file is None

    assert settings.web.host == "0.0.0.0"
    assert settings.web.port == 8000
    assert settings.web.static_dir == base / "frontend" / "dist"
    assert settings.web.session.cookie_name == "fa_session"
    assert settings.web.session.ttl_hours == 12
    assert settings.web.session.idle_timeout_minutes == 120
    assert settings.web.session.secure is False
    assert settings.web.max_upload_bytes == 10485760
    assert settings.web.max_templates_per_person == 20
    assert settings.web.login_max_failures == 5
    assert settings.web.login_lockout_seconds == 60

    assert settings.admin.username == "admin"
    assert settings.admin.initial_password is None

    assert settings.inference.host == "127.0.0.1"
    assert settings.inference.port == 8100
    assert settings.inference.internal_base_url == "http://127.0.0.1:8100"
    assert settings.inference.request_timeout_seconds == 10

    assert settings.camera.source_type == "file"
    assert settings.camera.rtsp.url == ""
    assert settings.camera.rtsp.transport == "tcp"
    assert settings.camera.rtsp.open_timeout_s == 5
    assert settings.camera.rtsp.read_timeout_s == 5
    assert settings.camera.usb.index == 0
    assert settings.camera.usb.width == 1280
    assert settings.camera.usb.height == 720
    assert settings.camera.usb.fps == 15
    assert settings.camera.file.path == base / "sample.mp4"
    assert settings.camera.file.loop is True
    assert settings.camera.file.realtime is True
    assert settings.camera.file.fps == 15
    assert settings.camera.max_frame_age_ms == 1500
    assert settings.camera.stall_timeout_s == 3
    assert settings.camera.reconnect.min_delay_s == 1
    assert settings.camera.reconnect.max_delay_s == 30

    assert settings.pipeline.detect_fps == 5
    assert settings.pipeline.preview_fps == 10
    assert settings.pipeline.preview_jpeg_quality == 80
    assert settings.pipeline.snapshot_jpeg_quality == 85
    assert settings.pipeline.snapshot_max_width_px == 1280
    assert settings.pipeline.annotation_font_path is None

    assert settings.models.manifest_path == base / "models" / "manifest.json"
    assert settings.models.providers_priority == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert settings.models.detector.file is None
    assert settings.models.detector.input_size == 640
    assert settings.models.detector.conf_threshold == 0.5
    assert settings.models.detector.nms_iou == 0.45
    assert settings.models.detector.max_detections == 20
    assert settings.models.embedder.file is None
    assert settings.models.embedder.input_size == 112

    assert settings.recognition.similarity_threshold == 0.45
    assert settings.recognition.ambiguity_margin == 0.0
    assert settings.recognition.interval_ms == 500

    assert settings.quality.min_face_size_px == 80
    assert settings.quality.min_face_ratio == 0.03
    assert settings.quality.min_det_score == 0.6
    assert settings.quality.min_blur_score == 60
    assert settings.quality.max_upload_pixels == 40_000_000

    assert settings.tracking.high_thresh == 0.5
    assert settings.tracking.low_thresh == 0.1
    assert settings.tracking.new_track_thresh == 0.6
    assert settings.tracking.match_iou_threshold == 0.8
    assert settings.tracking.confirm_hits == 2
    assert settings.tracking.track_buffer_frames == 30
    assert settings.tracking.min_box_side_px == 20
    assert settings.tracking.matcher == "greedy"

    assert settings.dedup.cooldown_seconds == 5
    assert settings.gallery.poll_interval_seconds == 2
    assert settings.liveness.enabled is False
    assert settings.liveness.provider == "noop"
    assert settings.actuator.type == "noop"

    assert settings.retention.events_days == 90
    assert settings.retention.snapshots_days == 30
    assert settings.retention.cleanup_time == "03:00"
    assert settings.retention.batch_size == 500
    assert settings.retention.orphan_grace_hours == 24


def test_empty_yaml_file_uses_defaults(write_config: Any) -> None:
    settings = load_config(write_config(raw=""))
    assert isinstance(settings, Settings)
    assert settings.web.port == 8000


def test_yaml_values_partial_override(write_config: Any) -> None:
    path = write_config(
        {
            "web": {"port": 9000, "max_templates_per_person": 50},
            "camera": {
                "source_type": "rtsp",
                "rtsp": {"url": "rtsp://192.168.1.64:554/Streaming/Channels/102"},
            },
            "recognition": {"similarity_threshold": 0.5},
            "retention": {"events_days": 30, "snapshots_days": 7},
        }
    )
    settings = load_config(path)
    assert settings.web.port == 9000
    assert settings.web.max_templates_per_person == 50
    # 同一节内未写的键保留默认值
    assert settings.web.host == "0.0.0.0"
    assert settings.web.session.ttl_hours == 12
    assert settings.camera.source_type == "rtsp"
    assert settings.camera.rtsp.url == "rtsp://192.168.1.64:554/Streaming/Channels/102"
    assert settings.camera.rtsp.transport == "tcp"
    assert settings.recognition.similarity_threshold == 0.5
    assert settings.retention.events_days == 30
    assert settings.retention.snapshots_days == 7


def test_env_overrides_yaml(write_config: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write_config(
        {
            "web": {"port": 9000},
            "recognition": {"similarity_threshold": 0.3},
            "admin": {"username": "from_yaml"},
        }
    )
    monkeypatch.setenv("FACE_ACCESS__WEB__PORT", "9001")
    monkeypatch.setenv("FACE_ACCESS__RECOGNITION__SIMILARITY_THRESHOLD", "0.55")
    monkeypatch.setenv("FACE_ACCESS__ADMIN__INITIAL_PASSWORD", "from-env-secret")
    monkeypatch.setenv(
        "FACE_ACCESS__MODELS__PROVIDERS_PRIORITY", '["CPUExecutionProvider"]'
    )
    settings = load_config(path)
    assert settings.web.port == 9001
    assert settings.recognition.similarity_threshold == 0.55
    # 环境变量只覆盖指定键，YAML 其余键仍生效
    assert settings.admin.username == "from_yaml"
    assert settings.admin.initial_password == "from-env-secret"
    assert settings.models.providers_priority == ["CPUExecutionProvider"]


def test_env_nested_rtsp_url(write_config: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write_config({"camera": {"source_type": "rtsp"}})
    monkeypatch.setenv(
        "FACE_ACCESS__CAMERA__RTSP__URL", "rtsp://user:pass@192.168.1.64:554/ch1"
    )
    settings = load_config(path)
    assert settings.camera.source_type == "rtsp"
    assert settings.camera.rtsp.url == "rtsp://user:pass@192.168.1.64:554/ch1"


def test_invalid_env_json_reports_clear_error(
    write_config: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_config({})
    monkeypatch.setenv("FACE_ACCESS__MODELS__PROVIDERS_PRIORITY", "CPUExecutionProvider")
    errors = _errors(path)
    assert any("models.providers_priority" in item for item in errors)


def test_config_path_from_env(write_config: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write_config({"web": {"port": 8123}})
    monkeypatch.setenv("FACE_ACCESS_CONFIG", str(path))
    assert resolve_config_path() == path.resolve()
    settings = load_config()
    assert settings.web.port == 8123


def test_explicit_path_beats_env(
    write_config: Any, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = write_config({"web": {"port": 8124}}, name="other.yaml")
    monkeypatch.setenv("FACE_ACCESS_CONFIG", str(config_dir / "does-not-exist.yaml"))
    assert load_config(other).web.port == 8124


def test_default_path_relative_to_cwd(
    write_config: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config({"web": {"port": 8777}}, directory=tmp_path / "config")
    monkeypatch.chdir(tmp_path)
    assert load_config().web.port == 8777


# ---------------------------------------------------------------------------
# 路径解析
# ---------------------------------------------------------------------------
def test_relative_paths_resolved_against_config_dir(
    write_config: Any, config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_config(
        {
            "app": {
                "data_dir": "var/data",
                "db_path": "db/custom.sqlite",
                "media_dir": "var/media",
                "models_dir": "weights",
            },
            "logging": {"file": "logs/app.log"},
            "web": {"static_dir": "../static"},
            "camera": {"file": {"path": "videos/a.mp4"}},
            "pipeline": {"annotation_font_path": "fonts/noto.ttf"},
            "models": {"manifest_path": "manifests/custom.json"},
        }
    )
    # 从另一个工作目录加载，验证解析基准是配置文件目录而非 cwd
    monkeypatch.chdir(tmp_path)
    settings = load_config(path)
    base = config_dir.resolve()

    assert settings.app.data_dir == base / "var" / "data"
    assert settings.app.db_path == base / "db" / "custom.sqlite"
    assert settings.app.media_dir == base / "var" / "media"
    assert settings.app.models_dir == base / "weights"
    assert settings.logging.file == base / "logs" / "app.log"
    assert settings.web.static_dir == (base / "../static").resolve()
    assert settings.camera.file.path == base / "videos" / "a.mp4"
    assert settings.pipeline.annotation_font_path == base / "fonts" / "noto.ttf"
    assert settings.models.manifest_path == base / "manifests" / "custom.json"


def test_derived_paths_follow_custom_dirs(write_config: Any, config_dir: Path) -> None:
    base = config_dir.resolve()
    settings = load_config(write_config({"app": {"data_dir": "var/data", "models_dir": "weights"}}))
    assert settings.app.db_path == base / "var" / "data" / "face_access.db"
    assert settings.app.media_dir == base / "var" / "data" / "media"
    assert settings.models.manifest_path == base / "weights" / "manifest.json"


def test_null_derived_paths_use_derived_defaults(write_config: Any, config_dir: Path) -> None:
    base = config_dir.resolve()
    settings = load_config(
        write_config(
            {
                "app": {
                    "data_dir": "var/data",
                    "db_path": None,
                    "media_dir": "  ",
                    "models_dir": "weights",
                },
                "models": {"manifest_path": None},
            }
        )
    )
    assert settings.app.db_path == base / "var" / "data" / "face_access.db"
    assert settings.app.media_dir == base / "var" / "data" / "media"
    assert settings.models.manifest_path == base / "weights" / "manifest.json"


def test_absolute_paths_kept(write_config: Any, tmp_path: Path) -> None:
    data_dir = (tmp_path / "abs_data").resolve()
    db_path = (tmp_path / "abs_db" / "x.db").resolve()
    settings = load_config(
        write_config({"app": {"data_dir": str(data_dir), "db_path": str(db_path)}})
    )
    assert settings.app.data_dir == data_dir
    assert settings.app.db_path == db_path
    assert settings.app.media_dir == data_dir / "media"


# ---------------------------------------------------------------------------
# 校验规则
# ---------------------------------------------------------------------------
def test_retention_snapshots_days_must_not_exceed_events_days(write_config: Any) -> None:
    errors = _errors(write_config({"retention": {"events_days": 7, "snapshots_days": 8}}))
    assert len(errors) == 1
    assert "retention" in errors[0]
    assert "snapshots_days" in errors[0]
    assert "events_days" in errors[0]


def test_retention_equal_days_allowed(write_config: Any) -> None:
    settings = load_config(write_config({"retention": {"events_days": 10, "snapshots_days": 10}}))
    assert settings.retention.events_days == 10


def test_rtsp_source_requires_url(write_config: Any) -> None:
    errors = _errors(write_config({"camera": {"source_type": "rtsp"}}))
    assert len(errors) == 1
    assert "camera" in errors[0]
    assert "rtsp.url" in errors[0]
    assert "FACE_ACCESS__CAMERA__RTSP__URL" in errors[0]


def test_rtsp_url_scheme_validated(write_config: Any) -> None:
    errors = _errors(
        write_config({"camera": {"source_type": "rtsp", "rtsp": {"url": "http://host/x"}}})
    )
    assert any("camera.rtsp.url" in item for item in errors)


def test_liveness_enabled_rejected(write_config: Any) -> None:
    errors = _errors(write_config({"liveness": {"enabled": True}}))
    assert len(errors) == 1
    assert "liveness" in errors[0]
    assert "noop" in errors[0]
    assert "enabled=false" in errors[0]


def test_actuator_only_noop(write_config: Any) -> None:
    errors = _errors(write_config({"actuator": {"type": "gpio"}}))
    assert len(errors) == 1
    assert "actuator.type" in errors[0]
    assert "noop" in errors[0]


def test_actuator_noop_allowed(write_config: Any) -> None:
    assert load_config(write_config({"actuator": {"type": "noop"}})).actuator.type == "noop"


def test_invalid_timezone(write_config: Any) -> None:
    errors = _errors(write_config({"app": {"timezone": "Mars/Olympus"}}))
    assert len(errors) == 1
    assert "app.timezone" in errors[0]
    assert "IANA" in errors[0]


def test_valid_timezone(write_config: Any) -> None:
    settings = load_config(write_config({"app": {"timezone": "Asia/Shanghai"}}))
    assert settings.app.timezone == "Asia/Shanghai"


def test_empty_timezone_treated_as_none(write_config: Any) -> None:
    settings = load_config(write_config({"app": {"timezone": "  "}}))
    assert settings.app.timezone is None


def test_initial_password_null_allowed(write_config: Any) -> None:
    settings = load_config(write_config({"admin": {"initial_password": None}}))
    assert settings.admin.initial_password is None


def test_initial_password_blank_treated_as_none(write_config: Any) -> None:
    settings = load_config(write_config({"admin": {"initial_password": "   "}}))
    assert settings.admin.initial_password is None


def test_initial_password_too_short_rejected(write_config: Any) -> None:
    errors = _errors(write_config({"admin": {"initial_password": "123456789"}}))
    assert len(errors) == 1
    assert errors[0].startswith("admin.initial_password")
    assert "不能少于 10 个字符" in errors[0]


def test_initial_password_min_length_allowed(write_config: Any) -> None:
    settings = load_config(write_config({"admin": {"initial_password": "1234567890"}}))
    assert settings.admin.initial_password == "1234567890"


@pytest.mark.parametrize(
    "placeholder",
    [
        "change-me-before-first-start",
        "CHANGE-ME-BEFORE-FIRST-START",
        "  change-me-before-first-start  ",
    ],
)
def test_initial_password_placeholder_rejected(write_config: Any, placeholder: str) -> None:
    errors = _errors(write_config({"admin": {"initial_password": placeholder}}))
    assert len(errors) == 1
    assert errors[0].startswith("admin.initial_password")
    assert "占位" in errors[0]


def test_initial_password_placeholder_from_env_rejected(
    write_config: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_config({})
    monkeypatch.setenv("FACE_ACCESS__ADMIN__INITIAL_PASSWORD", "change-me-before-first-start")
    errors = _errors(path)
    assert len(errors) == 1
    assert errors[0].startswith("admin.initial_password")
    assert "占位" in errors[0]


@pytest.mark.parametrize(
    ("data", "field"),
    [
        ({"web": {"port": 0}}, "web.port"),
        ({"web": {"port": 70000}}, "web.port"),
        ({"inference": {"port": 65536}}, "inference.port"),
        ({"pipeline": {"preview_jpeg_quality": 0}}, "pipeline.preview_jpeg_quality"),
        ({"pipeline": {"preview_jpeg_quality": 96}}, "pipeline.preview_jpeg_quality"),
        ({"recognition": {"similarity_threshold": 1.5}}, "recognition.similarity_threshold"),
        ({"recognition": {"ambiguity_margin": -0.1}}, "recognition.ambiguity_margin"),
        ({"tracking": {"matcher": "kuhn_munkres"}}, "tracking.matcher"),
        ({"tracking": {"low_thresh": 0.9, "high_thresh": 0.5}}, "tracking"),
        ({"camera": {"rtsp": {"transport": "http"}}}, "camera.rtsp.transport"),
        ({"camera": {"reconnect": {"min_delay_s": 5, "max_delay_s": 1}}}, "camera.reconnect"),
        ({"camera": {"source_type": "webcam"}}, "camera.source_type"),
        ({"retention": {"cleanup_time": "24:00"}}, "retention.cleanup_time"),
        ({"retention": {"cleanup_time": "3:00"}}, "retention.cleanup_time"),
        ({"retention": {"cleanup_time": "abc"}}, "retention.cleanup_time"),
        ({"retention": {"batch_size": 5001}}, "retention.batch_size"),
        ({"logging": {"level": "TRACE"}}, "logging.level"),
        ({"logging": {"format": "xml"}}, "logging.format"),
        ({"liveness": {"provider": "silent"}}, "liveness.provider"),
        ({"inference": {"internal_base_url": "127.0.0.1:8100"}}, "inference.internal_base_url"),
        ({"web": {"port": "abc"}}, "web.port"),
        ({"web": {"max_templates_per_person": 0}}, "web.max_templates_per_person"),
        ({"web": {"max_templates_per_person": 201}}, "web.max_templates_per_person"),
        ({"web": {"max_templates_per_person": "abc"}}, "web.max_templates_per_person"),
        ({"models": {"providers_priority": []}}, "models.providers_priority"),
        ({"camera": {"source_type": "file"}, "unknown_section": {}}, "unknown_section"),
        ({"web": {"not_a_key": 1}}, "web.not_a_key"),
    ],
)
def test_invalid_values_rejected(write_config: Any, data: dict[str, Any], field: str) -> None:
    errors = _errors(write_config(data))
    assert errors, f"期望校验失败: {data}"
    assert any(item.startswith(field) for item in errors), errors


def test_multiple_errors_reported(write_config: Any) -> None:
    errors = _errors(
        write_config(
            {
                "web": {"port": 70000},
                "liveness": {"enabled": True},
                "retention": {"events_days": 1, "snapshots_days": 2},
            }
        )
    )
    assert len(errors) == 3
    joined = "\n".join(errors)
    assert "web.port" in joined
    assert "liveness" in joined
    assert "snapshots_days" in joined


def test_error_message_is_chinese_without_pydantic_prefix(write_config: Any) -> None:
    errors = _errors(write_config({"liveness": {"enabled": True}}))
    assert errors[0].startswith("liveness")
    assert "Value error" not in errors[0]


@pytest.mark.parametrize(
    "bad_file",
    ["/etc/models/det.onnx", "C:\\models\\det.onnx", "../det.onnx", "sub/../../det.onnx"],
)
def test_model_file_must_be_relative_under_models_dir(write_config: Any, bad_file: str) -> None:
    errors = _errors(write_config({"models": {"detector": {"file": bad_file}}}))
    assert any("models.detector.file" in item for item in errors), errors


def test_model_file_relative_and_null_allowed(write_config: Any) -> None:
    settings = load_config(
        write_config(
            {
                "models": {
                    "detector": {"file": "sub/yolo.onnx"},
                    "embedder": {"file": "arcface.onnx"},
                }
            }
        )
    )
    assert settings.models.detector.file == "sub/yolo.onnx"
    assert settings.models.embedder.file == "arcface.onnx"


def test_empty_model_file_becomes_none(write_config: Any) -> None:
    settings = load_config(write_config({"models": {"detector": {"file": "  "}}}))
    assert settings.models.detector.file is None


def test_hungarian_matcher_allowed(write_config: Any, scipy_available: Any) -> None:
    scipy_available(True)
    settings = load_config(write_config({"tracking": {"matcher": "hungarian"}}))
    assert settings.tracking.matcher == "hungarian"


def test_hungarian_matcher_requires_scipy(write_config: Any, scipy_available: Any) -> None:
    scipy_available(False)
    errors = _errors(write_config({"tracking": {"matcher": "hungarian"}}))
    assert len(errors) == 1
    assert errors[0].startswith("tracking")
    assert "scipy" in errors[0]
    assert "uv sync --extra hungarian" in errors[0]
    assert "Value error" not in errors[0]


def test_hungarian_matcher_missing_scipy_module_reported(
    write_config: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """真实环境中 scipy 未安装时 find_spec 可能抛 ModuleNotFoundError，也应按缺失处理。"""
    original_find_spec = importlib.util.find_spec

    def _raise_missing(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "scipy" or name.startswith("scipy."):
            raise ModuleNotFoundError("No module named 'scipy'", name="scipy")
        return original_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", _raise_missing)
    errors = _errors(write_config({"tracking": {"matcher": "hungarian"}}))
    assert len(errors) == 1
    assert "uv sync --extra hungarian" in errors[0]


def test_greedy_matcher_does_not_require_scipy(
    write_config: Any, scipy_available: Any
) -> None:
    scipy_available(False)
    settings = load_config(write_config({"tracking": {"matcher": "greedy"}}))
    assert settings.tracking.matcher == "greedy"


def test_logging_level_lowercase_normalized(write_config: Any) -> None:
    settings = load_config(write_config({"logging": {"level": "debug"}}))
    assert settings.logging.level == "DEBUG"


# ---------------------------------------------------------------------------
# 文件级错误
# ---------------------------------------------------------------------------
def test_missing_config_file(tmp_path: Path) -> None:
    missing = tmp_path / "nope.yaml"
    with pytest.raises(ConfigError) as exc_info:
        load_config(missing)
    assert any("配置文件不存在" in item for item in exc_info.value.errors)


def test_config_path_is_directory(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as exc_info:
        load_config(tmp_path)
    assert any("不是文件" in item for item in exc_info.value.errors)


def test_invalid_yaml_syntax(write_config: Any) -> None:
    path = write_config(raw="web:\n  port: [8000\n")
    with pytest.raises(ConfigError) as exc_info:
        load_config(path)
    assert any("YAML 语法错误" in item for item in exc_info.value.errors)


def test_top_level_must_be_mapping(write_config: Any) -> None:
    path = write_config(raw="- a\n- b\n")
    with pytest.raises(ConfigError) as exc_info:
        load_config(path)
    assert any("顶层必须是键值映射" in item for item in exc_info.value.errors)


# ---------------------------------------------------------------------------
# 脱敏摘要
# ---------------------------------------------------------------------------
def test_config_summary_redacts_secrets(
    write_config: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_config(
        {
            "camera": {
                "source_type": "rtsp",
                "rtsp": {"url": "rtsp://alice:s3cret@192.168.1.64:554/Streaming/Channels/102"},
            },
            "admin": {"initial_password": "admin-super-secret"},
        }
    )
    summary = config_summary(load_config(path))
    rendered = json.dumps(summary, ensure_ascii=False)

    assert summary["admin"]["initial_password"] == "***"
    assert summary["camera"]["rtsp"]["url"] == "rtsp://192.168.1.64:554/Streaming/Channels/102"
    for secret in ("s3cret", "alice", "admin-super-secret"):
        assert secret not in rendered


def test_config_summary_without_secrets(write_config: Any, config_dir: Path) -> None:
    summary = config_summary(load_config(write_config({})))
    assert summary["admin"]["initial_password"] is None
    assert summary["camera"]["rtsp"]["url"] == ""
    # 路径以字符串形式输出，保证可 JSON 序列化
    assert summary["app"]["db_path"] == str(config_dir.resolve() / "data" / "face_access.db")
    assert summary["logging"]["file"] is None
    json.dumps(summary)


def test_summary_paths_do_not_leak_when_rtsp_url_has_no_credentials(write_config: Any) -> None:
    path = write_config(
        {
            "camera": {
                "source_type": "rtsp",
                "rtsp": {"url": "rtsp://192.168.1.64:554/ch1"},
            }
        }
    )
    summary = config_summary(load_config(path))
    assert summary["camera"]["rtsp"]["url"] == "rtsp://192.168.1.64:554/ch1"


# ---------------------------------------------------------------------------
# 模板一致性
# ---------------------------------------------------------------------------
def test_example_config_is_complete_and_valid() -> None:
    example_path = REPO_ROOT / "config" / "config.example.yaml"
    example_data = yaml.safe_load(example_path.read_text(encoding="utf-8"))
    assert isinstance(example_data, dict)

    settings = load_config(example_path)
    summary = config_summary(settings)

    # 模板覆盖第 7 章全部配置键（叶子路径集合一致）
    assert _leaf_paths(example_data) == _leaf_paths(summary)
    # 模板值即默认值
    assert settings.camera.source_type == "file"
    assert settings.admin.initial_password is None
    assert settings.logging.format == "json"
    assert settings.pipeline.preview_jpeg_quality == 80
    assert settings.recognition.similarity_threshold == 0.45
    assert settings.retention.cleanup_time == "03:00"
    assert settings.models.providers_priority == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    # 相对路径统一相对配置文件所在目录解析（DESIGN 第 7 章）
    config_dir = example_path.parent
    assert settings.models.manifest_path == (config_dir / "models" / "manifest.json").resolve()
    assert settings.app.db_path == (config_dir / "data" / "face_access.db").resolve()


def test_manifest_example_matches_design() -> None:
    manifest_path = REPO_ROOT / "models" / "manifest.example.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    detector = manifest["models"]["detector"]
    embedder = manifest["models"]["embedder"]
    assert detector["id"] == "yolo11n-face-640"
    assert detector["file"] == "yolo11n-face.onnx"
    assert detector["input"]["shape"] == [1, 3, 640, 640]
    assert detector["output"]["shape"] == [1, 20, 8400]
    assert embedder["id"] == "arcface-mbf-512"
    assert embedder["file"] == "arcface-mobilefacenet.onnx"
    assert embedder["output"]["embedding_dim"] == 512
    assert embedder["preprocess_ref"] == "arcface-112"


def test_example_files_not_secret() -> None:
    example = (REPO_ROOT / "config" / "config.example.yaml").read_text(encoding="utf-8")
    assert "initial_password: null" in example
    assert "url: \"\"" in example
