"""结构化日志测试（DESIGN 9.1）。"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import pytest

from face_access.infrastructure.config import load_config
from face_access.infrastructure.logging_setup import (
    DEFAULT_EVENT,
    LOG_FILE_BACKUP_COUNT,
    LOG_FILE_MAX_BYTES,
    JsonFormatter,
    ServiceFilter,
    TextFormatter,
    log_event,
    redact_rtsp_url,
    redact_text,
    setup_logging,
)


@pytest.fixture
def restore_root_logging() -> Iterator[None]:
    """保存并恢复根 logger 的 handlers 与级别（setup_logging 会替换它们）。"""
    root = logging.getLogger()
    old_handlers = root.handlers[:]
    old_level = root.level
    try:
        yield
    finally:
        for handler in root.handlers[:]:
            root.removeHandler(handler)
            handler.close()
        root.setLevel(old_level)
        for handler in old_handlers:
            root.addHandler(handler)


def _setup(
    write_config: Any,
    *,
    service: str = "web",
    level: str = "INFO",
    fmt: str = "json",
    file: str | None = None,
) -> None:
    logging_cfg: dict[str, Any] = {"level": level, "format": fmt, "file": file}
    path = write_config({"logging": logging_cfg})
    setup_logging(load_config(path), service)


def _last_json(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.strip()]
    assert lines, "期望至少输出一行日志"
    return json.loads(lines[-1])


# ---------------------------------------------------------------------------
# JSON 格式与字段
# ---------------------------------------------------------------------------
def test_json_log_fields(
    restore_root_logging: None, write_config: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _setup(write_config, service="web")
    logger = logging.getLogger("face_access.test")
    log_event(
        logger,
        logging.INFO,
        "config_loaded",
        "配置已加载",
        request_id="req-1",
        track_id=3,
        person_id="p-001",
    )
    payload = _last_json(capsys)

    assert list(payload)[:5] == ["ts", "level", "logger", "event", "message"]
    assert payload["level"] == "INFO"
    assert payload["logger"] == "face_access.test"
    assert payload["event"] == "config_loaded"
    assert payload["message"] == "配置已加载"
    assert payload["service"] == "web"
    assert payload["request_id"] == "req-1"
    assert payload["track_id"] == 3
    assert payload["person_id"] == "p-001"

    ts = datetime.fromisoformat(payload["ts"])
    assert ts.tzinfo is not None, "ts 必须带 UTC 偏移"
    assert len(payload["ts"]) >= 25  # 毫秒精度


def test_plain_logger_gets_default_event_and_service(
    restore_root_logging: None, write_config: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _setup(write_config, service="inference")
    logging.getLogger("face_access.test").info("hello")
    payload = _last_json(capsys)
    assert payload["event"] == DEFAULT_EVENT
    assert payload["service"] == "inference"
    assert payload["message"] == "hello"


def test_explicit_service_not_overridden(
    restore_root_logging: None, write_config: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _setup(write_config, service="web")
    log_event(logging.getLogger("face_access.test"), logging.INFO, "x", service="custom")
    payload = _last_json(capsys)
    assert payload["service"] == "custom"


def test_level_filtering(
    restore_root_logging: None, write_config: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _setup(write_config, level="WARNING")
    assert logging.getLogger().level == logging.WARNING
    logger = logging.getLogger("face_access.test")
    logger.info("should be dropped")
    log_event(logger, logging.ERROR, "failure", "出错了")
    out = capsys.readouterr().out
    assert "should be dropped" not in out
    payload = json.loads(out.strip().splitlines()[-1])
    assert payload["level"] == "ERROR"
    assert payload["event"] == "failure"


def test_event_context_types_are_json_safe(
    restore_root_logging: None, write_config: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _setup(write_config)
    log_event(
        logging.getLogger("face_access.test"),
        logging.INFO,
        "stats",
        "统计",
        path=Path("data/media/faces/a.jpg"),
        meta={"a": 1, "b": "text"},
        items=["x", "y"],
        flag=True,
        ratio=0.5,
    )
    payload = _last_json(capsys)
    assert payload["path"] == str(Path("data/media/faces/a.jpg"))
    assert payload["meta"] == {"a": 1, "b": "text"}
    assert payload["items"] == ["x", "y"]
    assert payload["flag"] is True
    assert payload["ratio"] == 0.5


def test_exception_traceback_is_redacted(
    restore_root_logging: None, write_config: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _setup(write_config)
    logger = logging.getLogger("face_access.test")
    try:
        raise ValueError("connect failed token=topsecret password=hunter2")
    except ValueError:
        logger.error("连接失败", exc_info=True)
    payload = _last_json(capsys)
    assert "exception" in payload
    assert "ValueError" in payload["exception"]
    assert "topsecret" not in payload["exception"]
    assert "hunter2" not in payload["exception"]
    assert "token=***" in payload["exception"]
    assert "password=***" in payload["exception"]


def test_each_record_is_single_line_json(
    restore_root_logging: None, write_config: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _setup(write_config)
    logger = logging.getLogger("face_access.test")
    log_event(logger, logging.INFO, "multi", "第一行\n第二行")
    log_event(logger, logging.WARNING, "second", "第二条")
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 2
    assert json.loads(lines[0])["message"] == "第一行\n第二行"
    assert json.loads(lines[1])["event"] == "second"


# ---------------------------------------------------------------------------
# 脱敏
# ---------------------------------------------------------------------------
def test_message_redacts_rtsp_credentials(
    restore_root_logging: None, write_config: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _setup(write_config)
    logger = logging.getLogger("face_access.test")
    logger.warning("拉流失败 rtsp://user:pass@192.168.1.64:554/Streaming/Channels/102")
    payload = _last_json(capsys)
    assert "user:pass" not in payload["message"]
    assert "rtsp://192.168.1.64:554/Streaming/Channels/102" in payload["message"]


def test_message_redacts_password_and_authorization(
    restore_root_logging: None, write_config: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _setup(write_config)
    logger = logging.getLogger("face_access.test")
    logger.info("login password=hunter2 token=abc123")
    payload = _last_json(capsys)
    assert "hunter2" not in payload["message"]
    assert "abc123" not in payload["message"]
    assert "password=***" in payload["message"]
    assert "token=***" in payload["message"]

    logger.info("Authorization: Bearer eyJhbGciOi.secret")
    payload = _last_json(capsys)
    assert "eyJhbGciOi" not in payload["message"]
    assert "Authorization: ***" in payload["message"]


def test_context_fields_redacted(
    restore_root_logging: None, write_config: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _setup(write_config)
    logger = logging.getLogger("face_access.test")
    log_event(
        logger,
        logging.INFO,
        "login_failed",
        "登录失败",
        password="p@ssw0rd",
        session_token="tok-123",
        cookie="fa_session=abc",
        initial_password="init-secret",
        nested={
            "password": "nested-secret",
            "rtsp_url": "rtsp://alice:s3cret@10.0.0.5:554/ch1",
            "ok": "value",
        },
        headers={"Authorization": "Bearer zzz", "X-Request-Id": "req-9"},
    )
    payload = _last_json(capsys)
    assert payload["password"] == "***"
    assert payload["session_token"] == "***"
    assert payload["cookie"] == "***"
    assert payload["initial_password"] == "***"
    assert payload["nested"]["password"] == "***"
    assert payload["nested"]["rtsp_url"] == "rtsp://10.0.0.5:554/ch1"
    assert payload["nested"]["ok"] == "value"
    assert payload["headers"]["Authorization"] == "***"
    assert payload["headers"]["X-Request-Id"] == "req-9"

    raw = json.dumps(payload, ensure_ascii=False)
    secrets = (
        "p@ssw0rd",
        "tok-123",
        "abc",
        "init-secret",
        "nested-secret",
        "alice",
        "s3cret",
        "zzz",
    )
    for secret in secrets:
        assert secret not in raw


def test_none_sensitive_value_stays_none(
    restore_root_logging: None, write_config: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _setup(write_config)
    log_event(logging.getLogger("face_access.test"), logging.INFO, "x", password=None)
    assert _last_json(capsys)["password"] is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("rtsp://user:pass@192.168.1.64:554/Streaming/Channels/102", "rtsp://192.168.1.64:554/Streaming/Channels/102"),
        ("rtsps://user:pass@cam.example.com:322/live", "rtsps://cam.example.com:322/live"),
        ("rtsp://user@host/path", "rtsp://host/path"),
        ("rtsp://host:554/path", "rtsp://host:554/path"),
        ("rtsp://user:pass@[::1]:554/ch", "rtsp://[::1]:554/ch"),
        ("rtsp://user:p%40ss@host:554/ch?x=1", "rtsp://host:554/ch?x=1"),
        ("", ""),
    ],
)
def test_redact_rtsp_url(raw: str, expected: str) -> None:
    assert redact_rtsp_url(raw) == expected


@pytest.mark.parametrize(
    ("raw", "forbidden", "expected"),
    [
        ("rtsp://admin:12345@10.0.0.1:554/ch", "12345", "rtsp://10.0.0.1:554/ch"),
        ("password=secret123", "secret123", "password=***"),
        ("pwd: abcdef", "abcdef", "pwd: ***"),
        ("session_token=tok999", "tok999", "session_token=***"),
        ("Cookie: fa_session=xyz", "xyz", "Cookie: ***"),
        ("Set-Cookie: fa_session=xyz; HttpOnly", "xyz", "Set-Cookie: ***"),
    ],
)
def test_redact_text(raw: str, forbidden: str, expected: str) -> None:
    redacted = redact_text(raw)
    assert forbidden not in redacted
    assert redacted == expected


def test_redact_text_keeps_normal_text() -> None:
    text = "识别到人员 person_001，相似度 0.82"
    assert redact_text(text) == text


# ---------------------------------------------------------------------------
# 文本格式
# ---------------------------------------------------------------------------
def test_text_format(
    restore_root_logging: None, write_config: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _setup(write_config, service="inference", fmt="text")
    logger = logging.getLogger("face_access.test")
    log_event(logger, logging.INFO, "track_confirmed", "轨迹确认", track_id=7)
    out = capsys.readouterr().out.strip()
    assert "INFO" in out
    assert "face_access.test" in out
    assert "event=track_confirmed" in out
    assert "track_id=7" in out
    assert "| 轨迹确认" in out
    assert "service=inference" in out


# ---------------------------------------------------------------------------
# handler 配置
# ---------------------------------------------------------------------------
def test_stream_handler_only_by_default(
    restore_root_logging: None, write_config: Any
) -> None:
    _setup(write_config)
    root = logging.getLogger()
    assert len(root.handlers) == 1
    handler = root.handlers[0]
    assert isinstance(handler, logging.StreamHandler)
    assert not isinstance(handler, RotatingFileHandler)
    assert isinstance(handler.formatter, JsonFormatter)
    assert any(isinstance(f, ServiceFilter) for f in handler.filters)


def test_text_format_selects_text_formatter(
    restore_root_logging: None, write_config: Any
) -> None:
    _setup(write_config, fmt="text")
    assert isinstance(logging.getLogger().handlers[0].formatter, TextFormatter)


def test_rotating_file_handler(
    restore_root_logging: None, write_config: Any, config_dir: Path
) -> None:
    _setup(write_config, file="logs/app.log", fmt="json")
    root = logging.getLogger()
    file_handlers = [h for h in root.handlers if isinstance(h, RotatingFileHandler)]
    assert len(file_handlers) == 1
    handler = file_handlers[0]
    assert handler.maxBytes == LOG_FILE_MAX_BYTES == 10 * 1024 * 1024
    assert handler.backupCount == LOG_FILE_BACKUP_COUNT == 5
    assert isinstance(handler.formatter, JsonFormatter)

    log_event(logging.getLogger("face_access.test"), logging.INFO, "from_file", "写文件", n=1)
    for h in root.handlers:
        h.flush()

    log_path = config_dir.resolve() / "logs" / "app.log"
    assert log_path.is_file()
    lines = [line for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    payload = json.loads(lines[-1])
    assert payload["event"] == "from_file"
    assert payload["service"] == "web"
    assert payload["n"] == 1


def test_setup_logging_replaces_existing_handlers(
    restore_root_logging: None, write_config: Any
) -> None:
    _setup(write_config)
    _setup(write_config)
    assert len(logging.getLogger().handlers) == 1


def test_rotating_file_handler_rollover(tmp_path: Path, write_config: Any) -> None:
    """直接验证轮转逻辑（用小 maxBytes 构造，不依赖 10 MB 真实写入）。"""
    log_path = tmp_path / "rot.log"
    handler = RotatingFileHandler(log_path, maxBytes=100, backupCount=2, encoding="utf-8")
    handler.setFormatter(JsonFormatter())
    handler.addFilter(ServiceFilter("web"))
    logger = logging.getLogger("face_access.rotate_test")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        for i in range(20):
            log_event(logger, logging.INFO, "rotate", "x" * 30, seq=i)
        handler.flush()
        assert log_path.exists()
        assert (tmp_path / "rot.log.1").exists()
        assert (tmp_path / "rot.log.2").exists()
    finally:
        logger.removeHandler(handler)
        handler.close()
