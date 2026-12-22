"""特征模型版本跟踪与底库重载通知单元测试。"""

from __future__ import annotations

import logging

import pytest

from face_access.application.services.embedder import (
    EmbedderVersionTracker,
    extract_embedder_version,
)
from face_access.application.services.errors import InferenceUnavailableError
from face_access.application.services.notifier import GalleryNotifier


class _FakeInference:
    def __init__(self) -> None:
        self.health_result: object = {}
        self.reload_calls = 0
        self.reload_error: Exception | None = None

    def health(self) -> dict:
        if isinstance(self.health_result, Exception):
            raise self.health_result
        return self.health_result  # type: ignore[return-value]

    def reload_gallery(self) -> dict:
        self.reload_calls += 1
        if self.reload_error is not None:
            raise self.reload_error
        return {"status": "ok"}


@pytest.mark.parametrize(
    ("health", "expected"),
    [
        ({"models": {"embedder": {"version": " w600k:abcdef123456 "}}}, "w600k:abcdef123456"),
        (
            {"models": {"embedder": {"id": "w600k", "sha256_prefix": "abcdef123456"}}},
            "w600k:abcdef123456",
        ),
        (
            {
                "models": {
                    "embedder": {
                        "version": "explicit:v1",
                        "id": "w600k",
                        "sha256_prefix": "abcdef123456",
                    }
                }
            },
            "explicit:v1",
        ),
        ({"models": {"embedder": {"id": "w600k"}}}, None),
        ({"models": {"embedder": {"sha256_prefix": "abcdef"}}}, None),
        ({"models": {"embedder": {"version": "  ", "id": "  ", "sha256_prefix": "x"}}}, None),
        ({"models": {"embedder": {"version": 123}}}, None),
        ({"models": {"embedder": "bad"}}, None),
        ({"models": {}}, None),
        ({}, None),
    ],
)
def test_extract_embedder_version(health: dict, expected: str | None) -> None:
    assert extract_embedder_version(health) == expected


@pytest.mark.parametrize("payload", [None, [], "text", 42])
def test_extract_embedder_version_non_dict(payload: object) -> None:
    assert extract_embedder_version(payload) is None  # type: ignore[arg-type]


def test_tracker_returns_none_when_never_available() -> None:
    inference = _FakeInference()
    inference.health_result = InferenceUnavailableError("down")
    tracker = EmbedderVersionTracker(inference)  # type: ignore[arg-type]
    assert tracker.current() is None
    assert tracker.cached is None


def test_tracker_caches_last_successful_version() -> None:
    inference = _FakeInference()
    inference.health_result = {"models": {"embedder": {"version": "v1:aaaa"}}}
    tracker = EmbedderVersionTracker(inference)  # type: ignore[arg-type]
    assert tracker.current() == "v1:aaaa"
    assert tracker.cached == "v1:aaaa"

    inference.health_result = InferenceUnavailableError("down")
    assert tracker.current() == "v1:aaaa"

    # 健康响应缺少版本信息时也回退缓存
    inference.health_result = {"models": {}}
    assert tracker.current() == "v1:aaaa"

    # 新版本出现后更新缓存
    inference.health_result = {"models": {"embedder": {"version": "v2:bbbb"}}}
    assert tracker.current() == "v2:bbbb"
    assert tracker.cached == "v2:bbbb"


def test_notifier_returns_true_when_reload_succeeds() -> None:
    inference = _FakeInference()
    notifier = GalleryNotifier(inference)  # type: ignore[arg-type]
    assert notifier.notify() is True
    assert inference.reload_calls == 1


def test_notifier_swallows_failure_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="face_access.gallery")
    inference = _FakeInference()
    inference.reload_error = InferenceUnavailableError("down")
    notifier = GalleryNotifier(inference)  # type: ignore[arg-type]
    assert notifier.notify() is False
    assert inference.reload_calls == 1
    events = [
        getattr(record, "event", None)
        for record in caplog.records
        if record.name == "face_access.gallery"
    ]
    assert "gallery_reload_failed" in events
    record = next(r for r in caplog.records if getattr(r, "event", None) == "gallery_reload_failed")
    assert record.error_type == "InferenceUnavailableError"
    assert "down" not in record.getMessage()
