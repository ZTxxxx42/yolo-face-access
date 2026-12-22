"""HttpInferenceClient 单元测试（httpx.MockTransport，无真实网络）。"""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import httpx
import pytest

from face_access.application.services.errors import (
    CameraUnavailableError,
    InferenceUnavailableError,
    InvalidImageError,
    PayloadTooLargeError,
)
from face_access.infrastructure.inference_client import HttpInferenceClient

BASE_URL = "http://127.0.0.1:8100"


def _client(handler: Any, *, async_handler: Any = None) -> HttpInferenceClient:
    return HttpInferenceClient(
        BASE_URL,
        timeout_seconds=1.5,
        transport=httpx.MockTransport(handler),
        async_transport=httpx.MockTransport(async_handler) if async_handler else None,
    )


def _extraction_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "face_count": 1,
        "reason": None,
        "metrics": {
            "det_score": 0.91,
            "blur_score": 110.5,
            "face_size_px": 96,
            "face_ratio": 0.25,
        },
        "aligned_jpeg_b64": base64.b64encode(b"\xff\xd8aligned").decode("ascii"),
        "embedding": [0.5, -0.25, 1],
        "embedding_dim": 3,
        "embedder_version": "w600k:abc",
    }
    payload.update(overrides)
    return payload


# -- health --------------------------------------------------------------


def test_health_returns_payload_and_calls_internal_endpoint() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"status": "ok"})

    with _client(handler) as client:
        assert client.health() == {"status": "ok"}
    assert seen[0].method == "GET"
    assert str(seen[0].url) == f"{BASE_URL}/internal/health"


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(500, json={"error": "boom"}), "推理服务暂不可用"),
        (httpx.Response(503), "推理服务暂不可用"),
        (httpx.Response(200, content=b"not json"), "推理服务返回了无法识别的数据"),
        (httpx.Response(200, json=[1, 2]), "推理服务返回了无法识别的数据"),
    ],
)
def test_health_error_mapping(response: httpx.Response, message: str) -> None:
    with _client(lambda request: response) as client, pytest.raises(
        InferenceUnavailableError
    ) as exc_info:
        client.health()
    assert exc_info.value.message == message
    assert exc_info.value.code == "inference_unavailable"


@pytest.mark.parametrize(
    ("exc", "message"),
    [
        (httpx.ConnectError("refused"), "无法连接推理服务"),
        (httpx.ReadTimeout("timeout"), "推理服务响应超时"),
        (httpx.ConnectTimeout("timeout"), "推理服务响应超时"),
    ],
)
def test_transport_errors_map_to_inference_unavailable(
    exc: Exception, message: str
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc

    with _client(handler) as client, pytest.raises(InferenceUnavailableError) as exc_info:
        client.health()
    assert exc_info.value.message == message


# -- extract_face --------------------------------------------------------


def test_extract_face_parses_full_payload_and_sends_multipart() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_extraction_payload(face_count=1, reason="ok"))

    with _client(handler) as client:
        result = client.extract_face(
            b"\xff\xd8raw", filename="face.jpg", content_type="image/jpeg"
        )
    assert result.face_count == 1
    assert result.reason == "ok"
    assert result.det_score == 0.91
    assert result.blur_score == 110.5
    assert result.face_size_px == 96
    assert result.face_ratio == 0.25
    assert result.aligned_jpeg == b"\xff\xd8aligned"
    assert result.embedding == (0.5, -0.25, 1.0)
    assert result.embedding_dim == 3
    assert result.embedder_version == "w600k:abc"

    request = seen[0]
    assert request.method == "POST"
    assert request.url.path == "/internal/faces/extract"
    assert request.headers["content-type"].startswith("multipart/form-data; boundary=")
    body = request.read()
    assert b'name="save_aligned"' in body
    assert b"false" in body
    assert b'filename="face.jpg"' in body
    assert b"\xff\xd8raw" in body


def test_extract_face_defaults_and_optional_fields() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "face_count": 0,
                "reason": "no_face",
                "metrics": None,
                "aligned_jpeg_b64": None,
                "embedding": [],
                "embedder_version": "   ",
            },
        )

    with _client(handler) as client:
        result = client.extract_face(b"img")
    assert result.face_count == 0
    assert result.reason == "no_face"
    assert result.det_score is None
    assert result.blur_score is None
    assert result.face_size_px is None
    assert result.face_ratio is None
    assert result.aligned_jpeg is None
    assert result.embedding is None
    assert result.embedding_dim is None
    assert result.embedder_version is None


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"reason": "no_face"}, "推理服务返回了无法识别的数据"),
        ({"face_count": "1"}, "推理服务返回了无法识别的数据"),
        ({"face_count": True}, "推理服务返回了无法识别的数据"),
        ([], "推理服务返回了无法识别的数据"),
        ({"face_count": 1, "aligned_jpeg_b64": "!!!not-base64"}, "推理服务返回的人脸图像数据损坏"),
        ({"face_count": 1, "embedding": [0.1, "bad"]}, "推理服务返回的特征向量格式错误"),
        ({"face_count": 1, "embedding": [0.1, True]}, "推理服务返回的特征向量格式错误"),
    ],
)
def test_extract_face_malformed_payload(payload: Any, message: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    with _client(handler) as client, pytest.raises(InferenceUnavailableError) as exc_info:
        client.extract_face(b"img")
    assert exc_info.value.message == message


def test_extract_face_non_json_200_raises() -> None:
    with _client(lambda request: httpx.Response(200, content=b"xxx")) as client, pytest.raises(
        InferenceUnavailableError, match="无法识别的数据"
    ):
        client.extract_face(b"img")


@pytest.mark.parametrize(
    ("response", "error_type", "message"),
    [
        (
            httpx.Response(400, json={"error": {"code": "invalid_image"}}),
            InvalidImageError,
            "图片无法解码",
        ),
        (
            httpx.Response(400, json={"error": "invalid_image"}),
            InvalidImageError,
            "图片无法解码",
        ),
        (
            httpx.Response(400, json={"error": {"code": "image_too_large"}}),
            PayloadTooLargeError,
            "图片像素总数超过推理服务上限，无法处理",
        ),
        (
            httpx.Response(400, json={"error": {"code": "other"}}),
            InferenceUnavailableError,
            "推理服务暂不可用",
        ),
        (
            httpx.Response(500, json={"error": {"code": "invalid_image"}}),
            InferenceUnavailableError,
            "推理服务暂不可用",
        ),
        (
            httpx.Response(422, content=b"not json"),
            InferenceUnavailableError,
            "推理服务暂不可用",
        ),
    ],
)
def test_extract_face_business_errors(
    response: httpx.Response, error_type: type[Exception], message: str
) -> None:
    with _client(lambda request: response) as client, pytest.raises(error_type) as exc_info:
        client.extract_face(b"img")
    assert str(exc_info.value) == message
    if error_type is PayloadTooLargeError:
        assert exc_info.value.code == "image_too_large"  # type: ignore[attr-defined]


# -- capture_face --------------------------------------------------------


def test_capture_face_posts_json_and_parses() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_extraction_payload())

    with _client(handler) as client:
        result = client.capture_face()
    assert result.face_count == 1
    assert seen[0].method == "POST"
    assert seen[0].url.path == "/internal/faces/capture"
    assert json.loads(seen[0].read()) == {}


def test_capture_face_camera_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"code": "camera_unavailable"}})

    with _client(handler) as client, pytest.raises(CameraUnavailableError) as exc_info:
        client.capture_face()
    assert exc_info.value.code == "camera_unavailable"
    assert "摄像头" in exc_info.value.message


def test_capture_face_other_failure_and_bad_json() -> None:
    with (
        _client(lambda request: httpx.Response(503, json={"error": "other"})) as client,
        pytest.raises(InferenceUnavailableError, match="推理服务暂不可用"),
    ):
        client.capture_face()
    with _client(lambda request: httpx.Response(200, content=b"bad")) as client, pytest.raises(
        InferenceUnavailableError, match="无法识别的数据"
    ):
        client.capture_face()


# -- reload_gallery ------------------------------------------------------


def test_reload_gallery_success_and_failure() -> None:
    seen: list[httpx.Request] = []

    def ok(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"status": "ok", "version": 3})

    with _client(ok) as client:
        assert client.reload_gallery() == {"status": "ok", "version": 3}
    assert seen[0].method == "POST"
    assert seen[0].url.path == "/internal/gallery/reload"

    with _client(lambda request: httpx.Response(500)) as client, pytest.raises(
        InferenceUnavailableError, match="推理服务底库重载失败"
    ):
        client.reload_gallery()
    with _client(lambda request: httpx.Response(200, json=["bad"])) as client, pytest.raises(
        InferenceUnavailableError, match="无法识别的数据"
    ):
        client.reload_gallery()


# -- preview -------------------------------------------------------------


@pytest.mark.parametrize(("annotated", "expected"), [(True, "1"), (False, "0")])
def test_get_preview_frame_params(annotated: bool, expected: str) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=b"\xff\xd8jpeg")

    with _client(handler) as client:
        assert client.get_preview_frame(annotated=annotated) == b"\xff\xd8jpeg"
    assert seen[0].method == "GET"
    assert seen[0].url.path == "/internal/preview/frame"
    assert seen[0].url.params["annotated"] == expected


def test_get_preview_frame_errors() -> None:
    with (
        _client(lambda request: httpx.Response(503, json={"error": "no_frame"})) as client,
        pytest.raises(CameraUnavailableError),
    ):
        client.get_preview_frame()
    with _client(
        lambda request: httpx.Response(503, json={"error": {"code": "no_frame"}})
    ) as client, pytest.raises(CameraUnavailableError):
        client.get_preview_frame()
    with _client(lambda request: httpx.Response(502)) as client, pytest.raises(
        InferenceUnavailableError, match="推理服务暂不可用"
    ):
        client.get_preview_frame()


def _collect_stream(client: HttpInferenceClient, *, annotated: bool = True) -> list[bytes]:
    async def scenario() -> list[bytes]:
        chunks: list[bytes] = []
        async for chunk in client.open_preview_stream(annotated=annotated):
            chunks.append(chunk)
        return chunks

    return asyncio.run(scenario())


def test_open_preview_stream_yields_chunks_and_passes_annotated() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=b"frame-1frame-2")

    with _client(lambda request: httpx.Response(500), async_handler=handler) as client:
        chunks = _collect_stream(client, annotated=True)
        assert b"".join(chunks) == b"frame-1frame-2"
        assert seen[-1].method == "GET"
        assert seen[-1].url.path == "/internal/preview.mjpg"
        assert seen[-1].url.params["annotated"] == "1"

        _collect_stream(client, annotated=False)
        assert seen[-1].url.params["annotated"] == "0"


def test_client_disables_env_proxy_for_loopback() -> None:
    # 内部调用只访问 127.0.0.1，必须禁用 httpx 默认 trust_env，避免 Windows 系统代理
    # 或 HTTP_PROXY 环境变量把回环请求转发到代理导致 502。
    with HttpInferenceClient(BASE_URL) as client:
        assert client._client._trust_env is False


def test_open_preview_stream_non_200_and_transport_error() -> None:
    def status_503(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "no_frame"})

    with (
        _client(lambda request: httpx.Response(200), async_handler=status_503) as client,
        pytest.raises(InferenceUnavailableError, match="推理服务预览流暂不可用"),
    ):
        _collect_stream(client)

    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with (
        _client(lambda request: httpx.Response(200), async_handler=broken) as client,
        pytest.raises(InferenceUnavailableError, match="推理服务预览流中断"),
    ):
        _collect_stream(client)


def test_client_close_is_idempotent() -> None:
    client = _client(lambda request: httpx.Response(200, json={}))
    client.close()
    client.close()
