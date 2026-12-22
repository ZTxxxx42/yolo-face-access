"""Web → 推理服务内部 HTTP 客户端（DESIGN 6.3）。

职责：

- 使用 ``httpx`` 访问本机推理服务的 ``/internal/*`` 端点；
- 统一超时与错误映射：连接失败/超时/5xx/响应畸形 → ``InferenceUnavailableError``（503）；
  业务性错误映射为明确错误码（``invalid_image``、``image_too_large``、``camera_unavailable``）。

测试可通过 ``transport``（同步）与 ``async_transport``（异步）注入 ``httpx.MockTransport``，
应用层则通过 ``InferenceClient`` 协议注入假实现。
"""

from __future__ import annotations

import base64
import binascii
from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx

from face_access.application.services.errors import (
    CameraUnavailableError,
    InferenceUnavailableError,
    InvalidImageError,
    PayloadTooLargeError,
)
from face_access.application.services.protocols import FaceExtraction

_MJPEG_CONTENT_TYPE = "multipart/x-mixed-replace; boundary=frame"
_STREAM_CHUNK_SIZE = 64 * 1024


def _error_code(response: httpx.Response) -> str | None:
    """从推理服务错误响应中提取 ``error.code``（兼容 ``{"error": "code"}`` 简写）。"""
    try:
        payload = response.json()
    except ValueError:
        return None
    if not isinstance(payload, Mapping):
        return None
    error = payload.get("error")
    if isinstance(error, str):
        return error
    if isinstance(error, Mapping):
        code = error.get("code")
        if isinstance(code, str):
            return code
    return None


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    return None


def _parse_extraction(payload: Any) -> FaceExtraction:
    if not isinstance(payload, Mapping):
        raise InferenceUnavailableError("推理服务返回了无法识别的数据")
    face_count = _as_int(payload.get("face_count"))
    if face_count is None:
        raise InferenceUnavailableError("推理服务返回了无法识别的数据")
    reason = payload.get("reason")
    if not isinstance(reason, str):
        reason = None

    metrics = payload.get("metrics")
    det_score = blur_score = face_size_px = face_ratio = None
    if isinstance(metrics, Mapping):
        det_score = _as_float(metrics.get("det_score"))
        blur_score = _as_float(metrics.get("blur_score"))
        raw_size = metrics.get("face_size_px")
        face_size_px = _as_int(raw_size) if raw_size is not None else None
        face_ratio = _as_float(metrics.get("face_ratio"))

    aligned_jpeg: bytes | None = None
    raw_b64 = payload.get("aligned_jpeg_b64")
    if isinstance(raw_b64, str) and raw_b64:
        try:
            aligned_jpeg = base64.b64decode(raw_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise InferenceUnavailableError("推理服务返回的人脸图像数据损坏") from exc

    embedding: tuple[float, ...] | None = None
    raw_embedding = payload.get("embedding")
    if isinstance(raw_embedding, list) and raw_embedding:
        values: list[float] = []
        for item in raw_embedding:
            number = _as_float(item)
            if number is None:
                raise InferenceUnavailableError("推理服务返回的特征向量格式错误")
            values.append(number)
        embedding = tuple(values)

    embedding_dim = _as_int(payload.get("embedding_dim"))
    embedder_version = payload.get("embedder_version")
    if not isinstance(embedder_version, str) or not embedder_version.strip():
        embedder_version = None

    return FaceExtraction(
        face_count=face_count,
        reason=reason,
        det_score=det_score,
        blur_score=blur_score,
        face_size_px=face_size_px,
        face_ratio=face_ratio,
        aligned_jpeg=aligned_jpeg,
        embedding=embedding,
        embedding_dim=embedding_dim,
        embedder_version=embedder_version,
    )


class HttpInferenceClient:
    """基于 ``httpx`` 的推理服务内部客户端（实现 ``InferenceClient`` 协议）。"""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 10.0,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = httpx.Timeout(timeout_seconds)
        self._client = httpx.Client(
            base_url=self._base_url,
            timeout=self._timeout,
            transport=transport,
            follow_redirects=False,
            # 内部调用只访问本机回环，忽略系统代理/环境变量代理，避免被代理转发
            trust_env=False,
        )
        self._async_transport = async_transport

    # -- 生命周期 ---------------------------------------------------------
    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> HttpInferenceClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- 内部请求封装 -----------------------------------------------------
    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            return self._client.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise InferenceUnavailableError("推理服务响应超时") from exc
        except httpx.HTTPError as exc:
            raise InferenceUnavailableError("无法连接推理服务") from exc

    def _json_or_unavailable(self, response: httpx.Response) -> Any:
        if response.status_code != 200:
            raise InferenceUnavailableError("推理服务暂不可用")
        try:
            return response.json()
        except ValueError as exc:
            raise InferenceUnavailableError("推理服务返回了无法识别的数据") from exc

    # -- 健康检查 ---------------------------------------------------------
    def health(self) -> dict[str, Any]:
        response = self._request("GET", "/internal/health")
        payload = self._json_or_unavailable(response)
        if not isinstance(payload, dict):
            raise InferenceUnavailableError("推理服务返回了无法识别的数据")
        return payload

    # -- 人脸提取 / 抓拍 --------------------------------------------------
    def extract_face(
        self,
        image_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> FaceExtraction:
        files = {
            "file": (
                filename or "upload.jpg",
                image_bytes,
                content_type or "application/octet-stream",
            )
        }
        data = {"save_aligned": "false"}
        response = self._request("POST", "/internal/faces/extract", files=files, data=data)
        if response.status_code == 200:
            try:
                payload = response.json()
            except ValueError as exc:
                raise InferenceUnavailableError("推理服务返回了无法识别的数据") from exc
            return _parse_extraction(payload)
        code = _error_code(response)
        if response.status_code == 400 and code == "invalid_image":
            raise InvalidImageError("图片无法解码")
        if response.status_code == 400 and code == "image_too_large":
            raise PayloadTooLargeError(
                "图片像素总数超过推理服务上限，无法处理",
                code="image_too_large",
            )
        raise InferenceUnavailableError("推理服务暂不可用")

    def capture_face(self) -> FaceExtraction:
        response = self._request("POST", "/internal/faces/capture", json={})
        if response.status_code == 200:
            try:
                payload = response.json()
            except ValueError as exc:
                raise InferenceUnavailableError("推理服务返回了无法识别的数据") from exc
            return _parse_extraction(payload)
        if response.status_code == 503 and _error_code(response) == "camera_unavailable":
            raise CameraUnavailableError("当前没有可用的摄像头画面，请稍后重试")
        raise InferenceUnavailableError("推理服务暂不可用")

    # -- 底库重载 ---------------------------------------------------------
    def reload_gallery(self) -> dict[str, Any]:
        response = self._request("POST", "/internal/gallery/reload", json={})
        if response.status_code != 200:
            raise InferenceUnavailableError("推理服务底库重载失败")
        try:
            payload = response.json()
        except ValueError as exc:
            raise InferenceUnavailableError("推理服务返回了无法识别的数据") from exc
        if not isinstance(payload, dict):
            raise InferenceUnavailableError("推理服务返回了无法识别的数据")
        return payload

    # -- 预览 -------------------------------------------------------------
    def get_preview_frame(self, *, annotated: bool = True) -> bytes:
        response = self._request(
            "GET",
            "/internal/preview/frame",
            params={"annotated": "1" if annotated else "0"},
        )
        if response.status_code == 200:
            return response.content
        if response.status_code == 503 and _error_code(response) == "no_frame":
            raise CameraUnavailableError("当前没有可用的摄像头画面，请稍后重试")
        raise InferenceUnavailableError("推理服务暂不可用")

    async def open_preview_stream(self, *, annotated: bool = True) -> AsyncIterator[bytes]:
        """透传推理服务的 MJPEG 流；调用方负责在断开时关闭生成器。

        首次建立连接失败时抛 ``InferenceUnavailableError``（路由在建立流之前已先探测
        可达性）；流建立后的中断直接结束迭代，由浏览器自动重连。
        """
        timeout = httpx.Timeout(self._timeout.read, connect=self._timeout.connect)
        params = {"annotated": "1" if annotated else "0"}
        async with httpx.AsyncClient(
            base_url=self._base_url,
            timeout=timeout,
            transport=self._async_transport,
            follow_redirects=False,
            trust_env=False,
        ) as client:
            try:
                async with client.stream(
                    "GET", "/internal/preview.mjpg", params=params
                ) as response:
                    if response.status_code != 200:
                        raise InferenceUnavailableError("推理服务预览流暂不可用")
                    async for chunk in response.aiter_bytes(chunk_size=_STREAM_CHUNK_SIZE):
                        if chunk:
                            yield chunk
            except httpx.HTTPError as exc:
                raise InferenceUnavailableError("推理服务预览流中断") from exc


__all__ = ["HttpInferenceClient"]
