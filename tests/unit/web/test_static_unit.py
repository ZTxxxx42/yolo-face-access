"""静态托管纯函数与 serve_static 单元测试。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse

from face_access.application.services.errors import NotFoundAppError
from face_access.web.static import (
    STATIC_UNAVAILABLE_MESSAGE,
    _has_extension,
    is_api_path,
    serve_static,
)


def _request(path: str = "/") -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": path,
            "headers": [],
            "query_string": b"",
            "state": {"request_id": "rid-static"},
        }
    )


def _call(full_path: str, static_dir: Path):
    return asyncio.run(serve_static(_request(f"/{full_path}"), full_path, static_dir=static_dir))


def _make_dist(root: Path) -> Path:
    dist = root / "dist"
    (dist / "assets").mkdir(parents=True, exist_ok=True)
    (dist / "index.html").write_text("<html>index</html>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log('ok')", encoding="utf-8")
    return dist


def test_is_api_path() -> None:
    assert is_api_path("api") is True
    assert is_api_path("api/healthz") is True
    assert is_api_path("api/persons/p1/faces") is True
    assert is_api_path("apix") is False
    assert is_api_path("") is False
    assert is_api_path("assets/app.js") is False
    assert is_api_path("/api/healthz") is False  # 调用方传入的是去掉前导斜杠的路径


def test_has_extension() -> None:
    assert _has_extension("app.js") is True
    assert _has_extension("index.html") is True
    assert _has_extension("dashboard") is False
    assert _has_extension("route") is False
    assert _has_extension("v1.2") is True
    assert _has_extension(".env") is False
    assert _has_extension(".hidden.js") is True


def test_serve_static_rejects_api_path(tmp_path: Path) -> None:
    with pytest.raises(NotFoundAppError) as exc_info:
        _call("api/persons", tmp_path)
    assert exc_info.value.code == "not_found"
    assert exc_info.value.message == "接口不存在"


def test_serve_static_without_dist_returns_fallback_json_at_root(tmp_path: Path) -> None:
    response = _call("", tmp_path / "missing")
    assert isinstance(response, JSONResponse)
    assert response.status_code == 200
    body = json.loads(response.body)
    assert body["service"] == "face_access"
    assert body["status"] == "ok"
    assert body["health"] == "/api/healthz"
    assert "frontend/dist" in body["message"]


def test_serve_static_without_index_returns_503_for_other_paths(tmp_path: Path) -> None:
    (tmp_path / "dist").mkdir()
    response = _call("dashboard", tmp_path / "dist")
    assert isinstance(response, JSONResponse)
    assert response.status_code == 503
    body = json.loads(response.body)
    assert body["error"]["code"] == "static_unavailable"
    assert body["error"]["message"] == STATIC_UNAVAILABLE_MESSAGE
    assert body["error"]["request_id"] == "rid-static"
    assert response.headers["x-request-id"] == "rid-static"


def test_serve_static_serves_existing_files_and_spa_fallback(tmp_path: Path) -> None:
    dist = _make_dist(tmp_path)
    index_response = _call("", dist)
    assert isinstance(index_response, FileResponse)
    assert Path(index_response.path) == (dist / "index.html").resolve()

    asset_response = _call("assets/app.js", dist)
    assert isinstance(asset_response, FileResponse)
    assert Path(asset_response.path) == (dist / "assets" / "app.js").resolve()

    spa_response = _call("dashboard/persons/42", dist)
    assert isinstance(spa_response, FileResponse)
    assert Path(spa_response.path) == (dist / "index.html").resolve()
    assert spa_response.media_type == "text/html; charset=utf-8"


def test_serve_static_missing_file_with_extension_is_404(tmp_path: Path) -> None:
    dist = _make_dist(tmp_path)
    with pytest.raises(NotFoundAppError):
        _call("assets/missing.js", dist)


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        "assets/.hidden.js",
        "../outside.txt",
        "assets/../../outside.txt",
        "assets/./app.js",
        "assets\\app.js",
        "assets/app.js\x00",
        "C:/Windows/win.ini",
        "/assets/app.js",
    ],
)
def test_serve_static_rejects_unsafe_paths(tmp_path: Path, path: str) -> None:
    dist = _make_dist(tmp_path)
    with pytest.raises(NotFoundAppError):
        _call(path, dist)
