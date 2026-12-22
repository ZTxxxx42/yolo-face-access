"""人脸模板上传/抓拍注册、质量校验、查询、图片读取与删除集成测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from web_helpers import (
    DEFAULT_EMBEDDER_VERSION,
    ORIGIN,
    WebTestApp,
    authenticate,
    create_person,
    create_web_client,
    face_extraction,
    make_jpeg,
    make_png,
    upload_face,
)

from face_access.application.services.errors import (
    CameraUnavailableError,
    InferenceUnavailableError,
)
from face_access.infrastructure.db.embedding import decode_embedding


@pytest.fixture
def web(tmp_path: Path, write_config) -> WebTestApp:
    app = create_web_client(tmp_path, write_config)
    authenticate(app.client)
    try:
        yield app
    finally:
        app.close()


@pytest.fixture
def person(web: WebTestApp) -> dict:
    resp = create_person(web.client, person_no="P001", name="张三", headers={"Origin": ORIGIN})
    assert resp.status_code == 201, resp.text
    return resp.json()


def _assert_error(resp, *, status: int, code: str) -> dict:
    assert resp.status_code == status, resp.text
    error = resp.json()["error"]
    assert error["code"] == code
    assert error["request_id"] == resp.headers["X-Request-Id"]
    return error


def test_upload_success_persists_aligned_image_and_embedding(
    web: WebTestApp, person: dict
) -> None:
    person_id = person["id"]
    original = make_jpeg(640, 480)
    aligned = face_extraction().aligned_jpeg
    assert aligned is not None
    version_before = web.components.repos.gallery_state.get_version()
    reloads_before = web.inference.reload_calls

    resp = upload_face(web.client, person_id, original)
    assert resp.status_code == 201, resp.text
    body = resp.json()
    face_id = body["id"]
    assert face_id
    assert body["image_url"] == f"/api/persons/{person_id}/faces/{face_id}/image"
    assert body["similarity_to_self"] == 1.0
    assert body["metrics"] == {
        "det_score": 0.95,
        "blur_score": 200.0,
        "face_size_px": 112.0,
        "face_ratio": 0.25,
    }
    assert body["embedder_version"] == DEFAULT_EMBEDDER_VERSION
    assert body["source"] == "upload"
    assert body["created_at"] == "2026-03-01T12:00:00+08:00"
    assert body["gallery_reloaded"] is True

    # 推理服务收到原始上传图片及元信息
    assert len(web.inference.extract_calls) == 1
    call = web.inference.extract_calls[0]
    assert call["data"] == original
    assert call["size"] == len(original)
    assert call["filename"] == "face.jpg"
    assert call["content_type"] == "image/jpeg"

    # 数据库记录：对齐图路径、embedding 编码、来源
    template = web.components.repos.face_template.get(face_id)
    assert template is not None
    assert template.person_id == person_id
    assert template.image_path == f"faces/{person_id}/{face_id}.jpg"
    assert template.embedding_dim == 4
    assert template.embedder_version == DEFAULT_EMBEDDER_VERSION
    assert template.source == "upload"
    assert template.det_score == 0.95
    assert template.blur_score == 200.0
    assert template.face_size_px == 112.0
    decoded = decode_embedding(template.embedding, template.embedding_dim)
    assert np.allclose(decoded, np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32))

    # 媒体目录仅保存对齐人脸 JPEG，不保存原始上传图
    rel_path = f"faces/{person_id}/{face_id}.jpg"
    assert web.components.media.exists(rel_path)
    assert web.components.media.read_bytes(rel_path) == aligned
    stored_files = web.components.media.list_files()
    assert [item.rel_path for item in stored_files] == [rel_path]
    assert original not in [web.components.media.read_bytes(item.rel_path) for item in stored_files]

    # 底库版本递增并通知重载
    assert web.components.repos.gallery_state.get_version() == version_before + 1
    assert web.inference.reload_calls == reloads_before + 1

    # 列表与图片读取
    listed = web.client.get(f"/api/persons/{person_id}/faces")
    assert listed.status_code == 200
    items = listed.json()["items"]
    assert len(items) == 1
    assert items[0]["id"] == face_id
    assert items[0]["is_usable"] is True
    assert items[0]["image_url"] == body["image_url"]
    assert "gallery_reloaded" not in items[0]

    image = web.client.get(body["image_url"])
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/jpeg"
    assert image.headers["cache-control"] == "private, max-age=3600"
    assert image.content == aligned

    # 人员详情汇总计数
    detail = web.client.get(f"/api/persons/{person_id}").json()
    assert detail["template_count"] == 1
    assert detail["usable_template_count"] == 1
    assert detail["faces"][0]["id"] == face_id


def test_upload_png_is_accepted(web: WebTestApp, person: dict) -> None:
    resp = upload_face(
        web.client,
        person["id"],
        make_png(64, 64),
        filename="face.png",
        content_type="image/png",
    )
    assert resp.status_code == 201, resp.text
    assert web.inference.extract_calls[0]["filename"] == "face.png"
    assert web.inference.extract_calls[0]["content_type"] == "image/png"


@pytest.mark.parametrize(
    ("overrides", "expected_code", "message"),
    [
        ({"face_count": 0}, "no_face", "未检测到人脸"),
        ({"face_count": 2}, "multiple_faces", "检测到多张人脸，请仅使用单人照片"),
        ({"face_size_px": 79.9}, "face_too_small", "人脸尺寸过小"),
        ({"face_ratio": 0.029}, "face_ratio_too_small", "人脸占画面比例过小"),
        ({"det_score": 0.59}, "low_detection_score", "人脸检测置信度过低"),
        ({"blur_score": 59.9}, "blurry", "人脸图像过于模糊"),
    ],
)
def test_upload_quality_rejections(
    web: WebTestApp,
    person: dict,
    overrides: dict,
    expected_code: str,
    message: str,
) -> None:
    web.inference.extract_result = face_extraction(**overrides)
    version_before = web.components.repos.gallery_state.get_version()
    reloads_before = web.inference.reload_calls
    resp = upload_face(web.client, person["id"], make_jpeg())
    error = _assert_error(resp, status=422, code=expected_code)
    assert error["message"] == message
    assert error["details"]["fields"]["file"] == message
    assert error["details"]["face_count"] == overrides.get("face_count", 1)
    assert error["details"]["thresholds"] == {
        "min_face_size_px": 80.0,
        "min_face_ratio": 0.03,
        "min_det_score": 0.6,
        "min_blur_score": 60.0,
    }
    if overrides.get("face_count", 1) == 1:
        assert error["details"]["metrics"]["det_score"] == overrides.get("det_score", 0.95)
    else:
        assert "metrics" not in error["details"]

    # 质量拒绝不落库、不写文件、不递增版本、不通知重载
    assert web.components.repos.face_template.list_by_person(person["id"]) == []
    assert web.components.media.list_files() == []
    assert web.components.repos.gallery_state.get_version() == version_before
    assert web.inference.reload_calls == reloads_before


def test_upload_quality_boundary_equals_threshold_passes(web: WebTestApp, person: dict) -> None:
    web.inference.extract_result = face_extraction(
        face_size_px=80.0, face_ratio=0.03, det_score=0.6, blur_score=60.0
    )
    resp = upload_face(web.client, person["id"], make_jpeg())
    assert resp.status_code == 201, resp.text


def test_upload_rejects_unknown_person_before_reading_image(web: WebTestApp) -> None:
    resp = upload_face(web.client, "missing-person", b"")
    error = _assert_error(resp, status=404, code="not_found")
    assert error["message"] == "人员不存在"
    assert web.inference.extract_calls == []


def test_upload_empty_and_bad_images(web: WebTestApp, person: dict) -> None:
    person_id = person["id"]

    # 空文件
    resp = upload_face(web.client, person_id, b"")
    error = _assert_error(resp, status=422, code="invalid_image")
    assert "为空" in error["message"]

    # 非图片格式 → 415
    resp = upload_face(web.client, person_id, b"not an image at all")
    _assert_error(resp, status=415, code="unsupported_media_type")

    # 声称 JPEG 魔数但内容损坏 → 422 invalid_image
    resp = upload_face(web.client, person_id, b"\xff\xd8\xff\xe0" + b"\x00" * 64)
    error = _assert_error(resp, status=422, code="invalid_image")
    assert error["details"]["fields"]["file"]

    # 校验失败不会调用推理服务
    assert web.inference.extract_calls == []
    assert web.components.media.list_files() == []


def test_upload_pixel_limit(tmp_path: Path, write_config) -> None:
    web = create_web_client(
        tmp_path, write_config, overrides={"quality": {"max_upload_pixels": 100}}
    )
    try:
        authenticate(web.client)
        person = create_person(
            web.client, person_no="P1", name="甲", headers={"Origin": ORIGIN}
        ).json()
        resp = upload_face(web.client, person["id"], make_jpeg(160, 120))
        error = _assert_error(resp, status=413, code="image_too_large")
        assert error["details"]["max_pixels"] == 100
        assert web.inference.extract_calls == []
    finally:
        web.close()


def test_upload_size_limits(tmp_path: Path, write_config) -> None:
    max_upload = 1000
    web = create_web_client(
        tmp_path, write_config, overrides={"web": {"max_upload_bytes": max_upload}}
    )
    try:
        authenticate(web.client)
        person = create_person(
            web.client, person_no="P1", name="甲", headers={"Origin": ORIGIN}
        ).json()
        person_id = person["id"]

        # 文件超过 max_upload_bytes 但请求体未超过路由体上限 → 422 validation_error
        resp = upload_face(web.client, person_id, b"x" * (max_upload + 100))
        error = _assert_error(resp, status=422, code="validation_error")
        assert "file" in error["details"]["fields"]

        # 整个请求体超过 max_upload_bytes + multipart 开销 → 413 payload_too_large
        resp = upload_face(web.client, person_id, b"x" * (max_upload + 70_000))
        error = _assert_error(resp, status=413, code="payload_too_large")
        assert error["details"]["max_bytes"] == max_upload + 64 * 1024
        assert web.inference.extract_calls == []
    finally:
        web.close()


def test_upload_multipart_and_content_type_errors(web: WebTestApp, person: dict) -> None:
    person_id = person["id"]

    # 缺少 file 字段
    resp = upload_face(web.client, person_id, field="image")
    error = _assert_error(resp, status=422, code="validation_error")
    assert "file" in error["details"]["fields"]

    # 非法 multipart 请求体
    resp = web.client.post(
        f"/api/persons/{person_id}/faces",
        content=b"not-multipart",
        headers={"Origin": ORIGIN, "Content-Type": "multipart/form-data; boundary=abc"},
    )
    _assert_error(resp, status=400, code="invalid_multipart")

    # 缺少 boundary
    resp = web.client.post(
        f"/api/persons/{person_id}/faces",
        content=b"not-multipart",
        headers={"Origin": ORIGIN, "Content-Type": "multipart/form-data"},
    )
    _assert_error(resp, status=400, code="invalid_multipart")

    # 非 JSON/multipart 的 Content-Type 被中间件拒绝
    resp = web.client.post(
        f"/api/persons/{person_id}/faces",
        content=make_jpeg(),
        headers={"Origin": ORIGIN, "Content-Type": "image/jpeg"},
    )
    _assert_error(resp, status=403, code="unsupported_content_type")

    # 跨源被拒绝
    resp = upload_face(
        web.client, person_id, headers={"Origin": "http://evil.example"}
    )
    _assert_error(resp, status=403, code="origin_check_failed")
    assert web.inference.extract_calls == []


@pytest.mark.parametrize(
    ("overrides", "message_part"),
    [
        ({"aligned_jpeg": None}, "对齐"),
        ({"embedding": None}, "特征"),
        ({"embedding_dim": None}, "特征"),
        ({"embedder_version": None}, "版本"),
        ({"det_score": None}, "质量指标不完整"),
        ({"face_size_px": None}, "质量指标不完整"),
        ({"det_score": 1.5}, "质量指标非法"),
        ({"blur_score": -1.0}, "质量指标非法"),
        ({"face_count": -1}, "检测结果非法"),
        ({"embedding": (0.1, 0.2, 0.3), "embedding_dim": 4}, "特征向量格式非法"),
    ],
)
def test_upload_incomplete_or_invalid_extraction_returns_503(
    web: WebTestApp, person: dict, overrides: dict, message_part: str
) -> None:
    web.inference.extract_result = face_extraction(**overrides)
    reloads_before = web.inference.reload_calls
    resp = upload_face(web.client, person["id"], make_jpeg())
    error = _assert_error(resp, status=503, code="inference_unavailable")
    assert message_part in error["message"]
    assert web.components.repos.face_template.list_by_person(person["id"]) == []
    assert web.components.media.list_files() == []
    assert web.inference.reload_calls == reloads_before


def test_upload_inference_unavailable_returns_503(web: WebTestApp, person: dict) -> None:
    web.inference.extract_result = InferenceUnavailableError("无法连接推理服务")
    resp = upload_face(web.client, person["id"], make_jpeg())
    error = _assert_error(resp, status=503, code="inference_unavailable")
    assert error["message"] == "无法连接推理服务"
    assert web.components.repos.face_template.list_by_person(person["id"]) == []


def test_upload_template_limit_from_config(tmp_path: Path, write_config) -> None:
    web = create_web_client(
        tmp_path, write_config, overrides={"web": {"max_templates_per_person": 2}}
    )
    try:
        assert web.settings.web.max_templates_per_person == 2
        authenticate(web.client)
        person = create_person(
            web.client, person_no="P1", name="甲", headers={"Origin": ORIGIN}
        ).json()
        person_id = person["id"]
        assert upload_face(web.client, person_id).status_code == 201
        assert upload_face(web.client, person_id).status_code == 201
        resp = upload_face(web.client, person_id)
        error = _assert_error(resp, status=409, code="template_limit_reached")
        assert error["details"]["limit"] == 2
    finally:
        web.close()


def test_explicit_max_templates_overrides_config(tmp_path: Path, write_config) -> None:
    web = create_web_client(
        tmp_path,
        write_config,
        overrides={"web": {"max_templates_per_person": 5}},
        max_templates_per_person=1,
    )
    try:
        authenticate(web.client)
        person = create_person(
            web.client, person_no="P1", name="甲", headers={"Origin": ORIGIN}
        ).json()
        person_id = person["id"]
        assert upload_face(web.client, person_id).status_code == 201
        resp = upload_face(web.client, person_id)
        error = _assert_error(resp, status=409, code="template_limit_reached")
        assert error["details"]["limit"] == 1
    finally:
        web.close()


def test_upload_template_limit(tmp_path: Path, write_config) -> None:
    web = create_web_client(tmp_path, write_config, max_templates_per_person=2)
    try:
        authenticate(web.client)
        person = create_person(
            web.client, person_no="P1", name="甲", headers={"Origin": ORIGIN}
        ).json()
        person_id = person["id"]
        reloads_before = web.inference.reload_calls
        assert upload_face(web.client, person_id).status_code == 201
        assert upload_face(web.client, person_id).status_code == 201

        extract_count = len(web.inference.extract_calls)
        resp = upload_face(web.client, person_id)
        error = _assert_error(resp, status=409, code="template_limit_reached")
        assert error["details"]["limit"] == 2
        assert len(web.inference.extract_calls) == extract_count
        assert web.inference.reload_calls == reloads_before + 2

        # 抓拍同样受限
        resp = web.client.post(
            f"/api/persons/{person_id}/faces/capture", headers={"Origin": ORIGIN}
        )
        _assert_error(resp, status=409, code="template_limit_reached")
        assert web.inference.capture_calls == 0
    finally:
        web.close()


def test_template_limit_after_delete_frees_slot(tmp_path: Path, write_config) -> None:
    web = create_web_client(tmp_path, write_config, max_templates_per_person=1)
    try:
        authenticate(web.client)
        person = create_person(
            web.client, person_no="P1", name="甲", headers={"Origin": ORIGIN}
        ).json()
        person_id = person["id"]
        first = upload_face(web.client, person_id).json()
        assert upload_face(web.client, person_id).status_code == 409

        resp = web.client.delete(
            f"/api/persons/{person_id}/faces/{first['id']}", headers={"Origin": ORIGIN}
        )
        assert resp.status_code == 204
        assert upload_face(web.client, person_id).status_code == 201
    finally:
        web.close()


def test_capture_registration(web: WebTestApp, person: dict) -> None:
    person_id = person["id"]
    version_before = web.components.repos.gallery_state.get_version()
    reloads_before = web.inference.reload_calls
    resp = web.client.post(
        f"/api/persons/{person_id}/faces/capture", headers={"Origin": ORIGIN}
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["source"] == "camera_capture"
    assert body["gallery_reloaded"] is True
    assert body["embedder_version"] == DEFAULT_EMBEDDER_VERSION
    assert web.inference.capture_calls == 1
    assert web.inference.extract_calls == []
    assert web.inference.reload_calls == reloads_before + 1
    assert web.components.repos.gallery_state.get_version() == version_before + 1
    assert web.components.media.exists(f"faces/{person_id}/{body['id']}.jpg")
    assert web.client.get(f"/api/persons/{person_id}/faces").json()["items"][0]["source"] == (
        "camera_capture"
    )


def test_capture_errors(web: WebTestApp, person: dict) -> None:
    person_id = person["id"]

    _assert_error(
        web.client.post("/api/persons/missing/faces/capture", headers={"Origin": ORIGIN}),
        status=404,
        code="not_found",
    )
    assert web.inference.capture_calls == 0

    web.inference.capture_result = CameraUnavailableError("摄像头不可用")
    error = _assert_error(
        web.client.post(f"/api/persons/{person_id}/faces/capture", headers={"Origin": ORIGIN}),
        status=503,
        code="camera_unavailable",
    )
    assert error["message"] == "摄像头不可用"
    assert web.components.media.list_files() == []

    web.inference.capture_result = face_extraction(face_count=0)
    _assert_error(
        web.client.post(f"/api/persons/{person_id}/faces/capture", headers={"Origin": ORIGIN}),
        status=422,
        code="no_face",
    )


def test_list_faces_not_found_and_empty(web: WebTestApp, person: dict) -> None:
    _assert_error(
        web.client.get("/api/persons/missing/faces"), status=404, code="not_found"
    )
    resp = web.client.get(f"/api/persons/{person['id']}/faces")
    assert resp.status_code == 200
    assert resp.json() == {"items": []}


def test_faces_usability_follows_embedder_version(web: WebTestApp, person: dict) -> None:
    person_id = person["id"]
    assert upload_face(web.client, person_id).status_code == 201

    # 推理服务报告的模型版本变化后，旧模板标记为不可用
    web.inference.health_result["models"]["embedder"]["version"] = "2.0"
    listed = web.client.get(f"/api/persons/{person_id}/faces").json()
    assert listed["items"][0]["is_usable"] is False
    assert listed["items"][0]["embedder_version"] == DEFAULT_EMBEDDER_VERSION

    detail = web.client.get(f"/api/persons/{person_id}").json()
    assert detail["template_count"] == 1
    assert detail["usable_template_count"] == 0
    assert detail["faces"][0]["is_usable"] is False

    summary = web.client.get("/api/persons").json()["items"][0]
    assert summary["template_count"] == 1
    assert summary["usable_template_count"] == 0


def test_faces_usable_when_embedder_version_unknown(tmp_path: Path, write_config) -> None:
    web = create_web_client(tmp_path, write_config)
    try:
        web.inference.health_result = InferenceUnavailableError("不可达")
        authenticate(web.client)
        person = create_person(
            web.client, person_no="P1", name="甲", headers={"Origin": ORIGIN}
        ).json()
        person_id = person["id"]
        assert upload_face(web.client, person_id).status_code == 201
        listed = web.client.get(f"/api/persons/{person_id}/faces").json()
        assert listed["items"][0]["is_usable"] is True
        detail = web.client.get(f"/api/persons/{person_id}").json()
        assert detail["usable_template_count"] == 1
    finally:
        web.close()


def test_get_face_image_errors(web: WebTestApp, person: dict) -> None:
    person_id = person["id"]
    body = upload_face(web.client, person_id).json()
    face_id = body["id"]

    # 人员不存在
    _assert_error(
        web.client.get(f"/api/persons/missing/faces/{face_id}/image"),
        status=404,
        code="not_found",
    )
    # 模板不存在
    _assert_error(
        web.client.get(f"/api/persons/{person_id}/faces/missing/image"),
        status=404,
        code="not_found",
    )
    # 模板属于其他人员
    other = create_person(
        web.client, person_no="P002", name="乙", headers={"Origin": ORIGIN}
    ).json()
    _assert_error(
        web.client.get(f"/api/persons/{other['id']}/faces/{face_id}/image"),
        status=404,
        code="not_found",
    )
    # 磁盘文件丢失
    web.components.media.delete(f"faces/{person_id}/{face_id}.jpg")
    _assert_error(
        web.client.get(body["image_url"]), status=404, code="not_found"
    )


def test_delete_face_success_and_gallery_reload(web: WebTestApp, person: dict) -> None:
    person_id = person["id"]
    body = upload_face(web.client, person_id).json()
    face_id = body["id"]
    rel_path = f"faces/{person_id}/{face_id}.jpg"
    version_before = web.components.repos.gallery_state.get_version()
    reloads_before = web.inference.reload_calls

    resp = web.client.delete(
        f"/api/persons/{person_id}/faces/{face_id}", headers={"Origin": ORIGIN}
    )
    assert resp.status_code == 204
    assert resp.content == b""
    assert resp.headers["X-Gallery-Reloaded"] == "true"
    assert web.components.repos.face_template.get(face_id) is None
    assert not web.components.media.exists(rel_path)
    assert web.components.repos.gallery_state.get_version() == version_before + 1
    assert web.inference.reload_calls == reloads_before + 1
    _assert_error(
        web.client.get(body["image_url"]), status=404, code="not_found"
    )


def test_delete_face_reload_failure_still_deletes(web: WebTestApp, person: dict) -> None:
    person_id = person["id"]
    face_id = upload_face(web.client, person_id).json()["id"]
    web.inference.reload_result = RuntimeError("推理服务不可用")
    resp = web.client.delete(
        f"/api/persons/{person_id}/faces/{face_id}", headers={"Origin": ORIGIN}
    )
    assert resp.status_code == 204
    assert resp.headers["X-Gallery-Reloaded"] == "false"
    assert web.components.repos.face_template.get(face_id) is None


def test_delete_face_missing_and_wrong_person(web: WebTestApp, person: dict) -> None:
    person_id = person["id"]
    face_id = upload_face(web.client, person_id).json()["id"]
    other = create_person(
        web.client, person_no="P002", name="乙", headers={"Origin": ORIGIN}
    ).json()

    _assert_error(
        web.client.delete(f"/api/persons/missing/faces/{face_id}", headers={"Origin": ORIGIN}),
        status=404,
        code="not_found",
    )
    _assert_error(
        web.client.delete(
            f"/api/persons/{other['id']}/faces/{face_id}", headers={"Origin": ORIGIN}
        ),
        status=404,
        code="not_found",
    )
    _assert_error(
        web.client.delete(f"/api/persons/{person_id}/faces/missing", headers={"Origin": ORIGIN}),
        status=404,
        code="not_found",
    )
    # 跨人员删除失败不影响原模板
    assert web.components.repos.face_template.get(face_id) is not None
    assert web.components.media.exists(f"faces/{person_id}/{face_id}.jpg")


def test_delete_face_media_delete_failure_is_ignored(
    web: WebTestApp, person: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    person_id = person["id"]
    face_id = upload_face(web.client, person_id).json()["id"]
    rel_path = f"faces/{person_id}/{face_id}.jpg"
    from face_access.application.ports import MediaStoreError

    def broken_delete(path: str) -> bool:
        raise MediaStoreError("磁盘错误")

    monkeypatch.setattr(web.components.media, "delete", broken_delete)
    resp = web.client.delete(
        f"/api/persons/{person_id}/faces/{face_id}", headers={"Origin": ORIGIN}
    )
    assert resp.status_code == 204
    assert web.components.repos.face_template.get(face_id) is None
    assert web.components.media.exists(rel_path)


def test_upload_reload_failure_returns_false_but_succeeds(web: WebTestApp, person: dict) -> None:
    web.inference.reload_result = RuntimeError("推理服务不可用")
    resp = upload_face(web.client, person["id"])
    assert resp.status_code == 201, resp.text
    assert resp.json()["gallery_reloaded"] is False
    assert web.components.repos.face_template.list_by_person(person["id"])


def test_face_extraction_custom_embedder_version_recorded(web: WebTestApp, person: dict) -> None:
    web.inference.extract_result = face_extraction(embedder_version="custom-9")
    resp = upload_face(web.client, person["id"])
    assert resp.status_code == 201, resp.text
    assert resp.json()["embedder_version"] == "custom-9"
    # 当前健康检查报告的版本为 1.0 → 模板不可用
    listed = web.client.get(f"/api/persons/{person['id']}/faces").json()
    assert listed["items"][0]["is_usable"] is False
