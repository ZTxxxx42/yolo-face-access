"""手写 multipart/form-data 解析器单元测试。"""

from __future__ import annotations

import pytest

from face_access.web.multipart import (
    MAX_MULTIPART_PARTS,
    MultipartParseError,
    parse_content_type,
    parse_multipart,
)

BOUNDARY = "X-TEST-BOUNDARY"


def _body(*parts: tuple[str, bytes]) -> bytes:
    chunks: list[bytes] = []
    for headers, data in parts:
        chunks.append(f"--{BOUNDARY}\r\n{headers}\r\n\r\n".encode() + data + b"\r\n")
    chunks.append(f"--{BOUNDARY}--\r\n".encode())
    return b"".join(chunks)


def _ct(boundary: str = BOUNDARY) -> str:
    return f"multipart/form-data; boundary={boundary}"


def test_parse_content_type_variants() -> None:
    assert parse_content_type(None) == ("", {})
    assert parse_content_type("") == ("", {})
    assert parse_content_type("Application/JSON; Charset=UTF-8") == (
        "application/json",
        {"charset": "UTF-8"},
    )
    assert parse_content_type('multipart/form-data; boundary="abc;def"') == (
        "multipart/form-data",
        {"boundary": "abc;def"},
    )
    assert parse_content_type("text/plain; foo; bar=baz") == ("text/plain", {"bar": "baz"})


def test_parse_single_file_part() -> None:
    body = _body(
        (
            'Content-Disposition: form-data; name="file"; filename="face.jpg"\r\n'
            "Content-Type: image/jpeg",
            b"\xff\xd8\xffhello",
        )
    )
    form = parse_multipart(_ct(), body)
    assert len(form.parts) == 1
    part = form.get("file")
    assert part is not None
    assert part.name == "file"
    assert part.filename == "face.jpg"
    assert part.content_type == "image/jpeg"
    assert part.data == b"\xff\xd8\xffhello"
    assert form.get("missing") is None
    assert form.get_all("file") == (part,)


def test_parse_multiple_parts_and_filename_star() -> None:
    body = _body(
        (
            "Content-Disposition: form-data; name=\"file\"; filename=\"a.jpg\"; "
            "filename*=UTF-8''%E4%BA%BA%E8%84%B8.jpg",
            b"one",
        ),
        ('Content-Disposition: form-data; name="note"', "备注".encode()),
        ('Content-Disposition: form-data; name="extra"', b"two"),
    )
    form = parse_multipart(_ct(), body)
    assert [p.name for p in form.parts] == ["file", "note", "extra"]
    first = form.get("file")
    assert first is not None
    assert first.filename == "人脸.jpg"
    assert first.content_type is None
    note = form.get("note")
    assert note is not None
    assert note.filename is None
    assert note.data == "备注".encode()
    assert form.get_all("extra") == (form.parts[2],)


def test_parse_part_without_name_or_content_disposition() -> None:
    body = _body(("Content-Type: text/plain", b"data"))
    form = parse_multipart(_ct(), body)
    part = form.parts[0]
    assert part.name is None
    assert part.filename is None
    assert part.content_type == "text/plain"
    assert part.data == b"data"


def test_parse_empty_parts_body_with_only_closing_boundary() -> None:
    form = parse_multipart(_ct(), f"--{BOUNDARY}--\r\n".encode())
    assert form.parts == ()


@pytest.mark.parametrize(
    ("content_type", "body", "message"),
    [
        (None, b"x", "Content-Type 不是 multipart/form-data"),
        ("application/json", b"x", "Content-Type 不是 multipart/form-data"),
        ("multipart/form-data", b"x", "multipart/form-data 缺少 boundary 参数"),
        (f"multipart/form-data; boundary={'a' * 201}", b"x", "multipart boundary 过长"),
        (_ct(), b"", "multipart 请求体为空"),
        (_ct(), b"no delimiter here", "multipart 请求体缺少 boundary 分隔符"),
        (_ct(), f"--{BOUNDARY}Content-Disposition: form-data; name=\"f\"\r\n\r\nx\r\n".encode(),
         "multipart 部分缺少起始换行"),
        (_ct(), f"--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"f\"\r\n\r\nx".encode(),
         "multipart 部分缺少结束换行"),
        (_ct(), f"--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"f\"\r\n".encode(),
         "multipart 部分缺少头部与内容分隔"),
        (_ct(), f"--{BOUNDARY}\r\nbad header line\r\n\r\nx\r\n".encode(),
         "multipart 部分头部格式非法"),
    ],
)
def test_parse_multipart_errors(content_type: str | None, body: bytes, message: str) -> None:
    with pytest.raises(MultipartParseError) as exc_info:
        parse_multipart(content_type, body)
    assert str(exc_info.value) == message
    assert isinstance(exc_info.value, ValueError)


def test_parse_multipart_rejects_too_many_parts() -> None:
    parts = tuple(
        (f'Content-Disposition: form-data; name="f{i}"', str(i).encode())
        for i in range(MAX_MULTIPART_PARTS + 1)
    )
    with pytest.raises(MultipartParseError, match="multipart 部分数量超过上限"):
        parse_multipart(_ct(), _body(*parts))


def test_parse_multipart_accepts_max_parts() -> None:
    parts = tuple(
        (f'Content-Disposition: form-data; name="f{i}"', str(i).encode())
        for i in range(MAX_MULTIPART_PARTS)
    )
    form = parse_multipart(_ct(), _body(*parts))
    assert len(form.parts) == MAX_MULTIPART_PARTS
