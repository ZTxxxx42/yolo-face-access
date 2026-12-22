"""本地媒体存储测试（路径安全、原子写、CRUD、列表）。"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from face_access.application.ports import (
    InvalidPathError,
    MediaFileInfo,
    MediaStore,
    MediaStoreError,
)
from face_access.infrastructure.media.local_store import LocalMediaStore


def test_implements_media_store_protocol(media_store: LocalMediaStore) -> None:
    assert isinstance(media_store, MediaStore)


def test_root_created_and_resolved(tmp_path: Path) -> None:
    root = tmp_path / "not" / "yet" / "media"
    store = LocalMediaStore(root)
    assert root.is_dir()
    assert store.root == root.resolve()
    assert store.root.is_absolute()


def test_write_read_overwrite_and_parent_dirs(media_store: LocalMediaStore) -> None:
    rel = "snapshots/2026/01/02/e1.jpg"
    media_store.write_bytes(rel, b"hello")
    assert (media_store.root / rel).read_bytes() == b"hello"
    assert media_store.read_bytes(rel) == b"hello"

    media_store.write_bytes(rel, b"replaced")
    assert media_store.read_bytes(rel) == b"replaced"
    assert media_store.exists(rel) is True
    # 不残留临时文件
    assert [p.as_posix() for p in (media_store.root / "snapshots").rglob("*") if p.is_file()] == [
        (media_store.root / rel).as_posix()
    ]


def test_write_is_atomic_on_replace_failure(
    media_store: LocalMediaStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    rel = "faces/keep.jpg"
    media_store.write_bytes(rel, b"original")

    def boom(_src: object, _dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(MediaStoreError, match="disk full"):
        media_store.write_bytes(rel, b"new-content")

    assert media_store.read_bytes(rel) == b"original"
    files = [p.name for p in (media_store.root / "faces").iterdir()]
    assert files == ["keep.jpg"]


def test_read_missing_raises_file_not_found(media_store: LocalMediaStore) -> None:
    with pytest.raises(FileNotFoundError):
        media_store.read_bytes("missing/file.jpg")
    assert media_store.exists("missing/file.jpg") is False
    assert media_store.stat("missing/file.jpg") is None
    assert media_store.stat_mtime("missing/file.jpg") is None


def test_exists_and_delete(media_store: LocalMediaStore) -> None:
    rel = "faces/a.jpg"
    media_store.write_bytes(rel, b"1234")
    assert media_store.exists(rel) is True
    (media_store.root / "faces").mkdir(exist_ok=True)
    assert media_store.exists("faces") is False

    assert media_store.delete(rel) is True
    assert media_store.exists(rel) is False
    assert media_store.delete(rel) is False  # 幂等


def test_delete_directory_rejected(media_store: LocalMediaStore) -> None:
    media_store.write_bytes("snapshots/a.jpg", b"x")
    with pytest.raises(MediaStoreError):
        media_store.delete("snapshots")
    assert media_store.exists("snapshots/a.jpg") is True


def test_stat_and_mtime(media_store: LocalMediaStore) -> None:
    rel = "faces/stat.jpg"
    before = datetime.now(UTC).replace(tzinfo=None) - timedelta(seconds=2)
    media_store.write_bytes(rel, b"12345")
    after = datetime.now(UTC).replace(tzinfo=None) + timedelta(seconds=2)

    info = media_store.stat(rel)
    assert isinstance(info, MediaFileInfo)
    assert info.rel_path == rel
    assert info.size == 5
    assert info.mtime.tzinfo is None
    assert before <= info.mtime <= after
    assert media_store.stat_mtime(rel) == info.mtime


def test_list_files_recursive_sorted_and_prefix(media_store: LocalMediaStore) -> None:
    media_store.write_bytes("snapshots/2026/01/b.jpg", b"bb")
    media_store.write_bytes("snapshots/2026/01/a.jpg", b"a")
    media_store.write_bytes("snapshots/2025/12/c.jpg", b"ccc")
    media_store.write_bytes("faces/f1.jpg", b"ffff")

    all_files = media_store.list_files()
    assert [f.rel_path for f in all_files] == [
        "faces/f1.jpg",
        "snapshots/2025/12/c.jpg",
        "snapshots/2026/01/a.jpg",
        "snapshots/2026/01/b.jpg",
    ]
    assert all_files[0].size == 4
    assert all(isinstance(f, MediaFileInfo) for f in all_files)
    assert all(f.mtime.tzinfo is None for f in all_files)

    assert [f.rel_path for f in media_store.list_files("snapshots/2026/")] == [
        "snapshots/2026/01/a.jpg",
        "snapshots/2026/01/b.jpg",
    ]
    assert [f.rel_path for f in media_store.list_files("snapshots/2025/12/")] == [
        "snapshots/2025/12/c.jpg"
    ]
    assert [f.rel_path for f in media_store.list_files("snapshots/2025")] == [
        "snapshots/2025/12/c.jpg"
    ]
    assert media_store.list_files("no-such-prefix/") == []


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "/etc/passwd",
        "C:/Windows/win.ini",
        "c:relative.txt",
        "a\\b.jpg",
        "..",
        ".",
        "../outside.jpg",
        "faces/../../outside.jpg",
        "faces/./a.jpg",
        "faces//a.jpg",
        "faces/",
        "faces:stream",
        "faces/a\x00.jpg",
    ],
)
def test_illegal_paths_rejected(media_store: LocalMediaStore, bad_path: str) -> None:
    with pytest.raises(InvalidPathError):
        media_store.write_bytes(bad_path, b"x")
    with pytest.raises(InvalidPathError):
        media_store.read_bytes(bad_path)
    with pytest.raises(InvalidPathError):
        media_store.exists(bad_path)
    with pytest.raises(InvalidPathError):
        media_store.delete(bad_path)
    with pytest.raises(InvalidPathError):
        media_store.stat(bad_path)
    # 越界尝试不得在根目录之外产生文件
    assert not (media_store.root.parent / "outside.jpg").exists()


def test_prefix_validation(media_store: LocalMediaStore) -> None:
    with pytest.raises(InvalidPathError):
        media_store.list_files("../outside")
    with pytest.raises(InvalidPathError):
        media_store.list_files("/abs")


def _try_symlink(link: Path, target: Path) -> bool:
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
        return True
    except (OSError, NotImplementedError):
        return False


def test_symlink_escape_rejected(media_store: LocalMediaStore, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_bytes(b"secret")
    link_dir = media_store.root / "linkdir"
    if not _try_symlink(link_dir, outside):
        pytest.skip("当前环境不允许创建符号链接")
    with pytest.raises(InvalidPathError):
        media_store.read_bytes("linkdir/secret.txt")
    with pytest.raises(InvalidPathError):
        media_store.write_bytes("linkdir/new.txt", b"x")
    with pytest.raises(InvalidPathError):
        media_store.exists("linkdir/secret.txt")
    assert not (outside / "new.txt").exists()
    # 列表不跟随符号链接逃逸
    assert media_store.list_files() == []


def test_symlink_file_escape_rejected(media_store: LocalMediaStore, tmp_path: Path) -> None:
    secret = tmp_path / "secret2.txt"
    secret.write_bytes(b"secret2")
    link = media_store.root / "escape.txt"
    if not _try_symlink(link, secret):
        pytest.skip("当前环境不允许创建符号链接")
    with pytest.raises(InvalidPathError):
        media_store.read_bytes("escape.txt")
    assert media_store.list_files() == []
