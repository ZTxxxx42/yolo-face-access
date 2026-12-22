"""本地媒体文件存储（实现 ``application.ports.MediaStore``）。

设计要点（DESIGN 9.5 / 4.3）：
- 所有对外路径均为**相对媒体根目录的 POSIX 风格路径**（``snapshots/2026/01/02/x.jpg``）；
- 路径校验拒绝绝对路径、盘符、反斜杠、``.``/``..``、含 ``:`` 或 NUL 的路径，并在
  ``resolve()`` 后再次确认仍位于根目录内，防止符号链接逃逸；
- 写入使用“同目录临时文件 + fsync + ``os.replace``”的原子替换，避免读到半截文件；
- ``list_files`` 返回文件相对路径、大小与 UTC naive mtime，供孤儿文件清理使用。
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from face_access.application.ports import InvalidPathError, MediaFileInfo, MediaStoreError

_FORBIDDEN_CHARS = (":", "\x00")


def _mtime_utc_naive(timestamp: float) -> datetime:
    return datetime.fromtimestamp(timestamp, tz=UTC).replace(tzinfo=None)


class LocalMediaStore:
    """基于本地目录的媒体存储。``root`` 为媒体根目录（构造时自动创建）。"""

    def __init__(self, root: Path | str) -> None:
        self.root: Path = Path(root).expanduser().resolve()
        try:
            self.root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:  # pragma: no cover - 环境错误防御
            raise MediaStoreError(f"无法创建媒体根目录 {self.root}: {exc}") from exc

    # ------------------------------------------------------------------
    # 路径校验
    # ------------------------------------------------------------------
    def _split_rel_path(self, rel_path: str) -> list[str]:
        if not isinstance(rel_path, str) or not rel_path:
            raise InvalidPathError("媒体路径不能为空")
        if any(ch in rel_path for ch in _FORBIDDEN_CHARS):
            raise InvalidPathError(f"媒体路径包含非法字符: {rel_path!r}")
        if "\\" in rel_path:
            raise InvalidPathError(f"媒体路径必须使用 POSIX 分隔符 '/': {rel_path!r}")
        if rel_path.startswith("/") or rel_path.endswith("/"):
            raise InvalidPathError(f"媒体路径必须是相对路径: {rel_path!r}")
        parts = rel_path.split("/")
        for part in parts:
            if part in ("", ".", ".."):
                raise InvalidPathError(f"媒体路径包含非法片段: {rel_path!r}")
        return parts

    def _resolve_file(self, rel_path: str) -> Path:
        parts = self._split_rel_path(rel_path)
        candidate = (self.root.joinpath(*parts)).resolve()
        if not candidate.is_relative_to(self.root) or candidate == self.root:
            raise InvalidPathError(f"媒体路径越界: {rel_path!r}")
        return candidate

    def _validate_prefix(self, prefix: str) -> str:
        if prefix == "":
            return ""
        parts = self._split_rel_path(prefix.rstrip("/"))
        # 前缀本身也必须在根目录内（防止通过符号链接指向外部目录）
        candidate = (self.root.joinpath(*parts)).resolve()
        if not candidate.is_relative_to(self.root) or candidate == self.root:
            raise InvalidPathError(f"媒体路径前缀越界: {prefix!r}")
        return "/".join(parts) + "/"

    # ------------------------------------------------------------------
    # 写 / 读
    # ------------------------------------------------------------------
    def write_bytes(self, rel_path: str, data: bytes) -> None:
        target = self._resolve_file(rel_path)
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise MediaStoreError("写入内容必须是 bytes")
        parent = target.parent
        tmp_path: str | None = None
        try:
            parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=parent)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(bytes(data))
                    handle.flush()
                    os.fsync(handle.fileno())
            except BaseException:
                # 确保异常时关闭 fd（若 fdopen 失败）
                with contextlib.suppress(OSError):
                    os.close(fd)
                raise
            os.replace(tmp_path, target)
            tmp_path = None
        except OSError as exc:
            raise MediaStoreError(f"写入媒体文件失败 {rel_path!r}: {exc}") from exc
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)

    def read_bytes(self, rel_path: str) -> bytes:
        target = self._resolve_file(rel_path)
        try:
            with open(target, "rb") as handle:
                return handle.read()
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise MediaStoreError(f"读取媒体文件失败 {rel_path!r}: {exc}") from exc

    def exists(self, rel_path: str) -> bool:
        target = self._resolve_file(rel_path)
        return target.is_file()

    def delete(self, rel_path: str) -> bool:
        target = self._resolve_file(rel_path)
        try:
            if target.is_dir():
                raise MediaStoreError(f"目标不是普通文件，拒绝删除: {rel_path!r}")
            target.unlink()
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise MediaStoreError(f"删除媒体文件失败 {rel_path!r}: {exc}") from exc

    # ------------------------------------------------------------------
    # 元数据 / 列举
    # ------------------------------------------------------------------
    def stat(self, rel_path: str) -> MediaFileInfo | None:
        target = self._resolve_file(rel_path)
        try:
            st = target.stat()
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise MediaStoreError(f"读取媒体文件元数据失败 {rel_path!r}: {exc}") from exc
        if not target.is_file():
            return None
        return MediaFileInfo(
            rel_path=rel_path,
            size=int(st.st_size),
            mtime=_mtime_utc_naive(st.st_mtime),
        )

    def stat_mtime(self, rel_path: str) -> datetime | None:
        info = self.stat(rel_path)
        return info.mtime if info is not None else None

    def list_files(self, prefix: str = "") -> list[MediaFileInfo]:
        """递归列出根目录下普通文件；``prefix`` 可按目录前缀过滤（如 ``snapshots/``）。

        不跟随符号链接，且跳过解析后逃逸出根目录的条目。
        """
        normalized_prefix = self._validate_prefix(prefix)
        results: list[MediaFileInfo] = []
        if not self.root.exists():
            return results
        for current_dir, dirnames, filenames in os.walk(self.root, followlinks=False):
            # 跳过指向目录的符号链接，避免遍历到根目录之外
            current_path = Path(current_dir)
            dirnames[:] = sorted(
                name
                for name in dirnames
                if not (current_path / name).is_symlink()
            )
            for filename in sorted(filenames):
                full_path = current_path / filename
                try:
                    if full_path.is_symlink():
                        resolved = full_path.resolve()
                        if not resolved.is_relative_to(self.root):
                            continue
                    st = full_path.stat()
                except OSError:
                    continue
                if not full_path.is_file():
                    continue
                rel_path = full_path.relative_to(self.root).as_posix()
                if normalized_prefix and not rel_path.startswith(normalized_prefix):
                    continue
                results.append(
                    MediaFileInfo(
                        rel_path=rel_path,
                        size=int(st.st_size),
                        mtime=_mtime_utc_naive(st.st_mtime),
                    )
                )
        results.sort(key=lambda item: item.rel_path)
        return results


__all__ = ["LocalMediaStore"]
