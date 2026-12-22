"""推理服务运行期状态组件（与 HTTP 层解耦，便于单测）。

- :class:`CameraMonitor`：线程安全记录摄像头状态、最近帧时间、估算帧率、
  重连次数与停滞秒数（供 ``/internal/health`` 上报）；
- :class:`PipelineMetricsTracker`：维护流水线滑动平均耗时与节流丢弃帧数
  （``FramePipeline`` 只提供累计计数，耗时分项平均由流水线线程记录）；
- :func:`build_models_health`：由 ``LoadedModels`` 生成健康检查的 ``models`` 节点。
"""

from __future__ import annotations

import shutil
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

#: 媒体目录磁盘剩余空间告警阈值（DESIGN 9.2：500 MB）
DISK_WARNING_THRESHOLD_BYTES = 500 * 1024 * 1024

#: 摄像头状态合法取值（DESIGN 6.3）
CAMERA_STATES = frozenset({"connecting", "streaming", "reconnecting", "idle"})

#: 滑动平均窗口长度（帧）
_DURATION_WINDOW = 30
#: fps 估算时间窗（秒）
_FPS_WINDOW_SECONDS = 5.0


def default_disk_free(path: Path) -> int:
    """返回媒体目录所在磁盘剩余字节数。"""
    return int(shutil.disk_usage(path).free)


@dataclass(frozen=True, slots=True)
class CameraSnapshot:
    """健康检查 ``camera`` 节点的不可变快照。"""

    state: str
    source_type: str
    last_frame_at: datetime | None
    fps_est: float
    reconnects_total: int
    stall_seconds: float
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "source_type": self.source_type,
            "last_frame_at": self.last_frame_at.isoformat() if self.last_frame_at else None,
            "fps_est": self.fps_est,
            "reconnects_total": self.reconnects_total,
            "stall_seconds": self.stall_seconds,
        }


class CameraMonitor:
    """线程安全摄像头状态监控器（采集线程写，健康接口读）。"""

    def __init__(
        self,
        *,
        source_type: str,
        monotonic: Callable[[], float] = time.monotonic,
        initial_state: str = "connecting",
        fps_window_seconds: float = _FPS_WINDOW_SECONDS,
    ) -> None:
        if initial_state not in CAMERA_STATES:
            raise ValueError(f"非法的摄像头初始状态：{initial_state!r}")
        self._lock = threading.Lock()
        self._source_type = source_type
        self._monotonic = monotonic
        self._fps_window_seconds = float(fps_window_seconds)
        self._state = initial_state
        self._last_frame_at: datetime | None = None
        self._last_frame_mono: float | None = None
        self._frame_monos: deque[float] = deque()
        self._reconnects = 0
        self._source_reconnects = 0
        self._last_error: str | None = None

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def set_state(self, state: str) -> None:
        """更新状态（只接受 DESIGN 6.3 的合法取值）。"""
        if state not in CAMERA_STATES:
            return
        with self._lock:
            self._state = state
            if state == "streaming":
                self._last_error = None

    def record_frame(self, captured_at: datetime) -> None:
        """记录成功读取到一帧：状态置 streaming 并刷新时间/fps 窗口。"""
        now = self._monotonic()
        with self._lock:
            self._state = "streaming"
            self._last_frame_at = captured_at
            self._last_frame_mono = now
            self._last_error = None
            self._frame_monos.append(now)
            cutoff = now - self._fps_window_seconds
            while self._frame_monos and self._frame_monos[0] < cutoff:
                self._frame_monos.popleft()

    def record_error(self, message: str) -> None:
        """记录一次采集失败：状态置 reconnecting 并累计重连次数。"""
        with self._lock:
            self._state = "reconnecting"
            self._reconnects += 1
            self._last_error = message

    def sync_source(self, *, state: str | None, reconnect_count: int | None = None) -> None:
        """同步可重连帧源（RTSP/USB）的内部状态与累计重连次数。"""
        with self._lock:
            if state in CAMERA_STATES and state != "streaming":
                self._state = state
            if reconnect_count is not None and reconnect_count > self._source_reconnects:
                self._source_reconnects = int(reconnect_count)

    def snapshot(self) -> CameraSnapshot:
        now = self._monotonic()
        with self._lock:
            stall = 0.0
            if self._last_frame_mono is not None:
                stall = max(0.0, now - self._last_frame_mono)
            fps_est = 0.0
            if len(self._frame_monos) >= 2:
                span = self._frame_monos[-1] - self._frame_monos[0]
                if span > 0:
                    fps_est = (len(self._frame_monos) - 1) / span
            return CameraSnapshot(
                state=self._state,
                source_type=self._source_type,
                last_frame_at=self._last_frame_at,
                fps_est=round(fps_est, 2),
                reconnects_total=max(self._reconnects, self._source_reconnects),
                stall_seconds=round(stall, 3),
                last_error=self._last_error,
            )


@dataclass(frozen=True, slots=True)
class PipelineMetricsSnapshot:
    """流水线耗时与节流丢帧快照。"""

    avg_detect_ms: float
    avg_embed_ms: float
    avg_frame_ms: float
    backlog_dropped: int


class PipelineMetricsTracker:
    """记录流水线线程处理的耗时滑动平均与节流丢弃帧数。"""

    def __init__(self, *, window: int = _DURATION_WINDOW) -> None:
        if window < 1:
            raise ValueError("window 必须为正整数")
        self._lock = threading.Lock()
        self._detect_ms: deque[float] = deque(maxlen=window)
        self._embed_ms: deque[float] = deque(maxlen=window)
        self._frame_ms: deque[float] = deque(maxlen=window)
        self._backlog_dropped = 0

    def record_result(self, result: Any) -> None:
        """记录一次 ``FrameResult``；仅统计真正处理过的帧。"""
        if not bool(getattr(result, "processed", True)):
            return
        detect_ms = float(getattr(result, "detect_ms", 0.0) or 0.0)
        # FrameResult 只暴露识别阶段总耗时 recognize_ms（质量+对齐+特征+匹配）
        recognize_ms = float(getattr(result, "recognize_ms", 0.0) or 0.0)
        total_ms = float(getattr(result, "total_ms", 0.0) or 0.0)
        with self._lock:
            self._detect_ms.append(detect_ms)
            self._embed_ms.append(recognize_ms)
            self._frame_ms.append(total_ms)

    def record_backlog_dropped(self, count: int = 1) -> None:
        if count <= 0:
            return
        with self._lock:
            self._backlog_dropped += int(count)

    def snapshot(self) -> PipelineMetricsSnapshot:
        with self._lock:
            detect = sum(self._detect_ms) / len(self._detect_ms) if self._detect_ms else 0.0
            embed = sum(self._embed_ms) / len(self._embed_ms) if self._embed_ms else 0.0
            frame = sum(self._frame_ms) / len(self._frame_ms) if self._frame_ms else 0.0
            return PipelineMetricsSnapshot(
                avg_detect_ms=round(detect, 3),
                avg_embed_ms=round(embed, 3),
                avg_frame_ms=round(frame, 3),
                backlog_dropped=self._backlog_dropped,
            )


def _safe_int(value: Any, default: int = 0) -> int:
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else default


def _input_size(model: Any, manifest: Any) -> int:
    direct = getattr(model, "input_size", None)
    if isinstance(direct, int) and not isinstance(direct, bool) and direct > 0:
        return direct
    spec = getattr(manifest, "input", None)
    shape = getattr(spec, "shape", None)
    if isinstance(shape, (tuple, list)) and shape:
        tail = shape[-1]
        if isinstance(tail, int) and not isinstance(tail, bool) and tail > 0:
            return tail
    return 0


def _providers(model: Any) -> list[str]:
    raw = getattr(model, "providers", None)
    if raw is None:
        return []
    try:
        return [str(item) for item in raw]
    except TypeError:
        return []


def _sha_prefix(manifest: Any) -> str:
    sha = getattr(manifest, "sha256", None)
    return sha[:12] if isinstance(sha, str) else ""


def build_models_health(models: Any) -> dict[str, Any]:
    """由 ``LoadedModels``（或其替身）构造健康检查所需 ``models`` 字典。"""
    manifest = getattr(models, "manifest", None)
    detector = getattr(models, "detector", None)
    embedder = getattr(models, "embedder", None)
    det_manifest = getattr(manifest, "detector", None)
    emb_manifest = getattr(manifest, "embedder", None)

    det_id = getattr(det_manifest, "id", None) or getattr(detector, "id", None) or "unknown"
    det_sha = _sha_prefix(det_manifest)

    emb_id = getattr(emb_manifest, "id", None) or getattr(embedder, "id", None) or "unknown"
    emb_sha = _sha_prefix(emb_manifest)
    emb_version = getattr(embedder, "version", None) or getattr(
        manifest, "embedder_version", None
    )
    if not isinstance(emb_version, str) or not emb_version:
        emb_version = f"{emb_id}:{emb_sha}" if emb_sha else str(emb_id)
    emb_dim = getattr(embedder, "dim", None)
    if not (isinstance(emb_dim, int) and not isinstance(emb_dim, bool) and emb_dim > 0):
        emb_dim = _safe_int(getattr(getattr(emb_manifest, "output", None), "embedding_dim", 0))

    return {
        "detector": {
            "id": str(det_id),
            "sha256_prefix": det_sha,
            "input_size": _input_size(detector, det_manifest),
            "providers": _providers(detector),
        },
        "embedder": {
            "id": str(emb_id),
            "sha256_prefix": emb_sha,
            "version": str(emb_version),
            "input_size": _input_size(embedder, emb_manifest),
            "dim": int(emb_dim),
            "providers": _providers(embedder),
        },
    }


__all__ = [
    "CAMERA_STATES",
    "DISK_WARNING_THRESHOLD_BYTES",
    "CameraMonitor",
    "CameraSnapshot",
    "PipelineMetricsSnapshot",
    "PipelineMetricsTracker",
    "build_models_health",
    "default_disk_free",
]
