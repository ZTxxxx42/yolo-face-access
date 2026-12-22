"""M3 推理引擎测试共用的测试替身与构造工具。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from face_access.application.ports import (
    AccessEventCreate,
    AccessEventRecord,
    FaceDetection,
    GalleryStateRecord,
    GalleryTemplateRecord,
    MediaFileInfo,
    MediaStoreError,
    RepositoryError,
    ScheduleData,
)
from face_access.inference.gallery import GallerySnapshot
from face_access.inference.pipeline import FramePipeline, PipelineSettings
from face_access.infrastructure.db.embedding import encode_embedding
from face_access.infrastructure.tracking import ByteTracker, ByteTrackParams
from face_access.infrastructure.vision import (
    FakeFaceDetector,
    FakeFaceEmbedder,
    FivePointFaceAligner,
    NoopAccessActuator,
    NoopLivenessChecker,
)

#: 默认测试时刻（UTC）
DEFAULT_NOW = datetime(2026, 1, 15, 4, 0, 0, tzinfo=UTC)
#: FakeFaceEmbedder 默认版本号
EMBEDDER_VERSION = "fake-embedder:000000000000"
#: 测试底库特征维度
DIM = 4

VEC_A = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
VEC_B = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
VEC_STRANGER = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
VEC_MID = np.array([0.7, 0.7, 0.0, 0.0], dtype=np.float32)


class FakeClock:
    """可手动推进的时钟。"""

    def __init__(self, current: datetime = DEFAULT_NOW) -> None:
        self.current = current

    def now(self) -> datetime:
        return self.current

    def advance(self, seconds: float) -> datetime:
        self.current = self.current + timedelta(seconds=seconds)
        return self.current

    def set(self, value: datetime) -> None:
        self.current = value


class FakeEventRepository:
    """内存事件仓储；支持注入写失败。"""

    def __init__(self, *, clock: FakeClock | None = None) -> None:
        self.clock = clock or FakeClock()
        self.inserted: list[AccessEventCreate] = []
        self.records: list[AccessEventRecord] = []
        self.fail_remaining = 0
        self.fail_message = "事件写入失败"
        self.fail_exceptions: list[BaseException] = []

    def insert(self, event: AccessEventCreate) -> AccessEventRecord:
        if self.fail_exceptions:
            raise self.fail_exceptions.pop(0)
        if self.fail_remaining > 0:
            self.fail_remaining -= 1
            raise RepositoryError(self.fail_message)
        created_at = event.created_at if event.created_at is not None else self.clock.now()
        record = AccessEventRecord(
            id=event.id,
            occurred_at=event.occurred_at,
            person_id=event.person_id,
            person_no_snapshot=event.person_no_snapshot,
            person_name_snapshot=event.person_name_snapshot,
            decision=event.decision,
            decision_reason=event.decision_reason,
            similarity=event.similarity,
            threshold_snapshot=event.threshold_snapshot,
            face_count=event.face_count,
            track_id=event.track_id,
            landmarks=event.landmarks,
            snapshot_path=event.snapshot_path,
            snapshot_status=event.snapshot_status,
            created_at=created_at,
        )
        self.inserted.append(event)
        self.records.append(record)
        return record

    def get(self, event_id: str) -> AccessEventRecord | None:
        for record in self.records:
            if record.id == event_id:
                return record
        return None


class FakeMediaStore:
    """内存 media 存储；支持注入写失败。"""

    def __init__(self) -> None:
        self.root = Path("fake-media-root")
        self.files: dict[str, bytes] = {}
        self.writes: list[tuple[str, bytes]] = []
        self.fail_writes_remaining = 0
        self.fail_message = "磁盘写入失败"

    def write_bytes(self, rel_path: str, data: bytes) -> None:
        if self.fail_writes_remaining > 0:
            self.fail_writes_remaining -= 1
            raise MediaStoreError(self.fail_message)
        self.files[rel_path] = bytes(data)
        self.writes.append((rel_path, bytes(data)))

    def read_bytes(self, rel_path: str) -> bytes:
        if rel_path not in self.files:
            raise MediaStoreError(f"文件不存在：{rel_path}")
        return self.files[rel_path]

    def exists(self, rel_path: str) -> bool:
        return rel_path in self.files

    def delete(self, rel_path: str) -> bool:
        return self.files.pop(rel_path, None) is not None

    def stat(self, rel_path: str) -> MediaFileInfo | None:
        data = self.files.get(rel_path)
        if data is None:
            return None
        return MediaFileInfo(rel_path=rel_path, size=len(data), mtime=DEFAULT_NOW)

    def stat_mtime(self, rel_path: str) -> datetime | None:
        return DEFAULT_NOW if rel_path in self.files else None

    def list_files(self, prefix: str = "") -> list[MediaFileInfo]:
        return [
            MediaFileInfo(rel_path=path, size=len(data), mtime=DEFAULT_NOW)
            for path, data in self.files.items()
            if path.startswith(prefix)
        ]


class FakeGalleryStateRepository:
    """内存底库状态仓储。"""

    def __init__(self, version: int = 0, *, clock: FakeClock | None = None) -> None:
        self.version = version
        self.clock = clock or FakeClock()
        self.updated_at = self.clock.now()
        self.get_version_error: BaseException | None = None
        self.version_calls = 0

    def get_version(self) -> int:
        self.version_calls += 1
        if self.get_version_error is not None:
            raise self.get_version_error
        return self.version

    def get_state(self) -> GalleryStateRecord:
        return GalleryStateRecord(version=self.version, updated_at=self.updated_at)

    def bump(self, now: datetime) -> int:
        self.version += 1
        self.updated_at = now
        return self.version


class FakeTemplateRepository:
    """内存人脸模板仓储，只实现底库构建需要的 ``list_all_usable``。"""

    def __init__(self, records: Sequence[GalleryTemplateRecord] = ()) -> None:
        self.records: list[GalleryTemplateRecord] = list(records)
        self.error: BaseException | None = None
        self.calls = 0

    def list_all_usable(self) -> list[GalleryTemplateRecord]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return list(self.records)


class FakeActuator:
    """记录器执行器；支持注入异常。"""

    def __init__(self, *, fail: bool = False, fail_message: str = "执行器故障") -> None:
        self.actuator_type = "noop"
        self.events: list[AccessEventRecord] = []
        self.fail = fail
        self.fail_message = fail_message
        self.calls = 0

    def trigger(self, event: AccessEventRecord) -> None:
        self.calls += 1
        if self.fail:
            raise RuntimeError(self.fail_message)
        self.events.append(event)


class FakePreviewPublisher:
    """记录预览帧发布；支持注入异常。"""

    def __init__(self, *, fail: bool = False) -> None:
        self.published: list[tuple[bytes, datetime | None]] = []
        self.fail = fail
        self.calls = 0

    def publish_annotated(self, jpeg: bytes, captured_at: datetime | None = None) -> int:
        self.calls += 1
        if self.fail:
            raise RuntimeError("预览发布失败")
        self.published.append((jpeg, captured_at))
        return len(self.published) - 1


class StaticGalleryProvider:
    """固定返回某个快照的 GalleryProvider 替身。"""

    def __init__(self, snapshot: GallerySnapshot, *, stale: bool = False) -> None:
        self.snapshot = snapshot
        self.stale = stale

    def current(self) -> GallerySnapshot:
        return self.snapshot


def sequential_id_factory(prefix: str = "evt") -> Callable[[], str]:
    counter = {"n": 0}

    def _next() -> str:
        counter["n"] += 1
        return f"{prefix}-{counter['n']}"

    return _next


def make_template_record(
    person_id: str,
    *,
    template_id: str | None = None,
    person_no: str | None = None,
    person_name: str | None = None,
    person_status: str = "active",
    vector: np.ndarray | Sequence[float] = VEC_A,
    raw_embedding: bytes | None = None,
    embedding_dim: int | None = None,
    embedder_version: str = EMBEDDER_VERSION,
    valid_from: Any = None,
    valid_until: Any = None,
    schedules: tuple[ScheduleData, ...] = (),
    image_path: str = "templates/x.jpg",
) -> GalleryTemplateRecord:
    """构造一条底库模板记录；可用 ``raw_embedding`` 注入损坏字节。"""
    arr = np.asarray(vector, dtype=np.float32)
    dim = arr.size if embedding_dim is None else embedding_dim
    if raw_embedding is None:
        try:
            encoded = encode_embedding(arr, dim=dim)
        except Exception:
            encoded = b"\x00\x00\x00\x00"
    else:
        encoded = raw_embedding
    return GalleryTemplateRecord(
        template_id=template_id or f"tpl-{person_id}-{id(vector)}",
        person_id=person_id,
        person_no=person_no or f"NO-{person_id}",
        person_name=person_name or f"Person-{person_id}",
        person_status=person_status,
        valid_from=valid_from,
        valid_until=valid_until,
        image_path=image_path,
        embedding=encoded,
        embedding_dim=dim,
        embedder_version=embedder_version,
        schedules=schedules,
    )


def make_gallery(
    records: Sequence[GalleryTemplateRecord] | None = None,
    *,
    version: int = 1,
    embedder_version: str = EMBEDDER_VERSION,
    embedding_dim: int = DIM,
    now: datetime = DEFAULT_NOW,
) -> GallerySnapshot:
    """构造底库快照；``records=None`` 时使用默认人员 Alice(p1)/Bob(p2)。"""
    if records is None:
        records = [
            make_template_record("p1", person_no="E001", person_name="Alice", vector=VEC_A),
            make_template_record("p2", person_no="E002", person_name="Bob", vector=VEC_B),
        ]
    return GallerySnapshot.build(
        records,
        version=version,
        embedder_version=embedder_version,
        embedding_dim=embedding_dim,
        now=now,
    )


def make_image(width: int = 640, height: int = 480, *, seed: int = 0) -> np.ndarray:
    """合成随机噪声 BGR 图像（Laplacian 方差高，可通过对齐后的清晰度检查）。"""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def make_landmarks(
    bbox: tuple[float, float, float, float] = (100.0, 100.0, 300.0, 300.0),
) -> tuple[tuple[float, float], ...]:
    """按 bbox 生成规范顺序（双眼、鼻、双嘴角）的 5 个关键点。"""
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    return (
        (x1 + 0.25 * w, y1 + 0.30 * h),
        (x1 + 0.75 * w, y1 + 0.30 * h),
        (x1 + 0.50 * w, y1 + 0.52 * h),
        (x1 + 0.35 * w, y1 + 0.75 * h),
        (x1 + 0.65 * w, y1 + 0.75 * h),
    )


def make_detection(
    bbox: tuple[float, float, float, float] = (100.0, 100.0, 300.0, 300.0),
    *,
    score: float = 0.9,
    landmarks: Any = "auto",
    source: str = "yolo",
) -> FaceDetection:
    """构造检测结果；``landmarks="auto"`` 时自动按 bbox 生成规范 5 点。"""
    lm = make_landmarks(bbox) if landmarks == "auto" else landmarks
    return FaceDetection(bbox=bbox, score=score, landmarks=lm, source=source)


def make_pipeline(
    *,
    detector: Any | None = None,
    embedder: Any | None = None,
    aligner: Any | None = None,
    tracker: Any | None = None,
    gallery: Any = None,
    events: FakeEventRepository | None = None,
    media: FakeMediaStore | None = None,
    actuator: Any | None = None,
    liveness: Any | None = None,
    clock: FakeClock | None = None,
    params: PipelineSettings | None = None,
    cooldown: Any | None = None,
    id_factory: Callable[[], str] | None = None,
    snapshot_renderer: Callable[..., bytes] | None = None,
    logger: Any | None = None,
    preview_publisher: Any | None = None,
    perf_counter: Callable[[], float] | None = None,
) -> FramePipeline:
    """按测试默认值组装 ``FramePipeline``（dim=4 底库、UTC、关闭周期统计日志）。"""
    clock = clock or FakeClock()
    params = params or PipelineSettings(
        local_tz=UTC,
        stats_log_interval_seconds=0.0,
        cooldown_seconds=5.0,
    )
    kwargs: dict[str, Any] = {}
    if perf_counter is not None:
        kwargs["perf_counter"] = perf_counter
    return FramePipeline(
        detector=detector if detector is not None else FakeFaceDetector(default=()),
        embedder=(
            embedder
            if embedder is not None
            else FakeFaceEmbedder(dim=DIM, default_vector=VEC_A)
        ),
        aligner=aligner if aligner is not None else FivePointFaceAligner(),
        tracker=tracker if tracker is not None else ByteTracker(ByteTrackParams()),
        gallery=gallery if gallery is not None else make_gallery(),
        events=events if events is not None else FakeEventRepository(clock=clock),
        media=media if media is not None else FakeMediaStore(),
        actuator=actuator if actuator is not None else NoopAccessActuator(),
        liveness=liveness if liveness is not None else NoopLivenessChecker(),
        clock=clock,
        params=params,
        cooldown=cooldown,
        id_factory=id_factory or sequential_id_factory(),
        snapshot_renderer=snapshot_renderer,
        logger=logger,
        preview_publisher=preview_publisher,
        **kwargs,
    )


__all__ = [
    "DEFAULT_NOW",
    "DIM",
    "EMBEDDER_VERSION",
    "FakeActuator",
    "FakeClock",
    "FakeEventRepository",
    "FakeGalleryStateRepository",
    "FakeMediaStore",
    "FakePreviewPublisher",
    "FakeTemplateRepository",
    "StaticGalleryProvider",
    "VEC_A",
    "VEC_B",
    "VEC_MID",
    "VEC_STRANGER",
    "make_detection",
    "make_gallery",
    "make_image",
    "make_landmarks",
    "make_pipeline",
    "make_template_record",
    "sequential_id_factory",
]
