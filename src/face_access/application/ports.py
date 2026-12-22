"""应用层端口（Protocol）与跨层数据传输对象（DTO）。

依赖约束（DESIGN 2.3）：本模块只使用 Python 标准库，不 import sqlalchemy / fastapi /
cv2 / onnxruntime / httpx / alembic 等框架与基础设施实现；本层可 import ``domain``，
但为并行开发稳定性，此处 DTO 只依赖内置类型。

时间约定：
- :class:`Clock` 的 ``now()`` 返回**带时区**的 UTC ``datetime``；
- 仓储入参中的 ``datetime`` 可为带时区或 naive（naive 按 UTC 解释），写入数据库前统一
  换算为 UTC naive；
- 仓储返回的记录中所有 ``datetime`` 均为 **UTC naive**（与 SQLite 存储一致）；
  调用方按 ``app.timezone`` 转本地展示；日期字段（``valid_from`` / ``valid_until``）为
  ``datetime.date``（本地自然日，不含时间）。
- 人员/模板/事件/底库相关时间参数 ``now`` 由调用方（经 ``Clock``）传入，仓储不读系统时钟。

错误约定：
- :class:`NotFoundError`：目标行不存在（含外键指向的人员不存在）；
- :class:`ConflictError`：唯一约束冲突（如 ``person_no`` 重复）；
- :class:`DataValidationError`：仓储层可校验的数据约束（如时段规则超过 50 条、非法枚举）；
- :class:`InvalidPathError` / :class:`MediaStoreError`：媒体存储路径越界或 IO 错误。
"""

from __future__ import annotations

import builtins
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class RepositoryError(Exception):
    """仓储层异常基类。"""


class NotFoundError(RepositoryError):
    """请求的资源不存在（或外键引用的人员不存在）。"""


class ConflictError(RepositoryError):
    """唯一约束冲突（例如人员编号重复）。"""


class DataValidationError(RepositoryError):
    """数据不满足持久化约束（例如时段规则数量超限、枚举值非法）。"""


class MediaStoreError(Exception):
    """媒体存储异常基类。"""


class InvalidPathError(MediaStoreError):
    """相对路径非法或解析后逃逸出媒体根目录。"""


# ---------------------------------------------------------------------------
# 哨兵：区分"未提供"与"显式置空"
# ---------------------------------------------------------------------------
class UnsetType:
    """未提供参数的哨兵类型（用于 ``update`` 中区分"不修改"与"置为 NULL"）。"""

    __slots__ = ()

    def __repr__(self) -> str:
        return "UNSET"


UNSET = UnsetType()


# ---------------------------------------------------------------------------
# DTO
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ScheduleData:
    """一条每日允许时段规则（与 ``access_schedule`` 行一一对应）。

    ``weekdays_mask``：bit0=周一 … bit6=周日，取值 1..127；
    ``start_minute`` / ``end_minute``：0..1439，``end_minute < start_minute`` 表示跨午夜，
    禁止 ``start_minute == end_minute``。语义校验（日期/跨午夜等）由 domain 负责，
    仓储仅校验数据库层可表达的约束。
    """

    weekdays_mask: int
    start_minute: int
    end_minute: int


@dataclass(frozen=True, slots=True)
class PersonRecord:
    """``person`` 表行。"""

    id: str
    person_no: str
    name: str
    status: str
    valid_from: date | None
    valid_until: date | None
    note: str | None
    created_at: datetime
    updated_at: datetime
    disabled_at: datetime | None


@dataclass(frozen=True, slots=True)
class PersonListItem:
    """人员列表项（人员行 + 关联计数）。"""

    person: PersonRecord
    schedule_count: int
    template_count: int


@dataclass(frozen=True, slots=True)
class PersonListPage:
    """人员分页结果。"""

    items: tuple[PersonListItem, ...]
    total: int
    page: int
    page_size: int


@dataclass(frozen=True, slots=True)
class FaceTemplateRecord:
    """``face_template`` 表行。"""

    id: str
    person_id: str
    image_path: str
    embedding: bytes
    embedding_dim: int
    embedder_version: str
    det_score: float
    blur_score: float
    face_size_px: float
    source: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class GalleryTemplateRecord:
    """底库加载所需的一条模板及其人员信息（按 person_id 聚合所需字段）。

    说明：``list_all_usable`` 返回数据库中**全部**模板（含停用人员、含
    ``embedder_version`` 与当前模型不一致的模板），由调用方（M3 底库加载）按模型版本
    过滤并统计跳过数；人员停用不影响其模板进入快照（仍能识别出身份并一律拒绝）。
    """

    template_id: str
    person_id: str
    person_no: str
    person_name: str
    person_status: str
    valid_from: date | None
    valid_until: date | None
    image_path: str
    embedding: bytes
    embedding_dim: int
    embedder_version: str
    schedules: tuple[ScheduleData, ...]


@dataclass(frozen=True, slots=True)
class AccessEventRecord:
    """``access_event`` 表行。"""

    id: str
    occurred_at: datetime
    person_id: str | None
    person_no_snapshot: str | None
    person_name_snapshot: str | None
    decision: str
    decision_reason: str
    similarity: float | None
    threshold_snapshot: float
    face_count: int
    track_id: int | None
    landmarks: str | None
    snapshot_path: str | None
    snapshot_status: str
    created_at: datetime

    @property
    def is_stranger(self) -> bool:
        """是否陌生人事件（由 ``person_id IS NULL`` 推导，不单独存列）。"""
        return self.person_id is None


@dataclass(frozen=True, slots=True)
class AccessEventCreate:
    """插入通行事件的入参。``created_at`` 为 None 时由仓储使用 ``occurred_at``。

    陌生人事件：``person_id`` / ``person_no_snapshot`` / ``person_name_snapshot`` 均为 None。
    """

    id: str
    occurred_at: datetime
    person_id: str | None
    person_no_snapshot: str | None
    person_name_snapshot: str | None
    decision: str
    decision_reason: str
    similarity: float | None
    threshold_snapshot: float
    face_count: int
    track_id: int | None = None
    landmarks: str | None = None
    snapshot_path: str | None = None
    snapshot_status: str = "stored"
    created_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class EventListFilter:
    """通行事件列表筛选条件。

    - ``occurred_from`` 含（``>=``）、``occurred_to`` 不含（``<``），均针对 ``occurred_at``；
    - ``decision_reasons``：原因码白名单（可多值，任一匹配即可）；
    - ``is_stranger``：True 仅陌生人（``person_id IS NULL``），False 仅已识别人员；
    - ``query``：匹配 ``person_no_snapshot`` / ``person_name_snapshot`` 的模糊查询；
    - ``page`` 从 1 起；``page_size`` 1..200（DESIGN 6.1）。
    """

    occurred_from: datetime | None = None
    occurred_to: datetime | None = None
    person_id: str | None = None
    decision: str | None = None
    decision_reasons: tuple[str, ...] | None = None
    is_stranger: bool | None = None
    query: str | None = None
    page: int = 1
    page_size: int = 20


@dataclass(frozen=True, slots=True)
class EventPage:
    """通行事件分页结果（按 ``occurred_at`` 倒序）。"""

    items: tuple[AccessEventRecord, ...]
    total: int
    page: int
    page_size: int


@dataclass(frozen=True, slots=True)
class SnapshotCandidate:
    """待清理抓拍图的事件引用（先删文件，再把 ``snapshot_status`` 置 expired）。"""

    event_id: str
    snapshot_path: str


@dataclass(frozen=True, slots=True)
class AdminUserRecord:
    """``admin_user`` 表行（单管理员，``id`` 固定为 1）。"""

    id: int
    username: str
    password_hash: str
    must_change_password: bool
    password_changed_at: datetime
    last_login_at: datetime | None
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class AdminSessionRecord:
    """``admin_session`` 表行。``id`` 为会话令牌的 SHA-256 十六进制摘要。"""

    id: str
    admin_id: int
    created_at: datetime
    expires_at: datetime
    last_seen_at: datetime
    revoked_at: datetime | None


@dataclass(frozen=True, slots=True)
class GalleryStateRecord:
    """``gallery_state`` 单例行。"""

    version: int
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class MediaFileInfo:
    """媒体目录中一个文件的信息（``mtime`` 为 UTC naive）。"""

    rel_path: str
    size: int
    mtime: datetime


# ---------------------------------------------------------------------------
# 基础端口
# ---------------------------------------------------------------------------
@runtime_checkable
class Clock(Protocol):
    """时钟端口：所有"现在"由调用方经此获取（DESIGN 10.1 可测性设计 1）。"""

    def now(self) -> datetime:
        """返回当前时间（带时区的 UTC ``datetime``）。"""
        ...


@runtime_checkable
class MediaStore(Protocol):
    """媒体文件存储端口（本地实现见 ``infrastructure.media.local_store``）。

    所有路径均为相对媒体根目录的 POSIX 风格相对路径（如 ``snapshots/2026/01/02/{id}.jpg``），
    实现必须拒绝绝对路径、盘符与 ``..`` 等越界路径（抛 :class:`InvalidPathError`）。
    """

    root: Path

    def write_bytes(self, rel_path: str, data: bytes) -> None:
        """原子写入（同目录临时文件 + ``os.replace``），自动创建父目录。"""
        ...

    def read_bytes(self, rel_path: str) -> bytes:
        """读取全部字节；文件不存在抛 ``FileNotFoundError``。"""
        ...

    def exists(self, rel_path: str) -> bool:
        """文件是否存在（目录不算）。"""
        ...

    def delete(self, rel_path: str) -> bool:
        """删除文件；文件本就不存在时返回 False（幂等）。"""
        ...

    def stat(self, rel_path: str) -> MediaFileInfo | None:
        """返回文件大小与 mtime；不存在返回 None。"""
        ...

    def stat_mtime(self, rel_path: str) -> datetime | None:
        """返回文件修改时间（UTC naive）；不存在返回 None。"""
        ...

    def list_files(self, prefix: str = "") -> list[MediaFileInfo]:
        """递归列出普通文件（可按相对路径前缀过滤），按 ``rel_path`` 排序。"""
        ...


# ---------------------------------------------------------------------------
# 仓储端口
# ---------------------------------------------------------------------------
@runtime_checkable
class GalleryStateRepository(Protocol):
    """底库版本单例（``gallery_state``）读写。"""

    def get_version(self) -> int: ...

    def get_state(self) -> GalleryStateRecord: ...

    def bump(self, now: datetime) -> int:
        """版本号 +1 并更新 ``updated_at``，返回新版本号。"""
        ...


@runtime_checkable
class PersonRepository(Protocol):
    """人员与通行时段规则仓储（人员禁止物理删除，不提供 delete）。"""

    def create(
        self,
        *,
        person_id: str,
        person_no: str,
        name: str,
        valid_from: date | None = None,
        valid_until: date | None = None,
        note: str | None = None,
        schedules: Sequence[ScheduleData] = (),
        now: datetime,
    ) -> PersonRecord:
        """新增人员（可同时写入时段规则），同事务递增 ``gallery_state.version``。

        ``person_no`` 重复抛 :class:`ConflictError`；时段规则超过 50 条或字段非法抛
        :class:`DataValidationError`。
        """
        ...

    def get(self, person_id: str) -> PersonRecord | None: ...

    def get_by_person_no(self, person_no: str) -> PersonRecord | None: ...

    def list(
        self,
        *,
        status: str | None = None,
        query: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> PersonListPage:
        """筛选人员列表：``query`` 模糊匹配编号/姓名；``page_size`` 1..200。"""
        ...

    def update(
        self,
        person_id: str,
        *,
        person_no: str | None = None,
        name: str | None = None,
        valid_from: date | None | UnsetType = UNSET,
        valid_until: date | None | UnsetType = UNSET,
        note: str | None | UnsetType = UNSET,
        schedules: Sequence[ScheduleData] | UnsetType = UNSET,
        now: datetime,
    ) -> PersonRecord:
        """部分更新人员；``schedules`` 出现即整体替换。同事务递增底库版本。

        参数为 ``UNSET`` 表示不修改；显式传 ``None`` 表示置空（仅对可空字段有效）。
        人员不存在抛 :class:`NotFoundError`；编号冲突抛 :class:`ConflictError`。
        """
        ...

    def set_status(self, person_id: str, status: str, now: datetime) -> PersonRecord:
        """启用/停用：置 ``disabled_at``（重新启用时清空）；状态实际变化时递增底库版本。"""
        ...

    def list_schedules(self, person_id: str) -> builtins.list[ScheduleData]: ...

    def replace_schedules(
        self, person_id: str, schedules: Sequence[ScheduleData], now: datetime
    ) -> builtins.list[ScheduleData]:
        """整体替换人员时段规则（≤ 50 条），同事务递增底库版本。"""
        ...


@runtime_checkable
class FaceTemplateRepository(Protocol):
    """人脸模板仓储（新增/删除模板同事务递增底库版本）。"""

    def add(
        self,
        *,
        template_id: str,
        person_id: str,
        image_path: str,
        embedding: bytes,
        embedding_dim: int,
        embedder_version: str,
        det_score: float,
        blur_score: float,
        face_size_px: float,
        source: str,
        now: datetime,
    ) -> FaceTemplateRecord:
        """新增模板并递增底库版本；人员不存在抛 :class:`NotFoundError`。"""
        ...

    def get(self, template_id: str) -> FaceTemplateRecord | None: ...

    def list_by_person(self, person_id: str) -> list[FaceTemplateRecord]: ...

    def list_all_usable(self) -> list[GalleryTemplateRecord]:
        """返回全部模板 + 人员状态/有效期/时段，供推理服务构建底库快照。

        不在仓储层按 ``embedder_version`` 过滤（由调用方筛选并统计
        ``skipped_model_mismatch``）；不返回 ``schedules`` 为空时的特殊行，
        ``schedules`` 为空元组表示"全天允许"。
        """
        ...

    def delete(self, template_id: str, now: datetime) -> FaceTemplateRecord | None:
        """删除模板并递增底库版本；不存在返回 None（不递增版本）。"""
        ...

    def count_all(self) -> int: ...

    def count_by_person(self, person_id: str) -> int: ...


@runtime_checkable
class EventRepository(Protocol):
    """通行事件仓储（推理写、Web 查、保留期清理）。"""

    def insert(self, event: AccessEventCreate) -> AccessEventRecord:
        """插入一条事件；陌生人 ``person_id`` 为 None。"""
        ...

    def get(self, event_id: str) -> AccessEventRecord | None: ...

    def list(self, filters: EventListFilter | None = None) -> EventPage:
        """按条件分页查询，默认按 ``occurred_at`` 倒序；``page_size`` 1..200。"""
        ...

    def set_snapshot_status(self, event_id: str, status: str) -> bool:
        """更新单条事件的 ``snapshot_status``；事件不存在返回 False。"""
        ...

    def mark_snapshots_expired(self, event_ids: Sequence[str]) -> int:
        """把给定事件中仍为 ``stored`` 的行置为 ``expired``，返回受影响行数（幂等）。"""
        ...

    def list_snapshot_cleanup_candidates(
        self, cutoff: datetime, limit: int = 500
    ) -> builtins.list[SnapshotCandidate]:
        """列出 ``occurred_at < cutoff``、``snapshot_status='stored'`` 且
        ``snapshot_path`` 非空的事件（清理任务先删文件，再调用
        :meth:`mark_snapshots_expired`）。``limit`` 1..500。
        """
        ...

    def delete_before(self, cutoff: datetime, batch_size: int = 500) -> int:
        """删除 ``occurred_at < cutoff`` 的事件，单次最多 ``batch_size``（1..500）行。

        返回本次删除行数；调用方循环调用直到返回 0；重复执行幂等。
        """
        ...

    def count_before(self, cutoff: datetime) -> int: ...

    def count_all(self) -> int: ...


@runtime_checkable
class AdminUserRepository(Protocol):
    """管理员账号仓储（单管理员，id 固定为 1）。"""

    def get(self) -> AdminUserRecord | None: ...

    def get_by_username(self, username: str) -> AdminUserRecord | None: ...

    def ensure_initial(
        self,
        *,
        username: str,
        password_hash: str,
        must_change_password: bool = True,
        now: datetime,
    ) -> AdminUserRecord:
        """表中无管理员时创建（id=1）；已存在则原样返回，不覆盖口令与用户名。"""
        ...

    def update_password(
        self, admin_id: int, password_hash: str, now: datetime
    ) -> AdminUserRecord:
        """更新口令哈希、清 ``must_change_password``、更新 ``password_changed_at``。"""
        ...

    def update_last_login(self, admin_id: int, now: datetime) -> AdminUserRecord: ...


@runtime_checkable
class AdminSessionRepository(Protocol):
    """管理员会话仓储（``id`` 为令牌 SHA-256 十六进制，不存明文令牌）。"""

    def create(
        self,
        *,
        session_id: str,
        admin_id: int,
        created_at: datetime,
        expires_at: datetime,
        last_seen_at: datetime | None = None,
    ) -> AdminSessionRecord: ...

    def get(self, session_id: str) -> AdminSessionRecord | None: ...

    def update_last_seen(self, session_id: str, now: datetime) -> bool: ...

    def revoke(self, session_id: str, now: datetime) -> bool:
        """置 ``revoked_at``；已撤销或不存在时不覆盖（幂等）。"""
        ...

    def revoke_all_for_admin(
        self, admin_id: int, now: datetime, *, exclude_session_id: str | None = None
    ) -> int:
        """撤销该管理员全部未撤销会话（可排除当前会话），返回受影响行数。"""
        ...

    def delete_expired(self, cutoff: datetime, batch_size: int = 500) -> int:
        """删除 ``expires_at < cutoff`` 或已撤销且 ``revoked_at < cutoff`` 的会话，
        单次最多 ``batch_size``（1..500）行；返回删除行数（幂等）。"""
        ...


__all__ = [
    "UNSET",
    "AccessEventCreate",
    "AccessEventRecord",
    "AdminSessionRecord",
    "AdminSessionRepository",
    "AdminUserRecord",
    "AdminUserRepository",
    "Clock",
    "ConflictError",
    "DataValidationError",
    "EventListFilter",
    "EventPage",
    "EventRepository",
    "FaceTemplateRecord",
    "FaceTemplateRepository",
    "GalleryStateRecord",
    "GalleryStateRepository",
    "GalleryTemplateRecord",
    "InvalidPathError",
    "MediaFileInfo",
    "MediaStore",
    "MediaStoreError",
    "NotFoundError",
    "PersonListItem",
    "PersonListPage",
    "PersonRecord",
    "PersonRepository",
    "RepositoryError",
    "ScheduleData",
    "SnapshotCandidate",
    "UnsetType",
]

# ---------------------------------------------------------------------------
# M3 推理引擎 / 流水线端口（仅追加；实现位于 infrastructure.vision / capture 与
# inference，应用层与领域层只依赖以下协议，不依赖具体推理框架）
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FaceDetection:
    """检测器输出（坐标为原图像素；``bbox`` 为 xyxy）。

    ``landmarks`` 为 5 个关键点（按 ``left_eye, right_eye, nose, left_mouth,
    right_mouth`` 顺序）或 ``None``。图像本身以 ``object`` 透传（约定为
    ``numpy.ndarray``，BGR uint8 HxWx3），避免应用层依赖具体数组库。
    """

    bbox: tuple[float, float, float, float]
    score: float
    landmarks: tuple[tuple[float, float], ...] | None = None
    source: str = "yolo"


@dataclass(frozen=True, slots=True)
class Frame:
    """一帧图像及其采集时间（UTC，aware）。"""

    image: object
    captured_at: datetime
    frame_id: int | None = None


@dataclass(frozen=True, slots=True)
class LivenessResult:
    """活体检测结果；第一版 Noop 实现返回 ``passed=True, skipped=True``。"""

    passed: bool
    skipped: bool = True
    score: float | None = None
    reason: str | None = None


@runtime_checkable
class FaceDetector(Protocol):
    """人脸检测器端口：输入 BGR 原图，输出原图坐标下的检测结果。"""

    def detect(self, image: object) -> Sequence[FaceDetection]: ...


@runtime_checkable
class FaceAligner(Protocol):
    """五点对齐端口：输入原图与关键点，返回对齐后人脸（BGR uint8），退化返回 None。"""

    def align(self, image: object, landmarks: object) -> object | None: ...


@runtime_checkable
class FaceEmbedder(Protocol):
    """人脸特征提取端口：输入对齐图，输出 L2 归一化的一维特征向量。"""

    @property
    def version(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed(self, aligned: object) -> object: ...


@runtime_checkable
class FrameSource(Protocol):
    """帧输入源端口：``open`` 后循环调用 ``read``，结束时返回 None。"""

    def open(self) -> None: ...

    def read(self) -> Frame | None: ...

    def close(self) -> None: ...


@runtime_checkable
class LivenessChecker(Protocol):
    """活体检测端口（第一版仅 Noop）。"""

    @property
    def enabled(self) -> bool: ...

    def check(self, aligned: object) -> LivenessResult: ...


@runtime_checkable
class AccessActuator(Protocol):
    """通行执行器端口（第一版仅 Noop 日志实现）。"""

    @property
    def actuator_type(self) -> str: ...

    def trigger(self, event: AccessEventRecord) -> None: ...


__all__ += [
    "AccessActuator",
    "FaceAligner",
    "FaceDetection",
    "FaceDetector",
    "FaceEmbedder",
    "Frame",
    "FrameSource",
    "LivenessChecker",
    "LivenessResult",
]
