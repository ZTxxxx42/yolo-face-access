"""Web 进程组装根：从配置构造数据库、仓储、媒体存储、推理客户端与全部应用服务。"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import tzinfo
from pathlib import Path

from face_access import __version__
from face_access.application.ports import Clock, MediaStore
from face_access.application.services.auth_service import AuthService
from face_access.application.services.embedder import EmbedderVersionTracker
from face_access.application.services.event_service import EventService
from face_access.application.services.face_service import FaceService
from face_access.application.services.notifier import GalleryNotifier
from face_access.application.services.person_service import PersonService
from face_access.application.services.protocols import (
    EmbeddingEncoder,
    ImageValidator,
    InferenceClient,
    PasswordHasher,
    SnapshotMaintenance,
)
from face_access.application.services.retention_service import RetentionService
from face_access.application.services.system_service import SystemService
from face_access.application.services.time_utils import resolve_timezone
from face_access.domain.quality import QualityThresholds
from face_access.domain.retention import RetentionPolicy
from face_access.infrastructure.auth.password_hasher import Argon2PasswordHasher
from face_access.infrastructure.clock import SystemClock
from face_access.infrastructure.config import Settings
from face_access.infrastructure.db.engine import Database
from face_access.infrastructure.db.repository import Repositories, create_repositories
from face_access.infrastructure.embedding_codec import EmbeddingEncoderAdapter
from face_access.infrastructure.image_validation import ImageValidatorAdapter
from face_access.infrastructure.inference_client import HttpInferenceClient
from face_access.infrastructure.logging_setup import log_event
from face_access.infrastructure.media.local_store import LocalMediaStore
from face_access.infrastructure.migrations import ensure_database_ready
from face_access.infrastructure.snapshot_maintenance import SqlAlchemySnapshotMaintenance
from face_access.web.scheduler import RetentionScheduler

_logger = logging.getLogger("face_access.system")


@dataclass
class AppComponents:
    """Web 应用运行时依赖集合（测试可整体或部分替换）。"""

    settings: Settings
    tz: tzinfo
    clock: Clock
    database: Database
    repos: Repositories
    media: MediaStore
    inference: InferenceClient
    password_hasher: PasswordHasher
    image_validator: ImageValidator
    embedding_encoder: EmbeddingEncoder
    snapshot_maintenance: SnapshotMaintenance
    notifier: GalleryNotifier
    embedder_tracker: EmbedderVersionTracker
    auth_service: AuthService
    person_service: PersonService
    face_service: FaceService
    event_service: EventService
    retention_service: RetentionService
    system_service: SystemService
    scheduler: RetentionScheduler
    static_dir: Path
    owns_database: bool = False
    owns_inference: bool = False
    _closed: bool = field(default=False, init=False, repr=False)

    @property
    def cookie_name(self) -> str:
        return self.settings.web.session.cookie_name

    def shutdown(self) -> None:
        """释放自有资源（幂等）。"""
        if self._closed:
            return
        self._closed = True
        if self.owns_inference:
            close = getattr(self.inference, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:  # noqa: BLE001 - 关闭失败仅记录
                    log_event(
                        _logger,
                        logging.WARNING,
                        "inference_client_close_failed",
                        "关闭推理客户端失败",
                        error_type=type(exc).__name__,
                    )
        if self.owns_database:
            try:
                self.database.dispose()
            except Exception as exc:  # noqa: BLE001 - 关闭失败仅记录
                log_event(
                    _logger,
                    logging.WARNING,
                    "database_dispose_failed",
                    "释放数据库连接池失败",
                    error_type=type(exc).__name__,
                )


def build_components(
    settings: Settings,
    *,
    config_path: Path | str | None = None,
    database: Database | None = None,
    repos: Repositories | None = None,
    media: MediaStore | None = None,
    inference: InferenceClient | None = None,
    clock: Clock | None = None,
    password_hasher: PasswordHasher | None = None,
    image_validator: ImageValidator | None = None,
    embedding_encoder: EmbeddingEncoder | None = None,
    snapshot_maintenance: SnapshotMaintenance | None = None,
    static_dir: Path | str | None = None,
    run_migrations: bool = True,
    initialize_admin: bool = True,
    max_templates_per_person: int | None = None,
    retention_batch_delay_seconds: float = 0.05,
    retention_sleep: Callable[[float], Awaitable[None]] | None = None,
    scheduler_logger: logging.Logger | None = None,
) -> AppComponents:
    """按配置构造 Web 全部依赖；失败时清理本次已创建的资源后重新抛出。"""
    if run_migrations:
        ensure_database_ready(settings.app.db_path, config_path=config_path)

    owns_database = False
    owns_inference = False
    resolved_database = database
    resolved_inference = inference
    try:
        if resolved_database is None:
            resolved_database = Database.from_config(settings)
            owns_database = True
        if repos is None:
            repos = create_repositories(resolved_database)
        if media is None:
            media = LocalMediaStore(settings.app.media_dir)
        resolved_clock: Clock = clock or SystemClock()
        resolved_hasher: PasswordHasher = password_hasher or Argon2PasswordHasher()
        resolved_validator: ImageValidator = image_validator or ImageValidatorAdapter(
            max_pixels=settings.quality.max_upload_pixels
        )
        resolved_encoder: EmbeddingEncoder = embedding_encoder or EmbeddingEncoderAdapter()
        resolved_maintenance: SnapshotMaintenance = (
            snapshot_maintenance or SqlAlchemySnapshotMaintenance(resolved_database)
        )
        if resolved_inference is None:
            resolved_inference = HttpInferenceClient(
                settings.inference.internal_base_url,
                timeout_seconds=settings.inference.request_timeout_seconds,
            )
            owns_inference = True

        tz = resolve_timezone(settings.app.timezone)
        notifier = GalleryNotifier(resolved_inference)
        embedder_tracker = EmbedderVersionTracker(resolved_inference)
        thresholds = QualityThresholds(
            min_face_size_px=float(settings.quality.min_face_size_px),
            min_face_ratio=float(settings.quality.min_face_ratio),
            min_det_score=float(settings.quality.min_det_score),
            min_blur_score=float(settings.quality.min_blur_score),
        )
        auth_service = AuthService(
            admin_user=repos.admin_user,
            admin_session=repos.admin_session,
            password_hasher=resolved_hasher,
            clock=resolved_clock,
            session_ttl_hours=settings.web.session.ttl_hours,
            session_idle_timeout_minutes=settings.web.session.idle_timeout_minutes,
            login_max_failures=settings.web.login_max_failures,
            login_lockout_seconds=settings.web.login_lockout_seconds,
            admin_username=settings.admin.username,
            admin_initial_password=settings.admin.initial_password,
        )
        if initialize_admin:
            auth_service.ensure_initial_admin()

        person_service = PersonService(
            person=repos.person,
            face_template=repos.face_template,
            notifier=notifier,
            embedder_tracker=embedder_tracker,
            clock=resolved_clock,
        )
        face_service = FaceService(
            person=repos.person,
            face_template=repos.face_template,
            media=media,
            inference=resolved_inference,
            image_validator=resolved_validator,
            embedding_encoder=resolved_encoder,
            notifier=notifier,
            embedder_tracker=embedder_tracker,
            clock=resolved_clock,
            thresholds=thresholds,
            max_upload_bytes=settings.web.max_upload_bytes,
            max_templates_per_person=(
                max_templates_per_person
                if max_templates_per_person is not None
                else settings.web.max_templates_per_person
            ),
        )
        event_service = EventService(
            event=repos.event,
            media=media,
            tz=tz,
        )
        policy = RetentionPolicy(
            events_days=settings.retention.events_days,
            snapshots_days=settings.retention.snapshots_days,
            orphan_grace_hours=settings.retention.orphan_grace_hours,
        )
        retention_service = RetentionService(
            event=repos.event,
            admin_session=repos.admin_session,
            media=media,
            snapshot_maintenance=resolved_maintenance,
            clock=resolved_clock,
            policy=policy,
            batch_size=settings.retention.batch_size,
            batch_delay_seconds=retention_batch_delay_seconds,
            sleep=retention_sleep,
        )
        system_service = SystemService(
            inference=resolved_inference,
            retention=retention_service,
            clock=resolved_clock,
            tz=tz,
            version=__version__,
        )
        scheduler = RetentionScheduler(
            retention_service,
            clock=resolved_clock,
            tz=tz,
            cleanup_time=settings.retention.cleanup_time,
            logger=scheduler_logger,
        )
        resolved_static = (
            Path(static_dir).expanduser()
            if static_dir is not None
            else Path(settings.web.static_dir)
        )
        return AppComponents(
            settings=settings,
            tz=tz,
            clock=resolved_clock,
            database=resolved_database,
            repos=repos,
            media=media,
            inference=resolved_inference,
            password_hasher=resolved_hasher,
            image_validator=resolved_validator,
            embedding_encoder=resolved_encoder,
            snapshot_maintenance=resolved_maintenance,
            notifier=notifier,
            embedder_tracker=embedder_tracker,
            auth_service=auth_service,
            person_service=person_service,
            face_service=face_service,
            event_service=event_service,
            retention_service=retention_service,
            system_service=system_service,
            scheduler=scheduler,
            static_dir=resolved_static,
            owns_database=owns_database,
            owns_inference=owns_inference,
        )
    except Exception:
        if owns_inference and resolved_inference is not None:
            close = getattr(resolved_inference, "close", None)
            if callable(close):
                with contextlib.suppress(Exception):
                    close()
        if owns_database and resolved_database is not None:
            with contextlib.suppress(Exception):
                resolved_database.dispose()
        raise


__all__ = ["AppComponents", "build_components"]
