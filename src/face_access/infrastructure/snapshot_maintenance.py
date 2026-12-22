"""抓拍图引用维护适配器（直查 ORM ``access_event``）。

供保留期清理使用：查询仍被引用的 ``snapshot_path`` 集合；过期清理标记后把
``snapshot_status='expired'`` 行的 ``snapshot_path`` 置 NULL（DESIGN 3.6）。
"""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import select, update

from face_access.infrastructure.db.engine import Database
from face_access.infrastructure.db.orm import AccessEvent

_CHUNK_SIZE = 500


class SqlAlchemySnapshotMaintenance:
    """实现应用层 ``SnapshotMaintenance`` 端口。"""

    def __init__(self, database: Database) -> None:
        self._database = database

    def referenced_snapshot_paths(self) -> set[str]:
        def op(session) -> set[str]:
            rows = session.execute(
                select(AccessEvent.snapshot_path)
                .where(AccessEvent.snapshot_path.is_not(None))
                .distinct()
            ).scalars()
            return {str(path) for path in rows if path}

        return self._database.run(op)

    def clear_snapshot_paths(self, event_ids: Sequence[str]) -> int:
        ids = [event_id for event_id in event_ids if event_id]
        if not ids:
            return 0

        def op(session) -> int:
            changed = 0
            for start in range(0, len(ids), _CHUNK_SIZE):
                chunk = ids[start : start + _CHUNK_SIZE]
                result = session.execute(
                    update(AccessEvent)
                    .where(
                        AccessEvent.id.in_(chunk),
                        AccessEvent.snapshot_status == "expired",
                    )
                    .values(snapshot_path=None)
                    .execution_options(synchronize_session=False)
                )
                changed += int(result.rowcount or 0)
            return changed

        return self._database.run(op)


__all__ = ["SqlAlchemySnapshotMaintenance"]
