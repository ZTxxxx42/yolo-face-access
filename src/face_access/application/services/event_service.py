"""通行事件查询、快照读取与 CSV 导出用例（DESIGN 6.2 通行事件）。

事件查询不 JOIN person 表：编号/姓名使用事件行上的快照冗余字段。
"""

from __future__ import annotations

import csv
import io
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, tzinfo

from face_access.application.ports import (
    AccessEventRecord,
    EventListFilter,
    EventPage,
    EventRepository,
    InvalidPathError,
    MediaStore,
    MediaStoreError,
)
from face_access.application.services.errors import (
    NotFoundAppError,
    SnapshotUnavailableError,
    ValidationAppError,
)
from face_access.application.services.time_utils import ensure_utc, format_local_iso
from face_access.domain.enums import Decision, ReasonCode, SnapshotStatus

_logger = logging.getLogger("face_access.event")

EVENT_ORDER_DESC = "occurred_at_desc"
EVENT_ORDER_ASC = "occurred_at_asc"
ALLOWED_EVENT_ORDERS = (EVENT_ORDER_DESC, EVENT_ORDER_ASC)

MAX_EXPORT_BATCH_SIZE = 200

#: 通行原因码中文说明（CSV 导出与前端可复用；未知原因码回退为原始码）
REASON_LABELS_ZH: dict[str, str] = {
    ReasonCode.MULTIPLE_FACES.value: "画面内有多人",
    ReasonCode.LIVENESS_FAILED.value: "活体检测未通过",
    ReasonCode.AMBIGUOUS_MATCH.value: "人脸匹配结果不明确",
    ReasonCode.STRANGER.value: "未登记陌生人",
    ReasonCode.PERSON_DISABLED.value: "人员已停用",
    ReasonCode.PERMISSION_NOT_YET_VALID.value: "通行权限尚未生效",
    ReasonCode.PERMISSION_EXPIRED.value: "通行权限已过期",
    ReasonCode.OUT_OF_SCHEDULE.value: "不在允许通行时段",
    ReasonCode.ALLOWED.value: "允许通行",
}

DECISION_LABELS_ZH: dict[str, str] = {
    Decision.ALLOWED.value: "允许",
    Decision.DENIED.value: "拒绝",
}

CSV_HEADERS: tuple[str, ...] = (
    "发生时间",
    "人员编号",
    "姓名",
    "是否陌生人",
    "决策",
    "原因说明(中文)",
    "原因码",
    "相似度",
    "画面人数",
)

_FORMULA_PREFIXES = ("=", "+", "-", "@")


def sanitize_csv_cell(value: object) -> str:
    """CSV 单元格转义：以 ``= + - @`` 开头时前置单引号，防止公式注入。"""
    if value is None:
        return ""
    text = str(value)
    if text and text[0] in _FORMULA_PREFIXES:
        return "'" + text
    return text


def reason_label_zh(code: str) -> str:
    return REASON_LABELS_ZH.get(code, code)


def decision_label_zh(decision: str) -> str:
    return DECISION_LABELS_ZH.get(decision, decision)


def snapshot_url_for(record: AccessEventRecord) -> str | None:
    """仅在抓拍图仍存储且路径有效时返回下载 URL。"""
    if record.snapshot_status != SnapshotStatus.STORED.value:
        return None
    if not record.snapshot_path:
        return None
    return f"/api/events/{record.id}/snapshot"


@dataclass(frozen=True, slots=True)
class EventQuery:
    """事件列表/导出查询参数（已由 Web 层从查询串解析）。"""

    occurred_from: datetime | None = None
    occurred_to: datetime | None = None
    person_id: str | None = None
    decision: str | None = None
    reasons: tuple[str, ...] = ()
    is_stranger: bool | None = None
    query: str | None = None
    page: int = 1
    page_size: int = 20
    order: str = EVENT_ORDER_DESC


class EventService:
    """通行事件查询与导出用例。"""

    def __init__(
        self,
        *,
        event: EventRepository,
        media: MediaStore,
        tz: tzinfo,
        logger: logging.Logger | None = None,
    ) -> None:
        self._event = event
        self._media = media
        self._tz = tz
        self._logger = logger or _logger

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def list_events(self, query: EventQuery) -> EventPage:
        self._validate_query(query)
        base = self._to_filter(query)
        if query.order == EVENT_ORDER_ASC:
            return self._list_asc(base, page=query.page, page_size=query.page_size)
        return self._event.list(
            replace(base, page=query.page, page_size=query.page_size)
        )

    def get_event(self, event_id: str) -> AccessEventRecord:
        record = self._event.get(event_id)
        if record is None:
            raise NotFoundAppError("通行事件不存在")
        return record

    def read_snapshot(self, event_id: str) -> bytes:
        record = self.get_event(event_id)
        if record.snapshot_status != SnapshotStatus.STORED.value or not record.snapshot_path:
            status = record.snapshot_status or SnapshotStatus.MISSING.value
            if status == SnapshotStatus.STORED.value:
                status = SnapshotStatus.MISSING.value
            raise SnapshotUnavailableError(status, _snapshot_message(status))
        try:
            return self._media.read_bytes(record.snapshot_path)
        except (FileNotFoundError, InvalidPathError):
            try:
                self._event.set_snapshot_status(event_id, SnapshotStatus.MISSING.value)
            except Exception as exc:  # noqa: BLE001 - 标记失败不影响 404 语义
                self._logger.warning(
                    "抓拍图文件缺失且更新状态失败",
                    extra={
                        "event": "snapshot_mark_missing_failed",
                        "error_type": type(exc).__name__,
                    },
                )
            missing_status = SnapshotStatus.MISSING.value
            raise SnapshotUnavailableError(
                missing_status, _snapshot_message(missing_status)
            ) from None
        except MediaStoreError:
            raise

    # ------------------------------------------------------------------
    # CSV 导出
    # ------------------------------------------------------------------
    def export_csv(
        self,
        query: EventQuery,
        *,
        batch_size: int = MAX_EXPORT_BATCH_SIZE,
    ) -> Iterator[bytes]:
        """流式生成 CSV（UTF-8 BOM），按发生时间升序，忽略分页参数。

        校验在调用时立即执行（非法筛选参数直接抛 ``ValidationAppError``，
        便于路由在开始流式响应前返回 422）；迭代器本身再逐批拉取数据。
        """
        self._validate_query(query)
        base = self._to_filter(query)
        effective_batch = max(1, min(int(batch_size), MAX_EXPORT_BATCH_SIZE))
        return self._iter_csv(query, base, effective_batch)

    def _iter_csv(
        self,
        query: EventQuery,
        base: EventListFilter,
        effective_batch: int,
    ) -> Iterator[bytes]:
        row_count = 0
        filter_summary = {
            "has_occurred_from": query.occurred_from is not None,
            "has_occurred_to": query.occurred_to is not None,
            "has_person_id": query.person_id is not None,
            "decision": query.decision,
            "reason_count": len(query.reasons),
            "is_stranger": query.is_stranger,
            "has_query": bool(query.query and query.query.strip()),
        }
        try:
            yield b"\xef\xbb\xbf" + self._encode_rows([CSV_HEADERS])
            for record in self._iter_ascending(base, effective_batch):
                yield self._encode_rows([self._row_for(record)])
                row_count += 1
        finally:
            self._logger.info(
                "已导出通行事件 CSV",
                extra={
                    "event": "events_exported",
                    "row_count": row_count,
                    **filter_summary,
                },
            )

    def _row_for(self, record: AccessEventRecord) -> list[str]:
        similarity = "" if record.similarity is None else f"{record.similarity:.4f}"
        cells: list[object] = [
            format_local_iso(record.occurred_at, self._tz),
            record.person_no_snapshot or "",
            record.person_name_snapshot or "",
            "是" if record.is_stranger else "否",
            decision_label_zh(record.decision),
            reason_label_zh(record.decision_reason),
            record.decision_reason,
            similarity,
            record.face_count,
        ]
        return [sanitize_csv_cell(cell) for cell in cells]

    @staticmethod
    def _encode_rows(rows: Sequence[Sequence[str]]) -> bytes:
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\r\n")
        writer.writerows(rows)
        return buffer.getvalue().encode("utf-8")

    def _iter_ascending(
        self, base: EventListFilter, batch_size: int
    ) -> Iterator[AccessEventRecord]:
        """按发生时间升序迭代全部匹配事件（仓储固定倒序，从末页向前逐页读取）。"""
        first = self._event.list(replace(base, page=1, page_size=1))
        total = first.total
        if total <= 0:
            return
        total_pages = (total + batch_size - 1) // batch_size
        for desc_page in range(total_pages, 0, -1):
            page = self._event.list(replace(base, page=desc_page, page_size=batch_size))
            yield from reversed(page.items)

    def _list_asc(self, base: EventListFilter, *, page: int, page_size: int) -> EventPage:
        """把倒序仓储结果换算为升序分页。"""
        desc_first = self._event.list(replace(base, page=1, page_size=page_size))
        total = desc_first.total
        if total == 0:
            return EventPage(items=(), total=0, page=page, page_size=page_size)
        start = (page - 1) * page_size
        end = min(start + page_size, total)
        if start >= total:
            return EventPage(items=(), total=total, page=page, page_size=page_size)
        # 升序区间 [start, end) 对应倒序位置 [total-end, total-start)
        desc_start = total - end
        first_page = desc_start // page_size + 1
        last_page = (total - start - 1) // page_size + 1
        collected: list[AccessEventRecord] = []
        for desc_page in range(first_page, last_page + 1):
            result = self._event.list(
                replace(base, page=desc_page, page_size=page_size)
            )
            collected.extend(result.items)
        # collected 对应倒序位置 [(first_page-1)*page_size, last_page*page_size)
        base_index = (first_page - 1) * page_size
        slice_start = desc_start - base_index
        slice_end = slice_start + (end - start)
        items = tuple(reversed(collected[slice_start:slice_end]))
        return EventPage(items=items, total=total, page=page, page_size=page_size)

    # ------------------------------------------------------------------
    # 校验/转换
    # ------------------------------------------------------------------
    def _validate_query(self, query: EventQuery) -> None:
        fields: dict[str, str] = {}
        if isinstance(query.page, bool) or not isinstance(query.page, int) or query.page < 1:
            fields["page"] = "page 必须是 ≥ 1 的整数"
        if (
            isinstance(query.page_size, bool)
            or not isinstance(query.page_size, int)
            or not 1 <= query.page_size <= 200
        ):
            fields["page_size"] = "page_size 必须在 1~200 之间"
        if query.decision is not None and query.decision not in (
            Decision.ALLOWED.value,
            Decision.DENIED.value,
        ):
            fields["decision"] = "decision 只能是 allowed 或 denied"
        valid_reasons = {code.value for code in ReasonCode}
        if query.reasons:
            invalid = [code for code in query.reasons if code not in valid_reasons]
            if invalid:
                fields["reason"] = f"未知的原因码：{', '.join(invalid)}"
        if query.order not in ALLOWED_EVENT_ORDERS:
            fields["order"] = (
                f"order 只能是 {' 或 '.join(ALLOWED_EVENT_ORDERS)}"
            )
        if (
            query.occurred_from is not None
            and query.occurred_to is not None
            and ensure_utc(query.occurred_from) > ensure_utc(query.occurred_to)
        ):
            fields["from"] = "from 不能晚于 to"
        if fields:
            raise ValidationAppError(fields)

    @staticmethod
    def _to_filter(query: EventQuery) -> EventListFilter:
        cleaned_query = query.query.strip() if isinstance(query.query, str) else None
        if cleaned_query == "":
            cleaned_query = None
        return EventListFilter(
            occurred_from=ensure_utc(query.occurred_from) if query.occurred_from else None,
            occurred_to=ensure_utc(query.occurred_to) if query.occurred_to else None,
            person_id=query.person_id,
            decision=query.decision,
            decision_reasons=tuple(query.reasons) if query.reasons else None,
            is_stranger=query.is_stranger,
            query=cleaned_query,
            page=query.page,
            page_size=query.page_size,
        )


def _snapshot_message(status: str) -> str:
    if status == SnapshotStatus.EXPIRED.value:
        return "抓拍图已超过保留期并被清理"
    if status == SnapshotStatus.MISSING.value:
        return "抓拍图文件缺失"
    return "抓拍图不可用"


__all__ = [
    "ALLOWED_EVENT_ORDERS",
    "CSV_HEADERS",
    "DECISION_LABELS_ZH",
    "EVENT_ORDER_ASC",
    "EVENT_ORDER_DESC",
    "MAX_EXPORT_BATCH_SIZE",
    "REASON_LABELS_ZH",
    "EventQuery",
    "EventService",
    "decision_label_zh",
    "reason_label_zh",
    "sanitize_csv_cell",
    "snapshot_url_for",
]
