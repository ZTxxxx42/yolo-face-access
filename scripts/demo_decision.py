"""领域决策层演示脚本：固定时间 + Asia/Shanghai 时区，不读取系统时钟、不访问 I/O 存储。

运行方式：
    uv run python scripts/demo_decision.py
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import numpy as np

from face_access.domain.decision import AccessDecisionOutcome, decide_access
from face_access.domain.enums import MatchOutcome, PersonStatus
from face_access.domain.permission import AccessSchedule, to_local_datetime
from face_access.domain.person import Person, PersonSnapshot
from face_access.domain.recognition import FaceTemplate, RecognitionResult, match_embedding

SHANGHAI = ZoneInfo("Asia/Shanghai")
UTC = UTC
FIXED_UTC = datetime(2026, 12, 22, 1, 30, tzinfo=UTC)  # 上海本地 2026-12-22 09:30（周二）
THRESHOLD = 0.6
MARGIN = 0.05


def _unit(vector: list[float]) -> np.ndarray:
    array = np.array(vector, dtype=np.float64)
    return array / float(np.linalg.norm(array))


def _matched_for(person_id: str) -> RecognitionResult:
    """构造指定人员的 matched 识别结果（用于演示不同人员状态/有效期/时段）。"""
    return RecognitionResult(
        outcome=MatchOutcome.MATCHED,
        person_id=person_id,
        similarity=0.92,
        second_similarity=0.10,
    )


def _line(
    label: str,
    outcome: AccessDecisionOutcome,
    *,
    now_local: datetime,
    face_count: int,
    detail: str,
) -> str:
    local_text = now_local.strftime("%Y-%m-%d %H:%M:%S %Z")
    return (
        f"{label:<24} | {local_text} | 人脸数={face_count} | "
        f"decision={outcome.decision.value:<7} reason={outcome.reason_code.value:<24} | {detail}"
    )


def main() -> None:
    # --- 固定时间（上海本地周二 09:30） ---
    now_local = to_local_datetime(FIXED_UTC, SHANGHAI)

    # --- 人员与时段规则 ---
    zhang = Person.create(
        id="p-zhang",
        person_no="EMP-001",
        name="张三",
        valid_from=date(2026, 1, 1),
        valid_until=date(2026, 12, 31),
        now=FIXED_UTC,
    )
    li_disabled = Person.create(
        id="p-li",
        person_no="EMP-002",
        name="李四",
        now=FIXED_UTC,
    ).disable(FIXED_UTC)
    wang_expired = Person.create(
        id="p-wang",
        person_no="EMP-003",
        name="王五",
        valid_from=date(2026, 1, 1),
        valid_until=date(2026, 12, 1),
        now=FIXED_UTC,
    )
    zhao_future = Person.create(
        id="p-zhao",
        person_no="EMP-004",
        name="赵六",
        valid_from=date(2027, 1, 1),
        now=FIXED_UTC,
    )
    daytime = AccessSchedule.from_weekdays([1, 2, 3, 4, 5], 9 * 60, 18 * 60)
    night_shift = AccessSchedule.from_weekdays([1, 2, 3, 4, 5], 22 * 60, 6 * 60)

    zhang_snapshot = PersonSnapshot.from_person(zhang, schedules=[daytime])
    li_snapshot = PersonSnapshot.from_person(li_disabled, schedules=[daytime])
    wang_snapshot = PersonSnapshot.from_person(wang_expired, schedules=[daytime])
    zhao_snapshot = PersonSnapshot.from_person(zhao_future, schedules=[daytime])
    night_snapshot = PersonSnapshot.from_person(zhang, schedules=[night_shift])

    # --- 开放集识别示例（cosine 相似度） ---
    templates = [
        FaceTemplate(zhang_snapshot.person_id, _unit([1.0, 0.0, 0.0])),
        FaceTemplate(li_snapshot.person_id, _unit([0.0, 1.0, 0.0])),
    ]
    matched = match_embedding(
        _unit([0.98, 0.1, 0.1]),
        templates,
        threshold=THRESHOLD,
        ambiguity_margin=MARGIN,
    )
    stranger = match_embedding(
        _unit([0.0, 0.0, 1.0]),
        templates,
        threshold=THRESHOLD,
        ambiguity_margin=MARGIN,
    )
    ambiguous_gallery = [
        FaceTemplate("p-a", _unit([1.0, 0.0, 0.0])),
        FaceTemplate("p-b", _unit([0.999, 0.04, 0.0])),
    ]
    ambiguous = match_embedding(
        _unit([1.0, 0.0, 0.0]),
        ambiguous_gallery,
        threshold=THRESHOLD,
        ambiguity_margin=MARGIN,
    )
    assert matched.outcome is MatchOutcome.MATCHED
    assert stranger.outcome is MatchOutcome.STRANGER
    assert ambiguous.outcome is MatchOutcome.AMBIGUOUS

    print("=" * 120)
    print("通行决策演示（固定时间：UTC 2026-12-22 01:30 = Asia/Shanghai 2026-12-22 09:30，周二）")
    print("=" * 120)
    print(
        "识别示例："
        f"匹配 -> {matched.outcome.value} person_id={matched.person_id} "
        f"sim={matched.similarity:.3f} margin={matched.margin:.3f}；"
        f"陌生人 -> {stranger.outcome.value} sim={stranger.similarity:.3f}；"
        f"歧义 -> {ambiguous.outcome.value} margin={ambiguous.margin:.3f}"
    )
    print("-" * 120)

    lines: list[str] = []

    # 1. 允许：有效期内、工作日 09:30 在 09:00-18:00 时段内
    lines.append(
        _line(
            "允许（工作时段内）",
            decide_access(
                face_count=1, match=matched, person=zhang_snapshot, now_local=now_local
            ),
            now_local=now_local,
            face_count=1,
            detail="张三 有效期内，周二 09:30 ∈ [09:00, 18:00)",
        )
    )

    # 2. 停用
    lines.append(
        _line(
            "停用人员",
            decide_access(
                face_count=1,
                match=_matched_for(li_snapshot.person_id),
                person=li_snapshot,
                now_local=now_local,
            ),
            now_local=now_local,
            face_count=1,
            detail="李四 status=disabled（优先于有效期/时段判定）",
        )
    )

    # 3. 过期
    lines.append(
        _line(
            "有效期已过",
            decide_access(
                face_count=1,
                match=_matched_for(wang_snapshot.person_id),
                person=wang_snapshot,
                now_local=now_local,
            ),
            now_local=now_local,
            face_count=1,
            detail="王五 valid_until=2026-12-01 < 本地日期 2026-12-22",
        )
    )

    # 4. 尚未生效
    lines.append(
        _line(
            "有效期未到",
            decide_access(
                face_count=1,
                match=_matched_for(zhao_snapshot.person_id),
                person=zhao_snapshot,
                now_local=now_local,
            ),
            now_local=now_local,
            face_count=1,
            detail="赵六 valid_from=2027-01-01 > 本地日期 2026-12-22",
        )
    )

    # 5. 时段外：周二 19:30（本地）
    evening_local = datetime(2026, 12, 22, 19, 30, tzinfo=SHANGHAI)
    lines.append(
        _line(
            "时段外（晚间）",
            decide_access(
                face_count=1, match=matched, person=zhang_snapshot, now_local=evening_local
            ),
            now_local=evening_local,
            face_count=1,
            detail="张三 周二 19:30 ∉ [09:00, 18:00)",
        )
    )

    # 6. 时段外：周六 10:00（本地）
    saturday_local = datetime(2026, 12, 26, 10, 0, tzinfo=SHANGHAI)
    lines.append(
        _line(
            "时段外（周末）",
            decide_access(
                face_count=1, match=matched, person=zhang_snapshot, now_local=saturday_local
            ),
            now_local=saturday_local,
            face_count=1,
            detail="张三 周六不在周一至周五的规则内",
        )
    )

    # 7. 跨午夜时段：周二 23:00 允许（当日 22:00 后）
    late_tuesday = datetime(2026, 12, 22, 23, 0, tzinfo=SHANGHAI)
    lines.append(
        _line(
            "跨午夜-当日深夜",
            decide_access(
                face_count=1, match=matched, person=night_snapshot, now_local=late_tuesday
            ),
            now_local=late_tuesday,
            face_count=1,
            detail="夜班时段 周一至周五 22:00-次日 06:00，周二 23:00 允许",
        )
    )

    # 8. 跨午夜时段：周三 05:30 允许（由周二的规则延续）
    wednesday_early = datetime(2026, 12, 23, 5, 30, tzinfo=SHANGHAI)
    lines.append(
        _line(
            "跨午夜-次日凌晨",
            decide_access(
                face_count=1,
                match=matched,
                person=night_snapshot,
                now_local=wednesday_early,
            ),
            now_local=wednesday_early,
            face_count=1,
            detail="周三 05:30 命中周二 22:00-06:00 规则的延续段",
        )
    )

    # 9. 跨午夜时段：周三 06:00 时段外（右开区间）
    wednesday_end = datetime(2026, 12, 23, 6, 0, tzinfo=SHANGHAI)
    lines.append(
        _line(
            "跨午夜-时段结束边界",
            decide_access(
                face_count=1,
                match=matched,
                person=night_snapshot,
                now_local=wednesday_end,
            ),
            now_local=wednesday_end,
            face_count=1,
            detail="周三 06:00 为右开边界 → 时段外",
        )
    )

    # 10. 跨午夜时段：周一 05:30 时段外（前一天周日无规则）
    monday_early = datetime(2026, 12, 21, 5, 30, tzinfo=SHANGHAI)
    lines.append(
        _line(
            "跨午夜-无前日规则",
            decide_access(
                face_count=1,
                match=matched,
                person=night_snapshot,
                now_local=monday_early,
            ),
            now_local=monday_early,
            face_count=1,
            detail="周一 05:30 需要周日 22:00 起有规则，但规则仅覆盖周一至周五",
        )
    )

    # 11. 时区换算：UTC 00:30 → 上海 08:30（本地时段 08:00-18:00 内）
    utc_0030 = datetime(2026, 12, 22, 0, 30, tzinfo=UTC)
    morning_local = to_local_datetime(utc_0030, SHANGHAI)
    morning_schedule = AccessSchedule.from_weekdays([1, 2, 3, 4, 5], 8 * 60, 18 * 60)
    morning_snapshot = PersonSnapshot.from_person(zhang, schedules=[morning_schedule])
    lines.append(
        _line(
            "时区换算 UTC 00:30",
            decide_access(
                face_count=1,
                match=matched,
                person=morning_snapshot,
                now_local=morning_local,
            ),
            now_local=morning_local,
            face_count=1,
            detail="UTC 00:30 → Asia/Shanghai 08:30，落在本地 [08:00, 18:00) 内",
        )
    )

    # 12. 过期边界按本地自然日：UTC 仍是 12-01，但上海已是 12-02 → 过期
    utc_2330 = datetime(2026, 12, 1, 23, 30, tzinfo=UTC)
    boundary_local = to_local_datetime(utc_2330, SHANGHAI)
    lines.append(
        _line(
            "过期按本地日期",
            decide_access(
                face_count=1,
                match=_matched_for(wang_snapshot.person_id),
                person=wang_snapshot,
                now_local=boundary_local,
            ),
            now_local=boundary_local,
            face_count=1,
            detail="UTC 2026-12-01 23:30 → 上海 2026-12-02 07:30 > valid_until 12-01",
        )
    )

    # 13. 陌生人
    lines.append(
        _line(
            "陌生人",
            decide_access(
                face_count=1, match=stranger, person=None, now_local=now_local
            ),
            now_local=now_local,
            face_count=1,
            detail=f"底库最高相似度 {stranger.similarity:.3f} < 阈值 {THRESHOLD}",
        )
    )

    # 14. 歧义匹配
    lines.append(
        _line(
            "歧义匹配",
            decide_access(
                face_count=1, match=ambiguous, person=None, now_local=now_local
            ),
            now_local=now_local,
            face_count=1,
            detail=f"top1 与 top2 分差 {ambiguous.margin:.3f} < margin {MARGIN}",
        )
    )

    # 15. 多人同框（最高优先级，即使本人有权也拒绝）
    lines.append(
        _line(
            "多人同框",
            decide_access(
                face_count=2, match=matched, person=zhang_snapshot, now_local=now_local
            ),
            now_local=now_local,
            face_count=2,
            detail="face_count=2 → 直接拒绝（优先于识别与权限）",
        )
    )

    # 16. 活体失败（可选能力：liveness_passed=False）
    lines.append(
        _line(
            "活体未通过",
            decide_access(
                face_count=1,
                match=matched,
                person=zhang_snapshot,
                now_local=now_local,
                liveness_passed=False,
            ),
            now_local=now_local,
            face_count=1,
            detail="liveness_passed=False → 拒绝（优先于陌生人/权限）",
        )
    )

    for line in lines:
        print(line)

    print("-" * 120)
    allowed_count = sum(1 for line in lines if "decision=allowed" in line)
    denied_count = len(lines) - allowed_count
    print(
        f"结论：共 {len(lines)} 个示例，允许 {allowed_count} 例 / 拒绝 {denied_count} 例；"
        f"人员状态枚举值={[PersonStatus.ACTIVE.value, PersonStatus.DISABLED.value]}；"
        f"跨午夜时段 is_overnight={night_shift.is_overnight}"
    )


if __name__ == "__main__":
    main()
