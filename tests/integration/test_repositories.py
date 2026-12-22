"""SQLAlchemy 仓储集成测试（真实迁移后的 SQLite）。

覆盖：端口实现、CRUD、gallery_state.version 同事务递增、校验/冲突错误翻译、
分页筛选与 LIKE 转义、快照清理与保留期清理、管理员与会话。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest
from helpers import (
    assert_implements_port,
    make_event,
    naive,
    sample_schedules,
    utc,
)

from face_access.application.ports import (
    UNSET,
    ConflictError,
    DataValidationError,
    EventListFilter,
    FaceTemplateRepository,
    NotFoundError,
    PersonRepository,
    RepositoryError,
)
from face_access.infrastructure.db.embedding import decode_embedding, encode_embedding
from face_access.infrastructure.db.repository import (
    ADMIN_USER_ID,
    MAX_BATCH_SIZE,
    MAX_PAGE_SIZE,
    MAX_SCHEDULES_PER_PERSON,
    Repositories,
    create_repositories,
)

T0 = utc(2026, 1, 2, 3, 4, 5)
T1 = utc(2026, 1, 2, 4, 0, 0)
T2 = utc(2026, 1, 2, 5, 0, 0)
T3 = utc(2026, 1, 2, 6, 0, 0)
T4 = utc(2026, 1, 2, 7, 0, 0)
T5 = utc(2026, 1, 2, 8, 0, 0)


def _add_person(
    repos: Repositories,
    person_id: str = "p1",
    person_no: str = "A001",
    name: str = "张三",
    **kwargs: object,
) -> None:
    repos.person.create(
        person_id=person_id,
        person_no=person_no,
        name=name,
        now=kwargs.pop("now", T0),  # type: ignore[arg-type]
        **kwargs,  # type: ignore[arg-type]
    )


def _add_template(
    repos: Repositories,
    template_id: str = "t1",
    person_id: str = "p1",
    *,
    embedder_version: str = "arcface-v1",
    source: str = "upload",
    vector: list[float] | None = None,
    now: datetime = T0,
) -> None:
    vector = vector or [0.1, 0.2, 0.3, 0.4]
    repos.face_template.add(
        template_id=template_id,
        person_id=person_id,
        image_path=f"faces/{template_id}.jpg",
        embedding=encode_embedding(vector),
        embedding_dim=len(vector),
        embedder_version=embedder_version,
        det_score=0.98,
        blur_score=123.4,
        face_size_px=112.0,
        source=source,
        now=now,
    )


# ===========================================================================
# 端口与 gallery_state
# ===========================================================================
def test_repositories_implement_ports(repos: Repositories) -> None:
    assert_implements_port(repos)
    assert not hasattr(repos.person, "delete")


def test_create_repositories_factory(database: object) -> None:
    built = create_repositories(database)  # type: ignore[arg-type]
    assert_implements_port(built)


def test_gallery_state_initial_and_bump(repos: Repositories) -> None:
    state = repos.gallery_state.get_state()
    assert state.version == 1
    assert state.updated_at.tzinfo is None
    assert repos.gallery_state.get_version() == 1

    assert repos.gallery_state.bump(T1) == 2
    assert repos.gallery_state.get_version() == 2
    state = repos.gallery_state.get_state()
    assert state.updated_at == naive(2026, 1, 2, 4, 0, 0)

    # 带时区的时间换算为 UTC naive
    plus8 = timezone(timedelta(hours=8))
    assert repos.gallery_state.bump(datetime(2026, 1, 2, 13, 0, 0, tzinfo=plus8)) == 3
    assert repos.gallery_state.get_state().updated_at == naive(2026, 1, 2, 5, 0, 0)


# ===========================================================================
# PersonRepository
# ===========================================================================
def test_person_create_get_and_version_bump(repos: Repositories) -> None:
    schedules = sample_schedules((31, 480, 1080), (127, 0, 60))
    person = repos.person.create(
        person_id="p1",
        person_no="A001",
        name="张三",
        valid_from=date(2026, 1, 1),
        valid_until=date(2026, 12, 31),
        note="员工",
        schedules=schedules,
        now=T0,
    )
    assert person.id == "p1"
    assert person.person_no == "A001"
    assert person.name == "张三"
    assert person.status == "active"
    assert person.valid_from == date(2026, 1, 1)
    assert person.valid_until == date(2026, 12, 31)
    assert person.note == "员工"
    assert person.created_at == naive(2026, 1, 2, 3, 4, 5)
    assert person.updated_at == naive(2026, 1, 2, 3, 4, 5)
    assert person.created_at.tzinfo is None
    assert person.disabled_at is None
    assert repos.gallery_state.get_version() == 2

    assert repos.person.get("p1") == person
    assert repos.person.get_by_person_no("A001") == person
    assert repos.person.get("missing") is None
    assert repos.person.get_by_person_no("missing") is None
    assert repos.person.list_schedules("p1") == schedules
    assert repos.person.list_schedules("missing") == []


def test_person_create_timezone_normalization(repos: Repositories) -> None:
    plus8 = timezone(timedelta(hours=8))
    aware = datetime(2026, 3, 1, 8, 30, 0, tzinfo=plus8)
    person = repos.person.create(
        person_id="p1", person_no="A001", name="张三", now=aware
    )
    assert person.created_at == naive(2026, 3, 1, 0, 30, 0)
    assert person.created_at.tzinfo is None

    plain = repos.person.create(
        person_id="p2", person_no="A002", name="李四", now=naive(2026, 3, 2, 1, 0, 0)
    )
    assert plain.created_at == naive(2026, 3, 2, 1, 0, 0)


def test_person_create_conflicts_and_validation(repos: Repositories) -> None:
    _add_person(repos, "p1", "A001", "张三")
    version = repos.gallery_state.get_version()

    with pytest.raises(ConflictError, match="人员编号"):
        _add_person(repos, "p2", "A001", "李四")
    with pytest.raises(ConflictError):
        _add_person(repos, "p1", "A002", "李四")
    assert repos.person.get("p2") is None
    assert repos.gallery_state.get_version() == version

    bad_calls = [
        dict(person_id="", person_no="B001", name="王五"),
        dict(person_id="p3", person_no="", name="王五"),
        dict(person_id="p3", person_no="X" * 33, name="王五"),
        dict(person_id="p3", person_no="B001", name=""),
        dict(person_id="p3", person_no="B001", name="名" * 65),
        dict(person_id="p3", person_no="B001", name="王五", note="n" * 256),
        dict(
            person_id="p3",
            person_no="B001",
            name="王五",
            valid_from=date(2026, 5, 2),
            valid_until=date(2026, 5, 1),
        ),
        dict(
            person_id="p3",
            person_no="B001",
            name="王五",
            schedules=sample_schedules((0, 0, 10)),
        ),
        dict(
            person_id="p3",
            person_no="B001",
            name="王五",
            schedules=sample_schedules((128, 0, 10)),
        ),
        dict(
            person_id="p3",
            person_no="B001",
            name="王五",
            schedules=sample_schedules((1, -1, 10)),
        ),
        dict(
            person_id="p3",
            person_no="B001",
            name="王五",
            schedules=sample_schedules((1, 0, 1440)),
        ),
        dict(
            person_id="p3",
            person_no="B001",
            name="王五",
            schedules=sample_schedules((1, 600, 600)),
        ),
        dict(
            person_id="p3",
            person_no="B001",
            name="王五",
            schedules=[("bad", 1, 2)],
        ),
    ]
    for kwargs in bad_calls:
        with pytest.raises(DataValidationError):
            repos.person.create(**kwargs, now=T0)  # type: ignore[arg-type]
    assert repos.person.get("p3") is None
    assert repos.gallery_state.get_version() == version

    too_many = sample_schedules(*((1, 0, 60) for _ in range(MAX_SCHEDULES_PER_PERSON + 1)))
    with pytest.raises(DataValidationError, match=str(MAX_SCHEDULES_PER_PERSON)):
        repos.person.create(
            person_id="p3", person_no="B001", name="王五", schedules=too_many, now=T0
        )

    exact = sample_schedules(
        *((1 + i % 127, 0, 1 + i) for i in range(MAX_SCHEDULES_PER_PERSON))
    )
    created = repos.person.create(
        person_id="p3", person_no="B001", name="王五", schedules=exact, now=T0
    )
    assert created.id == "p3"
    assert len(repos.person.list_schedules("p3")) == MAX_SCHEDULES_PER_PERSON


def test_person_update_partial_unset_none_and_version(repos: Repositories) -> None:
    _add_person(
        repos,
        "p1",
        "A001",
        "张三",
        valid_from=date(2026, 1, 1),
        valid_until=date(2026, 6, 30),
        note="备注",
        schedules=sample_schedules((31, 480, 1080)),
    )
    version = repos.gallery_state.get_version()

    # 无实际变化：不递增版本、不修改 updated_at
    same = repos.person.update("p1", name="张三", now=T1)
    assert same.updated_at == naive(2026, 1, 2, 3, 4, 5)
    assert repos.gallery_state.get_version() == version

    # UNSET 字段保持原值，name 变更递增值并更新 updated_at
    updated = repos.person.update("p1", name="张三丰", now=T1)
    assert updated.name == "张三丰"
    assert updated.valid_from == date(2026, 1, 1)
    assert updated.valid_until == date(2026, 6, 30)
    assert updated.note == "备注"
    assert updated.updated_at == naive(2026, 1, 2, 4, 0, 0)
    assert updated.created_at == naive(2026, 1, 2, 3, 4, 5)
    assert repos.gallery_state.get_version() == version + 1

    # 显式 None 置空可空字段
    cleared = repos.person.update("p1", valid_from=None, note=None, now=T2)
    assert cleared.valid_from is None
    assert cleared.note is None
    assert cleared.valid_until == date(2026, 6, 30)
    assert repos.gallery_state.get_version() == version + 2

    # 仅传 UNSET 不改动任何字段
    untouched = repos.person.update("p1", now=T3)
    assert untouched.updated_at == naive(2026, 1, 2, 5, 0, 0)
    assert repos.gallery_state.get_version() == version + 2

    # 编号变更
    renamed = repos.person.update("p1", person_no="A009", now=T3)
    assert renamed.person_no == "A009"
    assert repos.person.get_by_person_no("A009") is not None
    assert repos.person.get_by_person_no("A001") is None

    # schedules 整体替换（变化时递增）
    v = repos.gallery_state.get_version()
    replaced = repos.person.update(
        "p1", schedules=sample_schedules((127, 0, 1439)), now=T4
    )
    assert replaced.updated_at == naive(2026, 1, 2, 7, 0, 0)
    assert repos.person.list_schedules("p1") == sample_schedules((127, 0, 1439))
    assert repos.gallery_state.get_version() == v + 1

    # 相同 schedule 集合不递增、不更新 updated_at
    same_set = repos.person.update(
        "p1", schedules=sample_schedules((127, 0, 1439)), now=T5
    )
    assert same_set.updated_at == naive(2026, 1, 2, 7, 0, 0)
    assert repos.gallery_state.get_version() == v + 1

    # 清空 schedules 会递增
    repos.person.update("p1", schedules=(), now=T5)
    assert repos.person.list_schedules("p1") == []
    assert repos.gallery_state.get_version() == v + 2


def test_person_update_errors(repos: Repositories) -> None:
    _add_person(repos, "p1", "A001", "张三")
    _add_person(repos, "p2", "A002", "李四")
    version = repos.gallery_state.get_version()

    with pytest.raises(NotFoundError):
        repos.person.update("missing", name="X", now=T1)
    with pytest.raises(ConflictError, match="人员编号"):
        repos.person.update("p2", person_no="A001", now=T1)
    with pytest.raises(DataValidationError):
        repos.person.update("p1", person_no="", now=T1)
    with pytest.raises(DataValidationError):
        repos.person.update("p1", name="", now=T1)
    with pytest.raises(DataValidationError):
        repos.person.update("p1", note="x" * 256, now=T1)
    repos.person.update("p1", valid_from=date(2026, 5, 10), now=T1)
    with pytest.raises(DataValidationError):
        repos.person.update("p1", valid_until=date(2026, 5, 1), now=T2)
    with pytest.raises(DataValidationError):
        repos.person.update("p1", schedules=sample_schedules((1, 5, 5)), now=T2)
    with pytest.raises(DataValidationError):
        repos.person.update(
            "p1",
            schedules=sample_schedules(*((1, 0, 1) for _ in range(51))),
            now=T2,
        )
    # 失败的更新不改变版本与数据
    assert repos.person.get("p2").name == "李四"  # type: ignore[union-attr]
    assert repos.person.get("p1").person_no == "A001"  # type: ignore[union-attr]
    assert repos.gallery_state.get_version() == version + 1  # 仅 valid_from 那次成功


def test_person_set_status(repos: Repositories) -> None:
    _add_person(repos, "p1", "A001", "张三")
    v0 = repos.gallery_state.get_version()

    disabled = repos.person.set_status("p1", "disabled", T1)
    assert disabled.status == "disabled"
    assert disabled.disabled_at == naive(2026, 1, 2, 4, 0, 0)
    assert disabled.updated_at == naive(2026, 1, 2, 4, 0, 0)
    assert repos.gallery_state.get_version() == v0 + 1

    # 重复设置同状态幂等
    again = repos.person.set_status("p1", "disabled", T2)
    assert again.disabled_at == naive(2026, 1, 2, 4, 0, 0)
    assert repos.gallery_state.get_version() == v0 + 1

    active = repos.person.set_status("p1", "active", T3)
    assert active.status == "active"
    assert active.disabled_at is None
    assert active.updated_at == naive(2026, 1, 2, 6, 0, 0)
    assert repos.gallery_state.get_version() == v0 + 2

    with pytest.raises(DataValidationError):
        repos.person.set_status("p1", "unknown", T4)
    with pytest.raises(NotFoundError):
        repos.person.set_status("missing", "disabled", T4)
    with pytest.raises(NotFoundError):
        repos.person.set_status("", "disabled", T4)


def test_person_replace_schedules(repos: Repositories) -> None:
    _add_person(repos, "p1", "A001", "张三", schedules=sample_schedules((31, 480, 1080)))
    v0 = repos.gallery_state.get_version()

    same = repos.person.replace_schedules(
        "p1", sample_schedules((31, 480, 1080)), T1
    )
    assert same == sample_schedules((31, 480, 1080))
    assert repos.gallery_state.get_version() == v0

    two = sample_schedules((1, 0, 60), (2, 60, 120))
    assert repos.person.replace_schedules("p1", two, T2) == two
    assert repos.person.list_schedules("p1") == two
    assert repos.gallery_state.get_version() == v0 + 1
    assert repos.person.get("p1").updated_at == naive(2026, 1, 2, 5, 0, 0)  # type: ignore[union-attr]

    # 相同集合顺序不同：不递增版本，且不更新 updated_at
    reordered = repos.person.replace_schedules("p1", list(reversed(two)), T3)
    assert reordered == list(reversed(two))
    assert repos.person.list_schedules("p1") == two
    assert repos.gallery_state.get_version() == v0 + 1
    assert repos.person.get("p1").updated_at == naive(2026, 1, 2, 5, 0, 0)  # type: ignore[union-attr]

    assert repos.person.replace_schedules("p1", [], T4) == []
    assert repos.person.list_schedules("p1") == []
    assert repos.gallery_state.get_version() == v0 + 2

    with pytest.raises(NotFoundError):
        repos.person.replace_schedules("missing", two, T4)
    with pytest.raises(DataValidationError):
        repos.person.replace_schedules("p1", sample_schedules((1, 0, 0)), T4)


def test_person_list_filter_pagination_and_counts(repos: Repositories) -> None:
    _add_person(repos, "p1", "A001", "张三", schedules=sample_schedules((31, 0, 60)), now=T0)
    _add_person(repos, "p2", "A002", "李四", now=T1)
    _add_person(repos, "p3", "B_100%", "王五", now=T2)
    _add_person(repos, "p4", "B2100X", "赵六", now=T3)
    _add_template(repos, "t1", "p1", now=T4)
    _add_template(repos, "t2", "p1", now=T4)
    repos.person.set_status("p2", "disabled", T5)

    page = repos.person.list()
    assert page.total == 4
    assert page.page == 1
    assert page.page_size == 20
    # created_at desc
    assert [item.person.id for item in page.items] == ["p4", "p3", "p2", "p1"]
    by_id = {item.person.id: item for item in page.items}
    assert by_id["p1"].schedule_count == 1
    assert by_id["p1"].template_count == 2
    assert by_id["p2"].schedule_count == 0
    assert by_id["p2"].template_count == 0

    # 状态筛选
    disabled = repos.person.list(status="disabled")
    assert [i.person.id for i in disabled.items] == ["p2"]
    active = repos.person.list(status="active")
    assert active.total == 3
    assert {i.person.id for i in active.items} == {"p1", "p3", "p4"}

    # query 模糊匹配编号或姓名
    assert [i.person.id for i in repos.person.list(query="张").items] == ["p1"]
    assert [i.person.id for i in repos.person.list(query="a00").items] == ["p2", "p1"]
    assert repos.person.list(query="   ").total == 4

    # LIKE 通配符按字面匹配：_ 与 % 被转义
    assert [i.person.id for i in repos.person.list(query="B_100%").items] == ["p3"]
    assert [i.person.id for i in repos.person.list(query="_").items] == ["p3"]
    assert [i.person.id for i in repos.person.list(query="%").items] == ["p3"]

    # 分页
    p1 = repos.person.list(page=1, page_size=2)
    assert [i.person.id for i in p1.items] == ["p4", "p3"]
    assert p1.total == 4
    p2 = repos.person.list(page=2, page_size=2)
    assert [i.person.id for i in p2.items] == ["p2", "p1"]
    p3 = repos.person.list(page=3, page_size=2)
    assert p3.items == ()
    assert p3.total == 4

    # 组合筛选
    combined = repos.person.list(status="active", query="A00")
    assert [i.person.id for i in combined.items] == ["p1"]

    # 同 created_at 时按 id asc 稳定排序
    _add_person(repos, "p0", "A000", "同时间", now=T3)
    same_time = repos.person.list(query="同时间")
    assert [i.person.id for i in same_time.items] == ["p0"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"page": 0},
        {"page": -1},
        {"page": True},
        {"page_size": 0},
        {"page_size": MAX_PAGE_SIZE + 1},
        {"page_size": 1.5},
        {"status": "deleted"},
    ],
)
def test_person_list_validation(repos: Repositories, kwargs: dict[str, object]) -> None:
    with pytest.raises(DataValidationError):
        repos.person.list(**kwargs)  # type: ignore[arg-type]


# ===========================================================================
# FaceTemplateRepository
# ===========================================================================
def test_template_add_get_list_and_delete(repos: Repositories) -> None:
    _add_person(repos, "p1", "A001", "张三")
    v0 = repos.gallery_state.get_version()

    vector = [0.5, -0.5, 0.25, 0.75]
    _add_template(repos, "t1", "p1", vector=vector, now=T1)
    assert repos.gallery_state.get_version() == v0 + 1

    tpl = repos.face_template.get("t1")
    assert tpl is not None
    assert tpl.id == "t1"
    assert tpl.person_id == "p1"
    assert tpl.image_path == "faces/t1.jpg"
    assert tpl.embedding_dim == 4
    assert tpl.embedder_version == "arcface-v1"
    assert tpl.det_score == pytest.approx(0.98)
    assert tpl.blur_score == pytest.approx(123.4)
    assert tpl.face_size_px == pytest.approx(112.0)
    assert tpl.source == "upload"
    assert tpl.created_at == naive(2026, 1, 2, 4, 0, 0)
    assert isinstance(tpl.embedding, bytes)
    assert np.allclose(decode_embedding(tpl.embedding, 4), np.array(vector, np.float32))

    _add_person(repos, "p2", "A002", "李四")
    _add_template(repos, "t2", "p1", source="camera_capture", now=T2)
    _add_template(repos, "t3", "p2", now=T3)

    assert [t.id for t in repos.face_template.list_by_person("p1")] == ["t1", "t2"]
    assert [t.id for t in repos.face_template.list_by_person("p2")] == ["t3"]
    assert repos.face_template.list_by_person("missing") == []
    assert repos.face_template.count_all() == 3
    assert repos.face_template.count_by_person("p1") == 2
    assert repos.face_template.count_by_person("missing") == 0

    # 删除：返回被删记录并递增版本
    v_before_delete = repos.gallery_state.get_version()
    deleted = repos.face_template.delete("t2", T4)
    assert deleted is not None
    assert deleted.id == "t2"
    assert repos.face_template.get("t2") is None
    assert repos.gallery_state.get_version() == v_before_delete + 1

    # 删除不存在：返回 None，不递增版本
    assert repos.face_template.delete("missing", T5) is None
    assert repos.gallery_state.get_version() == v_before_delete + 1


def test_template_add_validation_and_errors(repos: Repositories) -> None:
    _add_person(repos, "p1", "A001", "张三")
    _add_template(repos, "t1", "p1")
    v0 = repos.gallery_state.get_version()

    def call(**overrides: object) -> object:
        payload: dict[str, object] = {
            "template_id": "t2",
            "person_id": "p1",
            "image_path": "faces/t2.jpg",
            "embedding": b"\x00" * 16,
            "embedding_dim": 4,
            "embedder_version": "v1",
            "det_score": 0.9,
            "blur_score": 10.0,
            "face_size_px": 100.0,
            "source": "upload",
            "now": T1,
        }
        payload.update(overrides)
        return repos.face_template.add(**payload)  # type: ignore[arg-type]

    with pytest.raises(NotFoundError):
        call(person_id="missing")
    with pytest.raises(ConflictError, match="模板"):
        call(template_id="t1")
    for field, bad in [
        ("template_id", ""),
        ("image_path", ""),
        ("embedder_version", ""),
        ("source", "webcam"),
        ("embedding_dim", 0),
        ("embedding_dim", -4),
        ("embedding_dim", True),
        ("embedding_dim", 5),  # 与 16 字节不匹配
        ("embedding", b"\x00" * 15),
    ]:
        with pytest.raises(DataValidationError):
            call(**{field: bad})
    assert repos.face_template.get("t2") is None
    assert repos.gallery_state.get_version() == v0


def test_template_list_all_usable_includes_disabled_and_old_versions(
    repos: Repositories,
) -> None:
    _add_person(
        repos,
        "p1",
        "A001",
        "张三",
        valid_from=date(2026, 1, 1),
        valid_until=date(2026, 6, 30),
        schedules=sample_schedules((31, 480, 1080), (127, 0, 60)),
        now=T0,
    )
    repos.person.set_status("p1", "disabled", T1)
    _add_person(repos, "p2", "A002", "李四", now=T1)
    _add_template(repos, "t2", "p1", embedder_version="old-v0", now=T2)
    _add_template(repos, "t1", "p1", embedder_version="new-v1", now=T2)
    _add_template(repos, "t3", "p2", embedder_version="new-v1", now=T3)
    _add_template(repos, "t4", "p2", embedder_version="new-v1", now=T4)

    records = repos.face_template.list_all_usable()
    assert [r.template_id for r in records] == ["t1", "t2", "t3", "t4"]
    first = records[0]
    assert first.person_id == "p1"
    assert first.person_no == "A001"
    assert first.person_name == "张三"
    assert first.person_status == "disabled"
    assert first.valid_from == date(2026, 1, 1)
    assert first.valid_until == date(2026, 6, 30)
    assert first.image_path == "faces/t1.jpg"
    assert first.embedding_dim == 4
    assert np.allclose(decode_embedding(first.embedding, 4), [0.1, 0.2, 0.3, 0.4])
    assert first.schedules == tuple(sample_schedules((31, 480, 1080), (127, 0, 60)))
    # 模型版本不符的模板也在结果中（由调用方过滤并统计 skipped）
    assert records[1].embedder_version == "old-v0"

    p2_records = [r for r in records if r.person_id == "p2"]
    assert len(p2_records) == 2
    assert all(r.person_status == "active" for r in p2_records)
    assert all(r.schedules == () for r in p2_records)

    # 删除全部模板后为空
    for tid in ("t1", "t2", "t3", "t4"):
        repos.face_template.delete(tid, T5)
    assert repos.face_template.list_all_usable() == []


# ===========================================================================
# EventRepository
# ===========================================================================
def test_event_insert_get_and_normalization(repos: Repositories) -> None:
    _add_person(repos, "p1", "A001", "张三")

    event = make_event(
        "e1",
        occurred_at=T0,
        person_id="p1",
        person_no="A001",
        person_name="张三",
        decision="allowed",
        decision_reason="allowed",
        snapshot_path="snapshots/2026/01/02/e1.jpg",
        track_id=7,
        landmarks="[[1,2],[3,4]]",
    )
    record = repos.event.insert(event)
    assert record.id == "e1"
    assert record.occurred_at == naive(2026, 1, 2, 3, 4, 5)
    assert record.created_at == naive(2026, 1, 2, 3, 4, 5)
    assert record.person_id == "p1"
    assert record.person_no_snapshot == "A001"
    assert record.person_name_snapshot == "张三"
    assert record.decision == "allowed"
    assert record.decision_reason == "allowed"
    assert record.similarity == pytest.approx(0.9)
    assert record.threshold_snapshot == pytest.approx(0.6)
    assert record.face_count == 1
    assert record.track_id == 7
    assert record.landmarks == "[[1,2],[3,4]]"
    assert record.snapshot_path == "snapshots/2026/01/02/e1.jpg"
    assert record.snapshot_status == "stored"
    assert record.is_stranger is False

    assert repos.event.get("e1") == record
    assert repos.event.get("missing") is None

    # created_at 显式给出、带时区时间换算为 UTC naive
    plus8 = timezone(timedelta(hours=8))
    aware = make_event(
        "e2",
        occurred_at=datetime(2026, 2, 1, 8, 0, 0, tzinfo=plus8),
        created_at=datetime(2026, 2, 1, 9, 0, 0, tzinfo=plus8),
        decision="denied",
        decision_reason="no_face",
    )
    r2 = repos.event.insert(aware)
    assert r2.occurred_at == naive(2026, 2, 1, 0, 0, 0)
    assert r2.created_at == naive(2026, 2, 1, 1, 0, 0)
    assert r2.is_stranger is True
    assert r2.snapshot_status == "stored"


def test_event_insert_stranger_and_validation(repos: Repositories) -> None:
    _add_person(repos, "p1", "A001", "张三")
    with pytest.raises(DataValidationError):
        repos.event.insert(
            make_event("s1", person_id=None, person_no="A001", person_name=None)
        )
    with pytest.raises(DataValidationError):
        repos.event.insert(make_event("s1", person_id=None, person_name="张三"))

    ok_stranger = repos.event.insert(
        make_event("s2", person_id=None, decision="denied", decision_reason="unknown_person")
    )
    assert ok_stranger.is_stranger is True
    assert ok_stranger.person_no_snapshot is None
    assert ok_stranger.similarity is None

    with pytest.raises(NotFoundError):
        repos.event.insert(
            make_event("e1", person_id="missing", person_no="X", person_name="X")
        )
    repos.event.insert(make_event("e1", person_id="p1", person_no="A001", person_name="张三"))
    with pytest.raises(ConflictError, match="事件"):
        repos.event.insert(
            make_event("e1", person_id="p1", person_no="A001", person_name="张三")
        )

    bad_events = [
        make_event("", decision="allowed"),
        make_event("b1", decision="maybe"),
        make_event("b2", decision_reason=""),
        make_event("b3", face_count=0),
        make_event("b4", face_count=True),
        make_event("b5", snapshot_status="lost"),
    ]
    for bad in bad_events:
        with pytest.raises(DataValidationError):
            repos.event.insert(bad)
    assert repos.event.get("b1") is None
    assert repos.event.get("") is None


def test_event_list_filters_ordering_pagination_and_escape(repos: Repositories) -> None:
    _add_person(repos, "p1", "A001", "张三")
    _add_person(repos, "p2", "B_100%", "李四")
    events = [
        make_event("e1", occurred_at=T0, person_id="p1", person_no="A001", person_name="张三",
                   decision="allowed", decision_reason="allowed"),
        make_event("e2", occurred_at=T1, person_id="p1", person_no="A001", person_name="张三",
                   decision="denied", decision_reason="outside_schedule"),
        make_event("e3", occurred_at=T2, person_id="p2", person_no="B_100%", person_name="李四",
                   decision="denied", decision_reason="outside_validity"),
        make_event("e4", occurred_at=T3, person_id=None, decision="denied",
                   decision_reason="unknown_person"),
        make_event("e5", occurred_at=T3, person_id=None, decision="denied",
                   decision_reason="no_face"),
    ]
    for event in events:
        repos.event.insert(event)

    page = repos.event.list()
    assert page.total == 5
    # occurred_at desc, id desc
    assert [e.id for e in page.items] == ["e5", "e4", "e3", "e2", "e1"]
    assert page.page == 1
    assert page.page_size == 20

    # 时间边界：from 含，to 不含
    assert [e.id for e in repos.event.list(
        EventListFilter(occurred_from=T1, occurred_to=T3)
    ).items] == ["e3", "e2"]
    assert [e.id for e in repos.event.list(EventListFilter(occurred_from=T3)).items] == [
        "e5", "e4"
    ]
    assert [e.id for e in repos.event.list(EventListFilter(occurred_to=T0)).items] == []
    assert [e.id for e in repos.event.list(EventListFilter(occurred_to=T1)).items] == ["e1"]

    # 人员、决策
    assert [e.id for e in repos.event.list(EventListFilter(person_id="p1")).items] == [
        "e2", "e1"
    ]
    assert [e.id for e in repos.event.list(EventListFilter(decision="allowed")).items] == ["e1"]
    assert [e.id for e in repos.event.list(EventListFilter(decision="denied")).items] == [
        "e5", "e4", "e3", "e2"
    ]

    # 原因码白名单（多值任一匹配；空元组返回空页）
    reasons = EventListFilter(decision_reasons=("outside_schedule", "no_face"))
    assert [e.id for e in repos.event.list(reasons).items] == ["e5", "e2"]
    empty_reasons = repos.event.list(EventListFilter(decision_reasons=()))
    assert empty_reasons.items == ()
    assert empty_reasons.total == 0

    # 陌生人筛选
    assert [e.id for e in repos.event.list(EventListFilter(is_stranger=True)).items] == [
        "e5", "e4"
    ]
    assert [e.id for e in repos.event.list(EventListFilter(is_stranger=False)).items] == [
        "e3", "e2", "e1"
    ]

    # query：按编号/姓名快照模糊匹配，通配符转义
    assert [e.id for e in repos.event.list(EventListFilter(query="张")).items] == ["e2", "e1"]
    assert [e.id for e in repos.event.list(EventListFilter(query="B_100%")).items] == ["e3"]
    assert [e.id for e in repos.event.list(EventListFilter(query="_")).items] == ["e3"]
    assert [e.id for e in repos.event.list(EventListFilter(query="%")).items] == ["e3"]
    assert repos.event.list(EventListFilter(query="   ")).total == 5

    # 组合筛选
    combined = repos.event.list(
        EventListFilter(decision="denied", is_stranger=False, occurred_from=T2)
    )
    assert [e.id for e in combined.items] == ["e3"]

    # 分页
    p1 = repos.event.list(EventListFilter(page=1, page_size=2))
    assert [e.id for e in p1.items] == ["e5", "e4"]
    p2 = repos.event.list(EventListFilter(page=2, page_size=2))
    assert [e.id for e in p2.items] == ["e3", "e2"]
    p3 = repos.event.list(EventListFilter(page=3, page_size=2))
    assert [e.id for e in p3.items] == ["e1"]
    p4 = repos.event.list(EventListFilter(page=4, page_size=2))
    assert p4.items == ()
    assert p4.total == 5


@pytest.mark.parametrize(
    "filters",
    [
        EventListFilter(page=0),
        EventListFilter(page_size=0),
        EventListFilter(page_size=MAX_PAGE_SIZE + 1),
        EventListFilter(page_size=True),
        EventListFilter(decision="unknown"),
    ],
)
def test_event_list_validation(
    repos: Repositories, filters: EventListFilter
) -> None:
    with pytest.raises(DataValidationError):
        repos.event.list(filters)


def test_event_snapshot_status_and_cleanup(repos: Repositories) -> None:
    old = utc(2026, 1, 1, 0, 0, 0)
    cutoff = utc(2026, 1, 2, 0, 0, 0)
    repos.event.insert(
        make_event("e1", occurred_at=T0, snapshot_path="snapshots/e1.jpg")
    )
    repos.event.insert(
        make_event("e2", occurred_at=old, snapshot_path="snapshots/e2.jpg")
    )
    repos.event.insert(
        make_event("e3", occurred_at=old, snapshot_path="snapshots/e3.jpg",
                   snapshot_status="missing")
    )
    repos.event.insert(make_event("e4", occurred_at=old, snapshot_path=None))
    repos.event.insert(make_event("e5", occurred_at=old, snapshot_path=""))
    repos.event.insert(
        make_event("e6", occurred_at=old, snapshot_path="snapshots/e6.jpg",
                   snapshot_status="expired")
    )
    repos.event.insert(
        make_event("e7", occurred_at=cutoff, snapshot_path="snapshots/e7.jpg")
    )

    # set_snapshot_status
    assert repos.event.set_snapshot_status("e1", "missing") is True
    assert repos.event.get("e1").snapshot_status == "missing"  # type: ignore[union-attr]
    assert repos.event.set_snapshot_status("missing", "missing") is False
    with pytest.raises(DataValidationError):
        repos.event.set_snapshot_status("e1", "lost")

    # 清理候选：仅 occurred_at < cutoff、stored、snapshot_path 非空
    candidates = repos.event.list_snapshot_cleanup_candidates(cutoff)
    assert [(c.event_id, c.snapshot_path) for c in candidates] == [
        ("e2", "snapshots/e2.jpg")
    ]
    limited = repos.event.list_snapshot_cleanup_candidates(cutoff, limit=1)
    assert len(limited) == 1
    with pytest.raises(DataValidationError):
        repos.event.list_snapshot_cleanup_candidates(cutoff, limit=0)
    with pytest.raises(DataValidationError):
        repos.event.list_snapshot_cleanup_candidates(cutoff, limit=MAX_BATCH_SIZE + 1)

    # 再次插入一个到期的 stored 候选，验证排序与批量过期
    repos.event.insert(
        make_event("e8", occurred_at=utc(2025, 12, 31, 0, 0, 0),
                   snapshot_path="snapshots/e8.jpg")
    )
    candidates = repos.event.list_snapshot_cleanup_candidates(cutoff)
    assert [c.event_id for c in candidates] == ["e8", "e2"]

    # mark_snapshots_expired：仅 stored -> expired，幂等
    assert repos.event.mark_snapshots_expired(["e2", "e3", "e6", "missing"]) == 1
    assert repos.event.get("e2").snapshot_status == "expired"  # type: ignore[union-attr]
    assert repos.event.get("e3").snapshot_status == "missing"  # type: ignore[union-attr]
    assert repos.event.get("e6").snapshot_status == "expired"  # type: ignore[union-attr]
    assert repos.event.mark_snapshots_expired(["e2"]) == 0
    assert repos.event.mark_snapshots_expired([]) == 0
    assert repos.event.mark_snapshots_expired([""]) == 0

    remaining = repos.event.list_snapshot_cleanup_candidates(cutoff)
    assert [c.event_id for c in remaining] == ["e8"]


def test_event_delete_before_batches_and_counts(repos: Repositories) -> None:
    _add_person(repos, "p1", "A001", "张三")
    times = [
        utc(2026, 1, 1, 0, 0, 0),
        utc(2026, 1, 1, 1, 0, 0),
        utc(2026, 1, 1, 2, 0, 0),
        utc(2026, 1, 2, 0, 0, 0),
        utc(2026, 1, 3, 0, 0, 0),
    ]
    for index, occurred in enumerate(times, start=1):
        repos.event.insert(make_event(f"e{index}", occurred_at=occurred))
    cutoff = utc(2026, 1, 2, 0, 0, 0)

    assert repos.event.count_all() == 5
    assert repos.event.count_before(cutoff) == 3
    # cutoff 为 aware 时与 naive 等价
    assert repos.event.count_before(naive(2026, 1, 2, 0, 0, 0)) == 3

    with pytest.raises(DataValidationError):
        repos.event.delete_before(cutoff, batch_size=0)
    with pytest.raises(DataValidationError):
        repos.event.delete_before(cutoff, batch_size=MAX_BATCH_SIZE + 1)

    # 分批删除：每批最多 batch_size，直到返回 0
    assert repos.event.delete_before(cutoff, batch_size=2) == 2
    assert repos.event.count_before(cutoff) == 1
    assert repos.event.get("e1") is None
    assert repos.event.get("e2") is None
    assert repos.event.get("e3") is not None

    assert repos.event.delete_before(cutoff, batch_size=2) == 1
    assert repos.event.delete_before(cutoff, batch_size=2) == 0
    assert repos.event.count_before(cutoff) == 0
    assert repos.event.count_all() == 2
    # occurred_at == cutoff 的事件保留
    assert [e.id for e in repos.event.list().items] == ["e5", "e4"]
    # 重复执行幂等
    assert repos.event.delete_before(cutoff, batch_size=500) == 0


# ===========================================================================
# AdminUserRepository
# ===========================================================================
def test_admin_user_ensure_initial_and_update(repos: Repositories) -> None:
    assert repos.admin_user.get() is None
    assert repos.admin_user.get_by_username("admin") is None

    created = repos.admin_user.ensure_initial(
        username="admin", password_hash="hash-1", now=T0
    )
    assert created.id == ADMIN_USER_ID
    assert created.username == "admin"
    assert created.password_hash == "hash-1"
    assert created.must_change_password is True
    assert created.password_changed_at == naive(2026, 1, 2, 3, 4, 5)
    assert created.last_login_at is None
    assert created.created_at == naive(2026, 1, 2, 3, 4, 5)
    assert created.updated_at == naive(2026, 1, 2, 3, 4, 5)

    # 已存在时原样返回，不覆盖
    again = repos.admin_user.ensure_initial(
        username="other", password_hash="hash-2", must_change_password=False, now=T1
    )
    assert again == created
    assert repos.admin_user.get() == created
    assert repos.admin_user.get_by_username("admin") == created
    assert repos.admin_user.get_by_username("other") is None

    # update_last_login
    logged_in = repos.admin_user.update_last_login(ADMIN_USER_ID, T2)
    assert logged_in.last_login_at == naive(2026, 1, 2, 5, 0, 0)
    assert logged_in.updated_at == naive(2026, 1, 2, 5, 0, 0)
    assert logged_in.password_hash == "hash-1"
    assert logged_in.must_change_password is True

    # update_password：清 must_change_password、更新 password_changed_at/updated_at
    changed = repos.admin_user.update_password(ADMIN_USER_ID, "hash-new", T3)
    assert changed.password_hash == "hash-new"
    assert changed.must_change_password is False
    assert changed.password_changed_at == naive(2026, 1, 2, 6, 0, 0)
    assert changed.updated_at == naive(2026, 1, 2, 6, 0, 0)
    assert changed.last_login_at == naive(2026, 1, 2, 5, 0, 0)

    with pytest.raises(NotFoundError):
        repos.admin_user.update_password(999, "hash", T4)
    with pytest.raises(NotFoundError):
        repos.admin_user.update_last_login(999, T4)
    with pytest.raises(DataValidationError):
        repos.admin_user.update_password(ADMIN_USER_ID, "", T4)
    # 失败不改变已有数据
    assert repos.admin_user.get().password_hash == "hash-new"  # type: ignore[union-attr]


def test_admin_user_ensure_initial_validation_and_optional_flag(repos: Repositories) -> None:
    for username, password_hash in [("", "h"), ("   ", "h"), ("admin", "")]:
        with pytest.raises(DataValidationError):
            repos.admin_user.ensure_initial(
                username=username, password_hash=password_hash, now=T0
            )
    assert repos.admin_user.get() is None

    created = repos.admin_user.ensure_initial(
        username="admin", password_hash="h", must_change_password=False, now=T0
    )
    assert created.must_change_password is False
    # 单管理员约束：即使换用户名也不会创建第二行
    second = repos.admin_user.ensure_initial(
        username="admin2", password_hash="h2", now=T1
    )
    assert second.username == "admin"
    assert repos.admin_user.get_by_username("admin2") is None


# ===========================================================================
# AdminSessionRepository
# ===========================================================================
def _ensure_admin(repos: Repositories) -> None:
    repos.admin_user.ensure_initial(username="admin", password_hash="h", now=T0)


def test_admin_session_create_get_update_revoke(repos: Repositories) -> None:
    _ensure_admin(repos)
    created = repos.admin_session.create(
        session_id="s1", admin_id=ADMIN_USER_ID, created_at=T0, expires_at=T5
    )
    assert created.id == "s1"
    assert created.admin_id == ADMIN_USER_ID
    assert created.created_at == naive(2026, 1, 2, 3, 4, 5)
    assert created.expires_at == naive(2026, 1, 2, 8, 0, 0)
    assert created.last_seen_at == naive(2026, 1, 2, 3, 4, 5)
    assert created.revoked_at is None
    assert repos.admin_session.get("s1") == created
    assert repos.admin_session.get("missing") is None

    # 自定义 last_seen_at 与带时区时间归一化
    plus8 = timezone(timedelta(hours=8))
    created2 = repos.admin_session.create(
        session_id="s2",
        admin_id=ADMIN_USER_ID,
        created_at=datetime(2026, 1, 2, 12, 0, 0, tzinfo=plus8),
        expires_at=datetime(2026, 1, 2, 20, 0, 0, tzinfo=plus8),
        last_seen_at=datetime(2026, 1, 2, 13, 0, 0, tzinfo=plus8),
    )
    assert created2.created_at == naive(2026, 1, 2, 4, 0, 0)
    assert created2.expires_at == naive(2026, 1, 2, 12, 0, 0)
    assert created2.last_seen_at == naive(2026, 1, 2, 5, 0, 0)

    # update_last_seen
    assert repos.admin_session.update_last_seen("s1", T1) is True
    assert repos.admin_session.get("s1").last_seen_at == naive(2026, 1, 2, 4, 0, 0)  # type: ignore[union-attr]
    assert repos.admin_session.update_last_seen("missing", T1) is False

    # revoke 幂等：不覆盖首次 revoked_at
    assert repos.admin_session.revoke("s1", T2) is True
    assert repos.admin_session.get("s1").revoked_at == naive(2026, 1, 2, 5, 0, 0)  # type: ignore[union-attr]
    assert repos.admin_session.revoke("s1", T4) is True
    assert repos.admin_session.get("s1").revoked_at == naive(2026, 1, 2, 5, 0, 0)  # type: ignore[union-attr]
    assert repos.admin_session.revoke("missing", T2) is False


def test_admin_session_create_validation(repos: Repositories) -> None:
    with pytest.raises(NotFoundError):
        repos.admin_session.create(
            session_id="s1", admin_id=ADMIN_USER_ID, created_at=T0, expires_at=T5
        )
    _ensure_admin(repos)
    repos.admin_session.create(
        session_id="s1", admin_id=ADMIN_USER_ID, created_at=T0, expires_at=T5
    )

    with pytest.raises(ConflictError, match="会话"):
        repos.admin_session.create(
            session_id="s1", admin_id=ADMIN_USER_ID, created_at=T1, expires_at=T5
        )
    for sid, created, expires in [
        ("", T0, T5),
        ("s2", T1, T1),
        ("s3", T1, T0),
    ]:
        with pytest.raises(DataValidationError):
            repos.admin_session.create(
                session_id=sid, admin_id=ADMIN_USER_ID, created_at=created, expires_at=expires
            )
    with pytest.raises(NotFoundError):
        repos.admin_session.create(
            session_id="s4", admin_id=999, created_at=T0, expires_at=T5
        )
    assert repos.admin_session.get("s2") is None


def test_admin_session_revoke_all_for_admin(repos: Repositories) -> None:
    _ensure_admin(repos)
    for sid in ("s1", "s2", "s3"):
        repos.admin_session.create(
            session_id=sid, admin_id=ADMIN_USER_ID, created_at=T0, expires_at=T5
        )
    assert repos.admin_session.revoke("s1", T1) is True

    # 排除当前会话 s2，仅撤销未撤销的 s3
    assert repos.admin_session.revoke_all_for_admin(
        ADMIN_USER_ID, T2, exclude_session_id="s2"
    ) == 1
    assert repos.admin_session.get("s1").revoked_at == naive(2026, 1, 2, 4, 0, 0)  # type: ignore[union-attr]
    assert repos.admin_session.get("s2").revoked_at is None  # type: ignore[union-attr]
    assert repos.admin_session.get("s3").revoked_at == naive(2026, 1, 2, 5, 0, 0)  # type: ignore[union-attr]

    # 不排除时撤销剩余会话 s2（s1/s3 已撤销不覆盖、不计数）
    assert repos.admin_session.revoke_all_for_admin(ADMIN_USER_ID, T3) == 1
    assert repos.admin_session.get("s1").revoked_at == naive(2026, 1, 2, 4, 0, 0)  # type: ignore[union-attr]
    assert repos.admin_session.get("s2").revoked_at == naive(2026, 1, 2, 6, 0, 0)  # type: ignore[union-attr]
    assert repos.admin_session.get("s3").revoked_at == naive(2026, 1, 2, 5, 0, 0)  # type: ignore[union-attr]

    # 再次调用无未撤销会话，返回 0；不存在的管理员返回 0
    assert repos.admin_session.revoke_all_for_admin(ADMIN_USER_ID, T4) == 0
    assert repos.admin_session.revoke_all_for_admin(999, T4) == 0


def test_admin_session_delete_expired(repos: Repositories) -> None:
    _ensure_admin(repos)
    cutoff = utc(2026, 1, 10, 0, 0, 0)
    # s1: expires < cutoff -> 删除
    repos.admin_session.create(
        session_id="s1", admin_id=ADMIN_USER_ID,
        created_at=utc(2026, 1, 1, 0, 0, 0), expires_at=utc(2026, 1, 5, 0, 0, 0),
    )
    # s2: expires == cutoff（不删）
    repos.admin_session.create(
        session_id="s2", admin_id=ADMIN_USER_ID,
        created_at=utc(2026, 1, 1, 0, 0, 0), expires_at=cutoff,
    )
    # s3: expires 未到但 revoked_at < cutoff -> 删除
    repos.admin_session.create(
        session_id="s3", admin_id=ADMIN_USER_ID,
        created_at=utc(2026, 1, 1, 0, 0, 0), expires_at=utc(2026, 2, 1, 0, 0, 0),
    )
    repos.admin_session.revoke("s3", utc(2026, 1, 9, 0, 0, 0))
    # s4: expires 未到且 revoked_at == cutoff -> 保留
    repos.admin_session.create(
        session_id="s4", admin_id=ADMIN_USER_ID,
        created_at=utc(2026, 1, 1, 0, 0, 0), expires_at=utc(2026, 2, 1, 0, 0, 0),
    )
    repos.admin_session.revoke("s4", cutoff)
    # s5: 仍有效 -> 保留
    repos.admin_session.create(
        session_id="s5", admin_id=ADMIN_USER_ID,
        created_at=utc(2026, 1, 1, 0, 0, 0), expires_at=utc(2026, 2, 1, 0, 0, 0),
    )
    # s6: 更早过期，用于测试批量
    repos.admin_session.create(
        session_id="s6", admin_id=ADMIN_USER_ID,
        created_at=utc(2026, 1, 1, 0, 0, 0), expires_at=utc(2026, 1, 2, 0, 0, 0),
    )

    with pytest.raises(DataValidationError):
        repos.admin_session.delete_expired(cutoff, batch_size=0)
    with pytest.raises(DataValidationError):
        repos.admin_session.delete_expired(cutoff, batch_size=MAX_BATCH_SIZE + 1)

    # 按 expires_at 升序分批：s6、s1 先删
    assert repos.admin_session.delete_expired(cutoff, batch_size=2) == 2
    assert repos.admin_session.get("s6") is None
    assert repos.admin_session.get("s1") is None
    assert repos.admin_session.get("s3") is not None

    assert repos.admin_session.delete_expired(cutoff, batch_size=2) == 1
    assert repos.admin_session.get("s3") is None
    remaining = [
        sid for sid in ("s2", "s4", "s5")
        if repos.admin_session.get(sid) is not None
    ]
    assert remaining == ["s2", "s4", "s5"]
    # 幂等
    assert repos.admin_session.delete_expired(cutoff, batch_size=2) == 0
    # aware / naive cutoff 等价
    assert repos.admin_session.delete_expired(naive(2026, 1, 10, 0, 0, 0)) == 0


def test_repositories_container_exposes_all(database: object) -> None:
    built = create_repositories(database)  # type: ignore[arg-type]
    assert isinstance(built.person, PersonRepository)
    assert isinstance(built.face_template, FaceTemplateRepository)
    assert isinstance(built.admin_session, object)
    assert isinstance(built.admin_user, object)
    assert isinstance(built.event, object)
    assert isinstance(built.gallery_state, object)
    # 公共异常继承关系
    assert issubclass(ConflictError, RepositoryError)
    assert issubclass(NotFoundError, RepositoryError)
    assert issubclass(DataValidationError, RepositoryError)
    # UNSET 为哨兵单例；每次工厂调用返回独立容器
    assert repr(UNSET) == "UNSET"
    assert built.person is not create_repositories(database).person  # type: ignore[arg-type]
