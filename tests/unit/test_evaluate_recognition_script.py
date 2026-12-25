"""``scripts/evaluate_recognition.py`` 单元测试（纯逻辑，不加载真实权重/不读 LFW）。

通过 ``importlib`` 直接加载脚本模块，覆盖：LFW pairs 解析、阈值曲线与 EER、
10 折交叉验证、开放集确定性切分与哈希、匹配/推荐阈值、双口径提取、
性能基准统计与 CLI 参数规范化。
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from face_access.application.ports import FaceDetection
from face_access.domain.quality import QualityThresholds

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "evaluate_recognition.py"


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location(
        "evaluate_recognition_script_under_test", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


evaluate = _load_script()


# ---------------------------------------------------------------------------
# 测试替身与构造辅助
# ---------------------------------------------------------------------------


def _textured_aligned() -> np.ndarray:
    yy, xx = np.mgrid[0:112, 0:112]
    pattern = ((((xx // 4) + (yy // 4)) % 2) * 255).astype(np.uint8)
    return np.stack([pattern, pattern, pattern], axis=-1)


def _flat_aligned() -> np.ndarray:
    return np.zeros((112, 112, 3), dtype=np.uint8)


def _landmarks_for(
    x1: float, y1: float, x2: float, y2: float
) -> tuple[tuple[float, float], ...]:
    width = x2 - x1
    height = y2 - y1
    cx = (x1 + x2) / 2.0
    return (
        (x1 + 0.3 * width, y1 + 0.35 * height),
        (x1 + 0.7 * width, y1 + 0.35 * height),
        (cx, y1 + 0.55 * height),
        (x1 + 0.35 * width, y1 + 0.8 * height),
        (x1 + 0.65 * width, y1 + 0.8 * height),
    )


_AUTO = object()


def _detection(
    bbox: tuple[float, float, float, float] = (50.0, 50.0, 150.0, 150.0),
    *,
    score: float = 0.9,
    landmarks: Any = _AUTO,
) -> FaceDetection:
    if landmarks is _AUTO:
        x1, y1, x2, y2 = bbox
        landmarks = _landmarks_for(x1, y1, x2, y2)
    return FaceDetection(bbox=bbox, score=score, landmarks=landmarks)


class _FakeDetector:
    def __init__(self, batches: list[list[FaceDetection]] | None = None, *,
                 default: list[FaceDetection] | None = None) -> None:
        self._batches = list(batches or [])
        self._default = list(default or [])
        self.calls = 0

    def detect(self, image: Any) -> list[FaceDetection]:
        self.calls += 1
        if self._batches:
            return list(self._batches.pop(0))
        return list(self._default)


class _FakeAligner:
    def __init__(self, result: np.ndarray | None = None, *, enabled: bool = True) -> None:
        self._result = result
        self._enabled = enabled
        self.calls = 0
        self.points: list[np.ndarray | None] = []

    def align(self, image: Any, landmarks: Any) -> np.ndarray | None:
        self.calls += 1
        self.points.append(
            None if landmarks is None else np.asarray(landmarks, dtype=np.float64)
        )
        if not self._enabled:
            return None
        if self._result is not None:
            return self._result.copy()
        return _textured_aligned()


class _FakeEmbedder:
    def __init__(
        self,
        vector: Any = None,
        *,
        dim: int = 4,
        error: BaseException | None = None,
    ) -> None:
        self._vector = np.asarray(
            [1.0, 0.0, 0.0, 0.0] if vector is None else vector, dtype=np.float32
        )
        self.dim = dim
        self._error = error
        self.calls = 0

    def embed(self, aligned: Any) -> np.ndarray:
        self.calls += 1
        if self._error is not None:
            raise self._error
        return self._vector.copy()


_QUALITY = QualityThresholds(
    min_face_size_px=40.0,
    min_face_ratio=0.1,
    min_det_score=0.5,
    min_blur_score=10.0,
)


def _frame(height: int = 200, width: int = 200) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def _make_identity_dir(root: Path, identity: str, count: int, ext: str = ".jpg") -> list[str]:
    directory = root / identity
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for index in range(1, count + 1):
        filename = f"{identity}_{index:03d}{ext}"
        (directory / filename).write_bytes(b"placeholder")
        paths.append(f"{identity}/{filename}")
    return paths


# ---------------------------------------------------------------------------
# LFW pairs 解析
# ---------------------------------------------------------------------------


def test_parse_lfw_pairs_header_folds_and_paths() -> None:
    # 头部 "2 2"：2 折，每折每类 2 对；每折连续 2*2=4 行（前 2 行同人、后 2 行异人）。
    text = "\n".join(
        [
            "2 2",
            "Alice 1 2",
            "Alice 3 4",
            "Bob 1 Alice 1",
            "Bob 1 Alice 2",
            "Alice 5 6",
            "Alice 7 8",
            "Bob 2 Alice 3",
            "Bob 2 Alice 4",
        ]
    )
    parsed = evaluate.parse_lfw_pairs(text)
    assert parsed.fold_count == 2
    assert len(parsed.pairs) == 8
    first = parsed.pairs[0]
    assert first.image_a == "Alice/Alice_0001.jpg"
    assert first.image_b == "Alice/Alice_0002.jpg"
    assert first.same_person is True
    assert first.fold == 1
    cross = parsed.pairs[2]
    assert cross.image_a == "Bob/Bob_0001.jpg"
    assert cross.image_b == "Alice/Alice_0001.jpg"
    assert cross.same_person is False
    assert cross.fold == 1
    second_fold_pair = parsed.pairs[4]
    assert second_fold_pair.same_person is True
    assert second_fold_pair.fold == 2
    assert [pair.fold for pair in parsed.pairs] == [1, 1, 1, 1, 2, 2, 2, 2]


def test_parse_lfw_pairs_blocks_folds_like_standard_layout() -> None:
    # 回归：标准 pairs.txt 每折连续 per_fold 同人 + per_fold 异人。
    # 10 折、每折每类 1 对，共 20 行；每折应恰含 1 同人 + 1 异人且折号按块递增 1..10。
    rows = ["10 1"]
    for fold in range(1, 11):
        rows.append(f"Same{fold} 1 2")
        rows.append(f"Same{fold} 1 Other{fold} 1")
    parsed = evaluate.parse_lfw_pairs("\n".join(rows))
    assert parsed.fold_count == 10
    assert len(parsed.pairs) == 20
    assert [pair.fold for pair in parsed.pairs] == [f for f in range(1, 11) for _ in (0, 1)]
    for fold in range(1, 11):
        same_pair = parsed.pairs[(fold - 1) * 2]
        diff_pair = parsed.pairs[(fold - 1) * 2 + 1]
        assert same_pair.same_person is True and same_pair.fold == fold
        assert diff_pair.same_person is False and diff_pair.fold == fold


def test_parse_lfw_pairs_defaults_to_ten_folds_without_header() -> None:
    parsed = evaluate.parse_lfw_pairs("Alice 1 2\nAlice 1 3\nBob 1 Alice 1\n")
    assert parsed.fold_count == 10
    assert [pair.fold for pair in parsed.pairs] == [1, 1, 1]
    assert parsed.pairs[2].same_person is False


def test_parse_lfw_pairs_ignores_blank_lines_and_counts_physical_lines() -> None:
    text = "\n\nAlice 1 2\n\n   \nBob 1 x\n"
    with pytest.raises(evaluate.EvaluationError) as exc_info:
        evaluate.parse_lfw_pairs(text)
    message = str(exc_info.value)
    assert "第 6 行" in message
    assert "Bob" not in message


def test_parse_lfw_pairs_rejects_invalid_rows() -> None:
    with pytest.raises(evaluate.EvaluationError) as exc_info:
        evaluate.parse_lfw_pairs("Alice 1 2 3 4\n")
    assert "第 1 行" in str(exc_info.value)
    assert "列" in str(exc_info.value)

    with pytest.raises(evaluate.EvaluationError) as exc_info:
        evaluate.parse_lfw_pairs("Alice 2 2\n")
    assert "第 1 行" in str(exc_info.value)
    assert "相同" in str(exc_info.value)

    with pytest.raises(evaluate.EvaluationError) as exc_info:
        evaluate.parse_lfw_pairs("../evil 1 2\n")
    assert "第 1 行" in str(exc_info.value)
    assert "evil" not in str(exc_info.value)

    with pytest.raises(evaluate.EvaluationError):
        evaluate.parse_lfw_pairs("Alice 0 2\n")
    with pytest.raises(evaluate.EvaluationError):
        evaluate.parse_lfw_pairs("Alice 1 2\nBob 1 2 Alice 3\n")


def test_parse_lfw_pairs_empty_and_header_only() -> None:
    assert evaluate.parse_lfw_pairs("").pairs == ()
    assert evaluate.parse_lfw_pairs("\n   \n").pairs == ()
    header_only = evaluate.parse_lfw_pairs("10 300\n")
    assert header_only.pairs == ()
    assert header_only.fold_count == 10


# ---------------------------------------------------------------------------
# LFW 指标：阈值曲线、EER、最优阈值、10 折交叉验证
# ---------------------------------------------------------------------------


def test_build_threshold_grid_endpoints_step_and_extra() -> None:
    grid = evaluate.build_threshold_grid(0.05)
    assert grid[0] == 0.0
    assert grid[-1] == 1.0
    assert len(grid) == 21
    assert 0.5 in grid

    coarse = evaluate.build_threshold_grid(0.3)
    assert coarse == pytest.approx((0.0, 0.3, 0.6, 0.9, 1.0))

    with_extra = evaluate.build_threshold_grid(0.25, extra=(0.47, 0.5))
    assert with_extra == tuple(sorted(with_extra))
    assert any(abs(value - 0.47) < 1e-9 for value in with_extra)
    assert sum(1 for value in with_extra if abs(value - 0.5) < 1e-9) == 1

    for bad in (0.0, -0.1, 1.5, float("nan"), 0.0001, True):
        with pytest.raises(ValueError):
            evaluate.build_threshold_grid(bad)


def test_verify_metrics_at_threshold_tar_far_frr() -> None:
    metrics = evaluate.verify_metrics_at_threshold([0.9, 0.6, 0.3], [0.8, 0.5, 0.2], 0.55)
    assert metrics.correct == 4
    assert metrics.total == 6
    assert metrics.accuracy == pytest.approx(4 / 6)
    assert metrics.tar == pytest.approx(2 / 3)
    assert metrics.frr == pytest.approx(1 / 3)
    assert metrics.far == pytest.approx(1 / 3)

    at_zero = evaluate.verify_metrics_at_threshold([0.9, 0.3], [0.8, 0.2], 0.0)
    assert at_zero.tar == 1.0
    assert at_zero.far == 1.0
    assert at_zero.frr == 0.0

    empty = evaluate.verify_metrics_at_threshold([], [], 0.5)
    assert empty.total == 0
    assert empty.accuracy == 0.0
    assert empty.tar == 0.0
    assert empty.far == 0.0
    assert empty.frr == 0.0


def test_compute_eer_interpolates_between_thresholds() -> None:
    # 完全可分：阈值 0.8 处 FAR=FRR=0。
    separable = evaluate.compute_eer([0.8, 0.9], [0.1, 0.2])
    assert separable is not None
    assert separable.eer == pytest.approx(0.0)
    assert separable.threshold == pytest.approx(0.8)
    assert separable.far == pytest.approx(0.0)
    assert separable.frr == pytest.approx(0.0)

    # 跨阈值点插值：0.9 处 gap=-0.5，0.8 处 gap=+0.5，交点 0.85 处 EER=0.5。
    result = evaluate.compute_eer([0.9, 0.7], [0.8])
    assert result is not None
    assert result.eer == pytest.approx(0.5)
    assert result.threshold == pytest.approx(0.85)
    assert result.far == pytest.approx(result.eer)
    assert result.frr == pytest.approx(result.eer)

    overlapping = evaluate.compute_eer([0.5], [0.5])
    assert overlapping is not None
    assert overlapping.eer == pytest.approx(0.5)
    assert overlapping.threshold == pytest.approx(0.5)

    assert evaluate.compute_eer([], [0.1]) is None
    assert evaluate.compute_eer([0.9], []) is None

    # 边界说明：compute_eer 只在 gap <= 1e-12 时走精确相等分支，prev_gap ∈ (-1e-12, 0)
    # 会按线性插值处理。因 gap = far - frr = a/D - b/S，任意非零 gap 满足
    # |gap| >= 1/(D·S)，公开接口下需构造 D·S > 1e12 对样本才能触发该区间，
    # 合理规模的单元测试无法覆盖；该边界由上述实现条件保证。


def test_select_best_threshold_and_tie_prefers_larger() -> None:
    assert evaluate.select_best_threshold([0.9, 0.6], [0.5, 0.2]) == pytest.approx(0.6)
    # 阈值 0.9 与 0.5 的准确率均为 2/3，并列时取较大阈值。
    assert evaluate.select_best_threshold([0.9, 0.5], [0.5]) == pytest.approx(0.9)
    assert evaluate.select_best_threshold([], []) is None


def test_cross_validate_folds_selects_threshold_on_other_folds() -> None:
    fold_scores = {
        1: ([0.9], [0.1]),
        2: ([0.4], [0.6]),
    }
    result = evaluate.cross_validate_folds(fold_scores)
    assert [fold.fold for fold in result.folds] == [1, 2]
    assert result.folds[0].threshold == pytest.approx(0.4)
    assert result.folds[0].accuracy == pytest.approx(1.0)
    assert result.folds[0].training_pairs == 2
    assert result.folds[1].threshold == pytest.approx(0.9)
    assert result.folds[1].accuracy == pytest.approx(0.5)
    assert result.pooled_correct == 3
    assert result.pooled_total == 4
    assert result.pooled_accuracy == pytest.approx(0.75)
    assert result.mean_fold_accuracy == pytest.approx(0.75)

    empty = evaluate.cross_validate_folds({1: ([], [])})
    assert empty.folds[0].threshold is None
    assert empty.folds[0].accuracy is None
    assert empty.pooled_accuracy is None
    assert empty.mean_fold_accuracy is None


def test_evaluate_lfw_pairs_report_fields() -> None:
    pairs = [
        evaluate.LfwPair("a/a_0001.jpg", "a/a_0002.jpg", True, 1),
        evaluate.LfwPair("a/a_0003.jpg", "a/a_0004.jpg", True, 1),
        evaluate.LfwPair("a/a_0001.jpg", "b/b_0001.jpg", False, 1),
        evaluate.LfwPair("a/a_0002.jpg", "b/b_0002.jpg", False, 2),
    ]
    pair_results = [
        (pairs[0], 0.8),
        (pairs[1], None),
        (pairs[2], 0.2),
        (pairs[3], 0.6),
    ]
    report = evaluate.evaluate_lfw_pairs(
        pair_results, config_threshold=0.47, threshold_step=0.3, fold_count=2
    )
    assert report.pairs_total == 4
    assert report.scorable_pairs == 3
    assert report.unscorable_pairs == 1
    assert report.same_total == 2
    assert report.diff_total == 2
    assert report.scorable_same == 1
    assert report.scorable_diff == 2
    assert report.config_metrics.total == 3
    assert report.config_metrics.correct == 2
    assert report.config_metrics.tar == pytest.approx(1.0)
    assert report.config_metrics.far == pytest.approx(0.5)
    assert report.config_metrics.frr == pytest.approx(0.0)
    thresholds = [point.threshold for point in report.curve]
    assert thresholds == sorted(thresholds)
    assert any(abs(value - 0.47) < 1e-9 for value in thresholds)
    assert report.cv.pooled_total == 3
    assert report.cv.pooled_correct == 3
    assert report.cv.pooled_accuracy == pytest.approx(1.0)
    assert report.eer is not None


def test_cosine_similarity_and_score_lfw_pairs() -> None:
    unit = np.array([1.0, 0.0])
    assert evaluate.cosine_similarity(unit, np.array([1.0, 0.0])) == pytest.approx(1.0)
    assert evaluate.cosine_similarity(unit, np.array([-2.0, 0.0])) == pytest.approx(-1.0)
    assert evaluate.cosine_similarity(unit, np.array([0.0, 3.0])) == pytest.approx(0.0)

    with pytest.raises(ValueError):
        evaluate.cosine_similarity(np.array([1.0, 0.0]), np.array([1.0]))
    with pytest.raises(ValueError):
        evaluate.cosine_similarity(np.array([0.0, 0.0]), np.array([1.0, 0.0]))
    with pytest.raises(ValueError):
        evaluate.cosine_similarity(np.array([float("nan"), 0.0]), np.array([1.0, 0.0]))

    pairs = [
        evaluate.LfwPair("a/a_0001.jpg", "a/a_0002.jpg", True, 1),
        evaluate.LfwPair("a/a_0001.jpg", "b/b_0001.jpg", False, 1),
        evaluate.LfwPair("a/a_0002.jpg", "b/b_0002.jpg", False, 1),
    ]
    embeddings: dict[str, np.ndarray | None] = {
        "a/a_0001.jpg": np.array([1.0, 0.0], dtype=np.float32),
        "a/a_0002.jpg": np.array([1.0, 0.0], dtype=np.float32),
        "b/b_0001.jpg": np.array([0.0, 1.0], dtype=np.float32),
        "b/b_0002.jpg": None,
    }
    scored = evaluate.score_lfw_pairs(pairs, embeddings)
    assert scored[0][1] == pytest.approx(1.0)
    assert scored[1][1] == pytest.approx(0.0)
    assert scored[2][1] is None

# ---------------------------------------------------------------------------
# 开放集：目录扫描、确定性切分与切分哈希
# ---------------------------------------------------------------------------


def test_scan_identity_directories_filters_extensions_and_errors(tmp_path: Path) -> None:
    (tmp_path / "alice").mkdir()
    (tmp_path / "alice" / "b.JPG").write_bytes(b"x")
    (tmp_path / "alice" / "a.jpeg").write_bytes(b"x")
    (tmp_path / "alice" / "notes.txt").write_bytes(b"x")
    (tmp_path / "bob").mkdir()
    (tmp_path / "bob" / "x.PNG").write_bytes(b"x")
    (tmp_path / "empty_dir").mkdir()
    (tmp_path / "loose.jpg").write_bytes(b"x")

    identities = evaluate.scan_identity_directories(tmp_path)
    assert [(item.identity, item.images) for item in identities] == [
        ("alice", ("alice/a.jpeg", "alice/b.JPG")),
        ("bob", ("bob/x.PNG",)),
    ]

    empty_root = tmp_path / "empty_root"
    empty_root.mkdir()
    with pytest.raises(evaluate.EvaluationError):
        evaluate.scan_identity_directories(empty_root)

    only_dirs = tmp_path / "only_dirs"
    (only_dirs / "x").mkdir(parents=True)
    with pytest.raises(evaluate.EvaluationError):
        evaluate.scan_identity_directories(only_dirs)

    with pytest.raises(evaluate.EvaluationError):
        evaluate.scan_identity_directories(tmp_path / "does_not_exist")


def test_build_open_set_split_is_deterministic_and_hashed(tmp_path: Path) -> None:
    _make_identity_dir(tmp_path, "alice", 4)
    _make_identity_dir(tmp_path, "bob", 3)
    _make_identity_dir(tmp_path, "carol", 2)
    _make_identity_dir(tmp_path, "dave", 1)

    split = evaluate.build_open_set_split(
        tmp_path, min_images=3, register_count=1, seed=42, stranger_count=5
    )
    assert split.total_identities == 4
    assert split.candidate_identities == 2
    assert split.eligible_identities == 2
    assert split.excluded_candidates == 0
    assert split.selected_identities == ("alice", "bob")
    assert split.unregistered_identities == 2
    assert len(split.register_paths) == 2
    assert len(split.genuine_paths) == 5
    assert len(split.stranger_paths) == 3
    assert split.stranger_identity_count == 2
    assert split.stranger_shortfall == 2
    assert split.register_paths == tuple(sorted(split.register_paths))
    assert split.genuine_paths == tuple(sorted(split.genuine_paths))
    assert split.stranger_paths == tuple(sorted(split.stranger_paths))
    registered_or_genuine = set(split.register_paths) | set(split.genuine_paths)
    assert all("alice/" in path or "bob/" in path for path in registered_or_genuine)
    assert all("carol/" in path or "dave/" in path for path in split.stranger_paths)
    assert not (registered_or_genuine & set(split.stranger_paths))

    # 每条 entry 恰好出现一次，角色与路径列表一致。
    paths = [entry.relative_path for entry in split.entries]
    assert len(paths) == len(set(paths)) == 10
    roles = {(entry.relative_path, entry.role) for entry in split.entries}
    assert {(path, evaluate.ROLE_REGISTER) for path in split.register_paths} <= roles
    assert {(path, evaluate.ROLE_GENUINE) for path in split.genuine_paths} <= roles
    assert {(path, evaluate.ROLE_STRANGER) for path in split.stranger_paths} <= roles

    again = evaluate.build_open_set_split(
        tmp_path, min_images=3, register_count=1, seed=42, stranger_count=5
    )
    assert again == split
    assert len(split.split_hash) == 12
    int(split.split_hash, 16)

    other_seed = evaluate.build_open_set_split(
        tmp_path, min_images=3, register_count=1, seed=43, stranger_count=5
    )
    assert other_seed.split_hash != split.split_hash

    # 独立复算哈希：canonical JSON sha256 前 12 位。
    payload = {
        "mode": "open-set",
        "seed": 42,
        "min_images": 3,
        "register_count": 1,
        "max_identities": None,
        "stranger_count": 5,
        "register": sorted(split.register_paths),
        "genuine_queries": sorted(split.genuine_paths),
        "stranger_queries": sorted(split.stranger_paths),
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    expected_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    assert split.split_hash == expected_hash

    # 路径顺序不应影响哈希。
    reversed_hash = evaluate.compute_split_hash(
        seed=42,
        min_images=3,
        register_count=1,
        max_identities=None,
        stranger_count=5,
        register_paths=tuple(reversed(split.register_paths)),
        genuine_paths=tuple(reversed(split.genuine_paths)),
        stranger_paths=tuple(reversed(split.stranger_paths)),
    )
    assert reversed_hash == split.split_hash


def test_build_open_set_split_stranger_sampling_first_pass_then_extra(tmp_path: Path) -> None:
    _make_identity_dir(tmp_path, "reg", 5)
    _make_identity_dir(tmp_path, "u1", 3)
    _make_identity_dir(tmp_path, "u2", 2)
    _make_identity_dir(tmp_path, "u3", 3)

    # min_images=4：u1/u2/u3 非候选身份，全部图片成为陌生人来源（共 8 张）。
    base = dict(min_images=4, register_count=1, seed=42)
    four = evaluate.build_open_set_split(tmp_path, stranger_count=4, **base)
    assert four.selected_identities == ("reg",)
    assert len(four.stranger_paths) == 4
    assert four.stranger_identity_count == 3
    assert four.stranger_shortfall == 0
    assert len(set(four.stranger_paths)) == 4
    per_identity: dict[str, int] = {}
    for path in four.stranger_paths:
        per_identity[path.split("/")[0]] = per_identity.get(path.split("/")[0], 0) + 1
    assert sorted(per_identity.values()) == [1, 1, 2]

    two = evaluate.build_open_set_split(tmp_path, stranger_count=2, **base)
    assert len(two.stranger_paths) == 2
    assert two.stranger_identity_count == 2

    many = evaluate.build_open_set_split(tmp_path, stranger_count=100, **base)
    assert len(many.stranger_paths) == 8
    assert len(set(many.stranger_paths)) == 8
    assert many.stranger_identity_count == 3
    assert many.stranger_shortfall == 92

    zero = evaluate.build_open_set_split(tmp_path, stranger_count=0, **base)
    assert zero.stranger_paths == ()
    assert zero.stranger_identity_count == 0
    assert zero.stranger_shortfall == 0


def test_build_open_set_split_excluded_candidates_and_max_identities(tmp_path: Path) -> None:
    _make_identity_dir(tmp_path, "a", 4)
    _make_identity_dir(tmp_path, "b", 2)
    _make_identity_dir(tmp_path, "c", 3)

    split = evaluate.build_open_set_split(
        tmp_path, min_images=2, register_count=2, seed=7, stranger_count=10
    )
    assert split.candidate_identities == 3
    assert split.eligible_identities == 2
    assert split.excluded_candidates == 1
    assert split.selected_identities == ("a", "c")
    assert set(split.stranger_paths) == {"b/b_001.jpg", "b/b_002.jpg"}
    assert len(split.register_paths) == 4
    # a 剩 2 张（4-2），c 剩 1 张（3-2）。
    assert len(split.genuine_paths) == 3
    assert sum(1 for path in split.genuine_paths if path.startswith("a/")) == 2
    assert sum(1 for path in split.genuine_paths if path.startswith("c/")) == 1

    limited = evaluate.build_open_set_split(
        tmp_path, min_images=2, register_count=1, max_identities=1, seed=7, stranger_count=100
    )
    assert len(limited.selected_identities) == 1
    assert limited.unregistered_identities == 2
    selected = limited.selected_identities[0]
    assert all(not path.startswith(f"{selected}/") for path in limited.stranger_paths)
    selected_image_count = {"a": 4, "b": 2, "c": 3}[selected]
    assert len(limited.stranger_paths) == 9 - selected_image_count


def test_build_open_set_split_validates_options(tmp_path: Path) -> None:
    _make_identity_dir(tmp_path, "alice", 3)

    for kwargs in (
        {"register_count": 0},
        {"register_count": True},
        {"max_identities": 0},
        {"stranger_count": -1},
        {"min_images": 0},
        {"seed": True},
    ):
        with pytest.raises(evaluate.EvaluationError):
            evaluate.build_open_set_split(tmp_path, **kwargs)

    with pytest.raises(evaluate.EvaluationError) as exc_info:
        evaluate.build_open_set_split(tmp_path, min_images=3, register_count=3)
    assert "候选身份" in str(exc_info.value)


def test_scan_all_images_recursive_sorted_and_posix(tmp_path: Path) -> None:
    (tmp_path / "x" / "sub").mkdir(parents=True)
    (tmp_path / "x" / "sub" / "b.JPG").write_bytes(b"x")
    (tmp_path / "x" / "a.png").write_bytes(b"x")
    (tmp_path / "c.webp").write_bytes(b"x")
    (tmp_path / "ignore.txt").write_bytes(b"x")

    assert evaluate.scan_all_images(tmp_path) == ("c.webp", "x/a.png", "x/sub/b.JPG")

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(evaluate.EvaluationError):
        evaluate.scan_all_images(empty)


# ---------------------------------------------------------------------------
# 底库匹配与开放集指标
# ---------------------------------------------------------------------------


def test_gallery_index_match_query_top1_top2_and_errors() -> None:
    index = evaluate.build_gallery_index(
        [
            np.array([1.0, 0.0, 0.0]),
            np.array([0.8, 0.6, 0.0]),
            np.array([0.0, 1.0, 0.0]),
        ],
        ["A", "A", "B"],
    )
    assert index.person_ids == ("A", "A", "B")

    match = evaluate.match_query(index, np.array([1.0, 0.0, 0.0]))
    assert match.top1_person == "A"
    assert match.top1_score == pytest.approx(1.0)
    assert match.top2_person == "B"
    assert match.top2_score == pytest.approx(0.0)
    assert match.person_scores["A"] == pytest.approx(1.0)
    assert match.person_scores["B"] == pytest.approx(0.0)

    second = evaluate.match_query(index, np.array([0.0, 1.0, 0.0]))
    assert second.top1_person == "B"
    assert second.top1_score == pytest.approx(1.0)
    assert second.top2_person == "A"
    assert second.top2_score == pytest.approx(0.6)

    single = evaluate.build_gallery_index([np.array([1.0, 0.0])], ["only"])
    single_match = evaluate.match_query(single, np.array([1.0, 0.0]))
    assert single_match.top1_person == "only"
    assert single_match.top2_person is None
    assert single_match.top2_score is None

    with pytest.raises(ValueError):
        evaluate.build_gallery_index([], [])
    with pytest.raises(ValueError):
        evaluate.build_gallery_index([np.array([1.0, 0.0])], ["A", "B"])
    with pytest.raises(ValueError):
        evaluate.build_gallery_index([np.array([0.0, 0.0])], ["A"])
    with pytest.raises(ValueError):
        evaluate.build_gallery_index(
            [np.array([1.0, 0.0]), np.array([1.0, 0.0, 0.0])], ["A", "B"]
        )
    with pytest.raises(ValueError):
        evaluate.match_query(index, np.array([1.0, 0.0]))
    with pytest.raises(ValueError):
        evaluate.match_query(index, np.array([0.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        evaluate.match_query(index, np.array([float("nan"), 0.0, 0.0]))


def test_open_set_metrics_at_threshold_and_rank1() -> None:
    genuine = [
        evaluate.GenuineMatch("A", "A", 0.9, 0.9),
        evaluate.GenuineMatch("B", "C", 0.7, 0.65),
        evaluate.GenuineMatch("C", "C", 0.4, 0.4),
    ]
    strangers = [
        evaluate.StrangerMatch("A", 0.8),
        evaluate.StrangerMatch("B", 0.3),
        evaluate.StrangerMatch("C", 0.2),
    ]

    point = evaluate.open_set_metrics_at_threshold(genuine, strangers, 0.5)
    assert point.tar == pytest.approx(1 / 3)
    assert point.frr == pytest.approx(2 / 3)
    assert point.far == pytest.approx(1 / 3)
    assert point.misidentification_rate == pytest.approx(1 / 3)
    assert point.correct_accepts == 1
    assert point.wrong_accepts == 1
    assert point.stranger_accepts == 1
    assert point.genuine_total == 3
    assert point.stranger_total == 3

    low = evaluate.open_set_metrics_at_threshold(genuine, strangers, 0.0)
    assert low.far == pytest.approx(1.0)
    assert low.tar == pytest.approx(2 / 3)
    assert low.misidentification_rate == pytest.approx(1 / 3)
    assert low.correct_accepts == 2
    assert low.wrong_accepts == 1
    assert low.stranger_accepts == 3

    high = evaluate.open_set_metrics_at_threshold(genuine, strangers, 1.0)
    assert high.tar == 0.0
    assert high.far == 0.0
    assert high.frr == 1.0
    assert high.misidentification_rate == 0.0

    empty = evaluate.open_set_metrics_at_threshold([], [], 0.5)
    assert empty.tar == 0.0
    assert empty.frr == 0.0
    assert empty.far == 0.0
    assert empty.misidentification_rate == 0.0

    accuracy, correct = evaluate.rank1_accuracy(genuine)
    assert accuracy == pytest.approx(2 / 3)
    assert correct == 2
    assert evaluate.rank1_accuracy([]) == (None, 0)


def test_recommend_threshold_safe_rounding_and_overlap() -> None:
    genuine = [0.80 + 0.02 * index for index in range(11)]
    safe = evaluate.recommend_threshold(genuine, [0.3])
    assert safe is not None
    assert safe.candidate_threshold == pytest.approx(0.35)
    assert safe.raw_candidate == pytest.approx(0.35)
    assert safe.max_impostor == pytest.approx(0.3)
    assert safe.genuine_p5 == pytest.approx(0.81)
    assert safe.safety_margin == pytest.approx(0.05)
    assert safe.safe is True
    assert safe.genuine_below_candidate_rate == 0.0
    assert "安全阈值" in safe.reason

    rounded = evaluate.recommend_threshold([0.9], [0.3149])
    assert rounded is not None
    assert rounded.raw_candidate == pytest.approx(0.365)
    assert rounded.candidate_threshold == pytest.approx(0.365)

    clamped = evaluate.recommend_threshold([0.9], [1.0], safety_margin=0.05)
    assert clamped is not None
    assert clamped.raw_candidate == pytest.approx(1.05)
    assert clamped.candidate_threshold == pytest.approx(1.0)
    assert clamped.safe is False

    lower_clamped = evaluate.recommend_threshold([-0.8], [-0.99], safety_margin=0.05)
    assert lower_clamped is not None
    assert lower_clamped.raw_candidate == pytest.approx(-0.94)
    assert lower_clamped.candidate_threshold == pytest.approx(-0.94)

    overlap = evaluate.recommend_threshold(
        [0.4, 0.5, 0.6, 0.7, 0.8], [0.5, 0.65], safety_margin=0.05
    )
    assert overlap is not None
    assert overlap.candidate_threshold == pytest.approx(0.7)
    assert overlap.genuine_p5 == pytest.approx(0.42)
    assert overlap.safe is False
    assert overlap.genuine_below_candidate_rate == pytest.approx(0.6)
    assert "分布重叠" in overlap.reason
    assert "优先改进注册照质量" in overlap.reason

    assert evaluate.recommend_threshold([], [0.3]) is None
    assert evaluate.recommend_threshold([0.9], []) is None


def test_percentile_and_describe_distribution() -> None:
    assert evaluate.percentile([1.0, 2.0, 3.0, 4.0], 50.0) == pytest.approx(2.5)
    assert evaluate.percentile([1.0, 2.0, 3.0, 4.0], 0.0) == pytest.approx(1.0)
    assert evaluate.percentile([1.0, 2.0, 3.0, 4.0], 100.0) == pytest.approx(4.0)
    assert evaluate.percentile([7.5], 37.0) == pytest.approx(7.5)
    for bad_q in (-1.0, 101.0, float("nan")):
        with pytest.raises(ValueError):
            evaluate.percentile([1.0, 2.0], bad_q)
    with pytest.raises(ValueError):
        evaluate.percentile([], 50.0)

    values = list(range(1, 101))
    for q in (5.0, 50.0, 95.0, 99.0):
        assert evaluate.percentile(values, q) == pytest.approx(
            float(np.percentile(values, q))
        )

    stats = evaluate.describe_distribution([0.1, 0.2, 0.3, 0.4])
    assert stats is not None
    assert stats.count == 4
    assert stats.minimum == pytest.approx(0.1)
    assert stats.maximum == pytest.approx(0.4)
    assert stats.mean == pytest.approx(0.25)
    assert stats.median == pytest.approx(0.25)
    assert stats.p5 == pytest.approx(0.115)
    assert stats.p95 == pytest.approx(0.385)
    assert stats.p99 == pytest.approx(0.397)
    assert evaluate.describe_distribution([]) is None


def _policy_split() -> Any:
    entries = (
        evaluate.SplitEntry("A/reg.jpg", "A", evaluate.ROLE_REGISTER),
        evaluate.SplitEntry("B/reg.jpg", "B", evaluate.ROLE_REGISTER),
        evaluate.SplitEntry("A/q1.jpg", "A", evaluate.ROLE_GENUINE),
        evaluate.SplitEntry("A/q2.jpg", "A", evaluate.ROLE_GENUINE),
        evaluate.SplitEntry("B/q1.jpg", "B", evaluate.ROLE_GENUINE),
        evaluate.SplitEntry("S/s1.jpg", "S", evaluate.ROLE_STRANGER),
        evaluate.SplitEntry("S/s2.jpg", "S", evaluate.ROLE_STRANGER),
    )
    return evaluate.OpenSetSplit(
        seed=42,
        min_images=2,
        register_count=1,
        max_identities=None,
        stranger_count=10,
        total_identities=3,
        candidate_identities=2,
        eligible_identities=2,
        excluded_candidates=0,
        selected_identities=("A", "B"),
        unregistered_identities=1,
        entries=entries,
        register_paths=("A/reg.jpg", "B/reg.jpg"),
        genuine_paths=("A/q1.jpg", "A/q2.jpg", "B/q1.jpg"),
        stranger_paths=("S/s1.jpg", "S/s2.jpg"),
        stranger_identity_count=1,
        stranger_shortfall=8,
        split_hash="abc123def456",
    )


def test_evaluate_open_set_policy_full_metrics() -> None:
    split = _policy_split()
    ok = evaluate._ok_outcome
    fail = evaluate._failed_outcome
    outcomes = {
        "A/reg.jpg": ok(np.array([1.0, 0.0, 0.0], dtype=np.float32), 1),
        "B/reg.jpg": fail("blurry", 1),
        "A/q1.jpg": ok(np.array([0.98, 0.2, 0.0], dtype=np.float32), 1),
        "A/q2.jpg": fail("no_face", 0),
        "B/q1.jpg": ok(np.array([0.0, 1.0, 0.0], dtype=np.float32), 1),
        "S/s1.jpg": ok(np.array([0.2, 0.98, 0.0], dtype=np.float32), 1),
        "S/s2.jpg": fail("multiple_faces", 2),
    }
    evaluation = evaluate.evaluate_open_set_policy(
        split,
        outcomes,
        policy=evaluate.POLICY_RUNTIME,
        threshold_step=0.25,
        config_threshold=0.45,
        safety_margin=0.05,
    )
    assert evaluation.policy == evaluate.POLICY_RUNTIME
    assert evaluation.total_images == 7
    assert evaluation.extracted_images == 4
    assert evaluation.coverage == pytest.approx(4 / 7)
    assert evaluation.reason_counts == (
        ("no_face", 1),
        ("multiple_faces", 1),
        ("blurry", 1),
    )
    assert evaluation.register_images_total == 2
    assert evaluation.register_images_used == 1
    assert evaluation.registered_identities_total == 2
    assert evaluation.registered_identities_with_template == 1
    assert evaluation.gallery_templates == 1
    assert evaluation.gallery_empty is False
    assert evaluation.genuine_total == 3
    assert evaluation.genuine_extracted == 2
    assert evaluation.genuine_evaluable == 1
    assert evaluation.genuine_without_template == 1
    assert evaluation.stranger_total == 2
    assert evaluation.stranger_extracted == 1
    assert evaluation.stranger_evaluated == 1
    assert evaluation.rank1_accuracy == pytest.approx(1.0)
    assert evaluation.rank1_correct == 1

    norm = math.sqrt(0.98**2 + 0.2**2)
    true_score = 0.98 / norm
    impostor_score = 0.2 / norm

    assert evaluation.genuine_distribution is not None
    assert evaluation.genuine_distribution.count == 1
    assert evaluation.genuine_distribution.minimum == pytest.approx(true_score)
    assert evaluation.impostor_distribution is not None
    assert evaluation.impostor_distribution.count == 1
    assert evaluation.impostor_distribution.maximum == pytest.approx(impostor_score)

    recommendation = evaluation.recommendation
    assert recommendation is not None
    assert recommendation.candidate_threshold == pytest.approx(
        round(impostor_score + 0.05, 3)
    )
    assert recommendation.safe is True

    thresholds = [point.threshold for point in evaluation.table]
    assert thresholds == pytest.approx([0.0, 0.25, 0.45, 0.5, 0.75, 1.0])
    assert evaluation.config_threshold == pytest.approx(0.45)
    config_point = evaluation.config_point
    assert config_point is not None
    assert config_point.threshold == pytest.approx(0.45)
    assert config_point.tar == pytest.approx(1.0)
    assert config_point.frr == pytest.approx(0.0)
    assert config_point.far == pytest.approx(0.0)
    assert config_point.misidentification_rate == pytest.approx(0.0)
    assert config_point.correct_accepts == 1
    assert config_point.stranger_accepts == 0

    recommendation_point = evaluation.recommendation_point
    assert recommendation_point is not None
    assert recommendation_point.threshold == pytest.approx(0.25)
    assert recommendation_point.tar == pytest.approx(1.0)
    assert recommendation_point.far == pytest.approx(0.0)


def test_evaluate_open_set_policy_empty_gallery() -> None:
    entries = (
        evaluate.SplitEntry("A/reg.jpg", "A", evaluate.ROLE_REGISTER),
        evaluate.SplitEntry("A/q1.jpg", "A", evaluate.ROLE_GENUINE),
        evaluate.SplitEntry("S/s1.jpg", "S", evaluate.ROLE_STRANGER),
    )
    split = evaluate.OpenSetSplit(
        seed=1,
        min_images=2,
        register_count=1,
        max_identities=None,
        stranger_count=1,
        total_identities=2,
        candidate_identities=1,
        eligible_identities=1,
        excluded_candidates=0,
        selected_identities=("A",),
        unregistered_identities=1,
        entries=entries,
        register_paths=("A/reg.jpg",),
        genuine_paths=("A/q1.jpg",),
        stranger_paths=("S/s1.jpg",),
        stranger_identity_count=1,
        stranger_shortfall=0,
        split_hash="000000000000",
    )
    unit = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    outcomes = {
        "A/reg.jpg": evaluate._failed_outcome("face_too_small", 1),
        "A/q1.jpg": evaluate._ok_outcome(unit, 1),
        "S/s1.jpg": evaluate._ok_outcome(unit, 1),
    }
    evaluation = evaluate.evaluate_open_set_policy(
        split,
        outcomes,
        policy=evaluate.POLICY_PURE,
        threshold_step=0.05,
        config_threshold=0.45,
        safety_margin=0.05,
    )
    assert evaluation.policy == evaluate.POLICY_PURE
    assert evaluation.total_images == 3
    assert evaluation.extracted_images == 2
    assert evaluation.coverage == pytest.approx(2 / 3)
    assert evaluation.reason_counts == (("face_too_small", 1),)
    assert evaluation.register_images_total == 1
    assert evaluation.register_images_used == 0
    assert evaluation.registered_identities_total == 1
    assert evaluation.registered_identities_with_template == 0
    assert evaluation.gallery_templates == 0
    assert evaluation.gallery_empty is True
    assert evaluation.genuine_total == 1
    assert evaluation.genuine_extracted == 1
    assert evaluation.genuine_evaluable == 0
    assert evaluation.genuine_without_template == 1
    assert evaluation.stranger_total == 1
    assert evaluation.stranger_extracted == 1
    assert evaluation.stranger_evaluated == 0
    assert evaluation.rank1_accuracy is None
    assert evaluation.rank1_correct == 0
    assert evaluation.config_point is None
    assert evaluation.recommendation is None
    assert evaluation.recommendation_point is None
    assert evaluation.table == ()
    assert evaluation.genuine_distribution is None
    assert evaluation.impostor_distribution is None

# ---------------------------------------------------------------------------
# 双口径提取（extract_both_faces）
# ---------------------------------------------------------------------------


def test_extract_both_faces_no_face_short_circuits() -> None:
    detector = _FakeDetector()
    aligner = _FakeAligner()
    embedder = _FakeEmbedder()
    runtime, pure = evaluate.extract_both_faces(
        _frame(), detector=detector, aligner=aligner, embedder=embedder, thresholds=_QUALITY
    )
    for outcome in (runtime, pure):
        assert outcome.ok is False
        assert outcome.reason == "no_face"
        assert outcome.face_count == 0
        assert outcome.embedding is None
    assert detector.calls == 1
    assert aligner.calls == 0
    assert embedder.calls == 0


def test_extract_both_faces_multiple_faces_runtime_rejects_pure_takes_top() -> None:
    low = _detection((50.0, 50.0, 150.0, 150.0), score=0.6)
    high = _detection((20.0, 20.0, 120.0, 120.0), score=0.9)
    detector = _FakeDetector([[low, high]])
    aligner = _FakeAligner()
    embedder = _FakeEmbedder([1.0, 0.0, 0.0, 0.0], dim=4)
    runtime, pure = evaluate.extract_both_faces(
        _frame(), detector=detector, aligner=aligner, embedder=embedder, thresholds=_QUALITY
    )
    assert runtime.ok is False
    assert runtime.reason == "multiple_faces"
    assert runtime.face_count == 2
    assert pure.ok is True
    assert pure.face_count == 2
    assert pure.embedding is not None
    assert len(aligner.points) == 1
    np.testing.assert_allclose(
        aligner.points[0], np.asarray(high.landmarks, dtype=np.float64)
    )


def test_extract_both_faces_success_normalizes_embedding() -> None:
    detection = _detection((50.0, 50.0, 150.0, 150.0), score=0.9)
    detector = _FakeDetector([[detection]])
    aligner = _FakeAligner()
    embedder = _FakeEmbedder([3.0, 4.0, 0.0, 0.0], dim=4)
    runtime, pure = evaluate.extract_both_faces(
        _frame(), detector=detector, aligner=aligner, embedder=embedder, thresholds=_QUALITY
    )
    for outcome in (runtime, pure):
        assert outcome.ok is True
        assert outcome.reason is None
        assert outcome.face_count == 1
        assert outcome.embedding is not None
        assert outcome.embedding.dtype == np.float32
        np.testing.assert_allclose(
            outcome.embedding, np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float32), atol=1e-6
        )
    assert detector.calls == 1
    assert aligner.calls == 1
    assert embedder.calls == 1


def test_extract_both_faces_runtime_quality_reasons() -> None:
    frame = _frame()
    # 低检测置信度
    runtime, pure = evaluate.extract_both_faces(
        frame,
        detector=_FakeDetector([[_detection(score=0.3)]]),
        aligner=_FakeAligner(),
        embedder=_FakeEmbedder(),
        thresholds=_QUALITY,
    )
    assert runtime.reason == "low_detection_score"
    assert runtime.face_count == 1
    assert pure.ok is True

    # 人脸尺寸过小（短边 30 < 40）
    runtime, pure = evaluate.extract_both_faces(
        frame,
        detector=_FakeDetector([[_detection((10.0, 10.0, 40.0, 40.0), score=0.9)]]),
        aligner=_FakeAligner(),
        embedder=_FakeEmbedder(),
        thresholds=_QUALITY,
    )
    assert runtime.reason == "face_too_small"
    assert runtime.face_count == 1
    assert pure.ok is True

    # 人脸占画面比例过小（80/200 = 0.4 < 0.5）
    strict_ratio = QualityThresholds(
        min_face_size_px=40.0, min_face_ratio=0.5, min_det_score=0.5, min_blur_score=10.0
    )
    runtime, pure = evaluate.extract_both_faces(
        frame,
        detector=_FakeDetector([[_detection((10.0, 10.0, 90.0, 90.0), score=0.9)]]),
        aligner=_FakeAligner(),
        embedder=_FakeEmbedder(),
        thresholds=strict_ratio,
    )
    assert runtime.reason == "face_ratio_too_small"
    assert runtime.face_count == 1
    assert pure.ok is True

    # 对齐结果为纯色图（清晰度不足）
    runtime, pure = evaluate.extract_both_faces(
        frame,
        detector=_FakeDetector([[_detection(score=0.9)]]),
        aligner=_FakeAligner(_flat_aligned()),
        embedder=_FakeEmbedder(),
        thresholds=_QUALITY,
    )
    assert runtime.reason == "blurry"
    assert runtime.face_count == 1
    assert pure.ok is True


def test_extract_both_faces_landmark_alignment_and_embedding_failures() -> None:
    frame = _frame()
    # 关键点缺失：运行时归入 blurry，纯嵌入口径为 landmarks_invalid
    aligner = _FakeAligner()
    embedder = _FakeEmbedder()
    runtime, pure = evaluate.extract_both_faces(
        frame,
        detector=_FakeDetector([[_detection(score=0.9, landmarks=None)]]),
        aligner=aligner,
        embedder=embedder,
        thresholds=_QUALITY,
    )
    assert runtime.reason == "blurry"
    assert runtime.face_count == 1
    assert pure.reason == "landmarks_invalid"
    assert pure.face_count == 1
    assert aligner.calls == 0
    assert embedder.calls == 0

    # 对齐失败
    runtime, pure = evaluate.extract_both_faces(
        frame,
        detector=_FakeDetector([[_detection(score=0.9)]]),
        aligner=_FakeAligner(enabled=False),
        embedder=_FakeEmbedder(),
        thresholds=_QUALITY,
    )
    assert runtime.reason == "blurry"
    assert pure.reason == "alignment_failed"
    assert pure.face_count == 1

    # 嵌入抛异常
    runtime, pure = evaluate.extract_both_faces(
        frame,
        detector=_FakeDetector([[_detection(score=0.9)]]),
        aligner=_FakeAligner(),
        embedder=_FakeEmbedder(error=RuntimeError("boom")),
        thresholds=_QUALITY,
    )
    assert runtime.reason == "embedding_failed"
    assert pure.reason == "embedding_failed"
    assert runtime.face_count == 1
    assert pure.face_count == 1

    # 嵌入维度不符
    runtime, pure = evaluate.extract_both_faces(
        frame,
        detector=_FakeDetector([[_detection(score=0.9)]]),
        aligner=_FakeAligner(),
        embedder=_FakeEmbedder([1.0, 0.0, 0.0], dim=4),
        thresholds=_QUALITY,
    )
    assert runtime.reason == "embedding_failed"
    assert pure.reason == "embedding_failed"

    # 嵌入为零向量
    runtime, pure = evaluate.extract_both_faces(
        frame,
        detector=_FakeDetector([[_detection(score=0.9)]]),
        aligner=_FakeAligner(),
        embedder=_FakeEmbedder([0.0, 0.0, 0.0, 0.0], dim=4),
        thresholds=_QUALITY,
    )
    assert runtime.reason == "embedding_failed"
    assert pure.reason == "embedding_failed"


# ---------------------------------------------------------------------------
# 性能基准
# ---------------------------------------------------------------------------


class _Tagged:
    def __init__(self, tag: str) -> None:
        self.tag = tag


class _ScriptedDetector:
    def __init__(self, mapping: dict[str, list[FaceDetection]]) -> None:
        self._mapping = mapping
        self.calls: list[str] = []

    def detect(self, image: Any) -> list[FaceDetection]:
        self.calls.append(image.tag)
        return list(self._mapping[image.tag])


class _SimpleAligner:
    def __init__(self) -> None:
        self.calls = 0

    def align(self, image: Any, landmarks: Any) -> np.ndarray | None:
        self.calls += 1
        return _textured_aligned()


class _SimpleEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    def embed(self, aligned: Any) -> np.ndarray:
        self.calls += 1
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


class _FakePerfCounter:
    def __init__(self, values: list[float]) -> None:
        self._values = list(values)
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        if not self._values:
            raise AssertionError("perf_counter 取值次数超出预期")
        return self._values.pop(0)


def test_benchmark_samples_warmup_and_timings() -> None:
    face = _detection(score=0.9)
    detector = _ScriptedDetector({"a": [face], "b": [], "c": [face]})
    aligner = _SimpleAligner()
    embedder = _SimpleEmbedder()
    perf = _FakePerfCounter(
        [1.000, 1.010, 1.010, 1.015, 2.000, 2.020, 3.000, 3.030, 3.030, 3.045]
    )
    images = [_Tagged("a"), _Tagged("b"), _Tagged("c")]

    measurement = evaluate.benchmark_samples(
        images,
        detector=detector,
        aligner=aligner,
        embedder=embedder,
        warmup_repeats=2,
        perf_counter=perf,
    )

    assert measurement.samples_total == 3
    assert measurement.samples_detected == 2
    assert measurement.samples_embedded == 2

    assert measurement.detect is not None
    assert measurement.detect.count == 3
    assert measurement.detect.mean_ms == pytest.approx(20.0)
    assert measurement.detect.p95_ms == pytest.approx(29.0)
    assert measurement.detect.frames_per_second == pytest.approx(50.0)

    assert measurement.align_embed is not None
    assert measurement.align_embed.count == 2
    assert measurement.align_embed.mean_ms == pytest.approx(10.0)
    assert measurement.align_embed.p95_ms == pytest.approx(14.5)
    assert measurement.align_embed.frames_per_second == pytest.approx(100.0)

    assert measurement.total is not None
    assert measurement.total.count == 2
    assert measurement.total.mean_ms == pytest.approx(30.0)
    assert measurement.total.p95_ms == pytest.approx(43.5)
    assert measurement.total.frames_per_second == pytest.approx(1000.0 / 30.0)

    # 预热：首个可检测样本 "a" 预热 2 轮（每轮 detect 一次）；随后计时 a、b、c。
    assert detector.calls == ["a", "a", "a", "b", "c"]
    assert aligner.calls == 4  # 预热 2 次（a）+ 计时 a、c
    assert embedder.calls == 4
    assert perf.calls == 10


class _FailingOnceEmbedder:
    def __init__(self, fail_call: int = 1) -> None:
        self.fail_call = fail_call
        self.calls = 0

    def embed(self, aligned: Any) -> np.ndarray:
        self.calls += 1
        if self.calls == self.fail_call:
            raise RuntimeError("嵌入失败（模拟）")
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def test_benchmark_samples_skips_embedding_exception_for_single_sample() -> None:
    face = _detection(score=0.9)
    detector = _ScriptedDetector({"a": [face], "b": [face]})
    embedder = _FailingOnceEmbedder(fail_call=1)
    # a 在 embed 阶段抛错：只统计 detect 耗时；b 正常统计 detect / align+embed / total。
    perf = _FakePerfCounter([0.0, 0.010, 0.010, 1.0, 1.040, 1.040, 1.060])
    measurement = evaluate.benchmark_samples(
        [_Tagged("a"), _Tagged("b")],
        detector=detector,
        aligner=_SimpleAligner(),
        embedder=embedder,
        warmup_repeats=0,
        perf_counter=perf,
    )
    assert measurement.samples_total == 2
    assert measurement.samples_detected == 2
    assert measurement.samples_embedded == 1
    assert measurement.detect is not None
    assert measurement.detect.count == 2
    assert measurement.detect.mean_ms == pytest.approx(25.0)  # a 10ms, b 40ms
    assert measurement.align_embed is not None
    assert measurement.align_embed.count == 1
    assert measurement.align_embed.mean_ms == pytest.approx(20.0)
    assert measurement.total is not None
    assert measurement.total.count == 1
    assert measurement.total.mean_ms == pytest.approx(60.0)
    assert embedder.calls == 2


def test_benchmark_samples_without_warmup_and_all_no_face() -> None:
    face = _detection(score=0.9)
    detector = _ScriptedDetector({"a": [face], "b": [face]})
    perf = _FakePerfCounter([0.0, 0.010, 0.010, 0.020, 1.0, 1.040, 1.040, 1.060])
    measurement = evaluate.benchmark_samples(
        [_Tagged("a"), _Tagged("b")],
        detector=detector,
        aligner=_SimpleAligner(),
        embedder=_SimpleEmbedder(),
        warmup_repeats=0,
        perf_counter=perf,
    )
    assert detector.calls == ["a", "b"]
    assert measurement.detect is not None
    # detect: a 10ms, b 40ms -> 均值 25ms。
    assert measurement.detect.mean_ms == pytest.approx(25.0)
    assert measurement.detect.p95_ms == pytest.approx(38.5)
    assert measurement.align_embed is not None
    # align+embed: a 10ms, b 20ms -> 均值 15ms。
    assert measurement.align_embed.mean_ms == pytest.approx(15.0)
    assert measurement.total is not None
    # total: a 20ms, b 60ms -> 均值 40ms。
    assert measurement.total.mean_ms == pytest.approx(40.0)
    assert measurement.total.p95_ms == pytest.approx(58.0)

    empty_detector = _ScriptedDetector({"a": [], "b": []})
    empty_perf = _FakePerfCounter([0.0, 0.010, 1.0, 1.020])
    empty = evaluate.benchmark_samples(
        [_Tagged("a"), _Tagged("b")],
        detector=empty_detector,
        aligner=_SimpleAligner(),
        embedder=_SimpleEmbedder(),
        warmup_repeats=2,
        perf_counter=empty_perf,
    )
    assert empty_detector.calls == ["a", "b", "a", "b"]
    assert empty.samples_detected == 0
    assert empty.samples_embedded == 0
    assert empty.detect is not None
    assert empty.detect.count == 2
    assert empty.align_embed is None
    assert empty.total is None

    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError):
            evaluate.benchmark_samples(
                [], detector=_ScriptedDetector({}), aligner=_SimpleAligner(),
                embedder=_SimpleEmbedder(), warmup_repeats=bad, perf_counter=_FakePerfCounter([])
            )


def test_summarize_latencies_and_latency_to_dict() -> None:
    assert evaluate.summarize_latencies([]) is None
    single = evaluate.summarize_latencies([10.0])
    assert single is not None
    assert (single.count, single.mean_ms, single.p95_ms) == (1, 10.0, 10.0)
    assert single.frames_per_second == pytest.approx(100.0)

    zeros = evaluate.summarize_latencies([0.0, 0.0])
    assert zeros is not None
    assert zeros.frames_per_second == 0.0

    payload = evaluate._latency_to_dict(single)
    assert payload == {
        "count": 1,
        "mean_ms": 10.0,
        "p95_ms": 10.0,
        "frames_per_second": pytest.approx(100.0),
    }
    assert evaluate._latency_to_dict(None) is None


def test_parse_provider_specs_and_cuda_detection() -> None:
    assert evaluate.parse_provider_specs(None) == evaluate.DEFAULT_BENCHMARK_SPECS
    assert evaluate.parse_provider_specs([]) == evaluate.DEFAULT_BENCHMARK_SPECS
    assert evaluate.DEFAULT_BENCHMARK_SPECS == (
        ("CPU", ("CPUExecutionProvider",)),
        ("GPU", ("CUDAExecutionProvider", "CPUExecutionProvider")),
    )

    single = evaluate.parse_provider_specs(["CUDAExecutionProvider, CPUExecutionProvider"])
    assert len(single) == 1
    label, parts = single[0]
    assert label.startswith("自定义1")
    assert parts == ("CUDAExecutionProvider", "CPUExecutionProvider")

    multiple = evaluate.parse_provider_specs(["CPUExecutionProvider", "TensorrtExecutionProvider"])
    assert [parts for _, parts in multiple] == [
        ("CPUExecutionProvider",),
        ("TensorrtExecutionProvider",),
    ]
    assert multiple[1][0].startswith("自定义2")

    for bad in ([""], [" , "]):
        with pytest.raises(evaluate.EvaluationError):
            evaluate.parse_provider_specs(bad)

    assert evaluate.provider_is_cuda("CUDAExecutionProvider") is True
    assert evaluate.provider_is_cuda("cuda") is True
    assert evaluate.provider_is_cuda("CPUExecutionProvider") is False
    assert evaluate.provider_is_cuda("TensorrtExecutionProvider") is False


def test_format_benchmark_report_includes_success_warnings_and_skips_failed() -> None:
    results = [
        {
            "label": "CPU",
            "status": "ok",
            "requested_providers": ["CPUExecutionProvider"],
            "actual_detector_providers": ["CPUExecutionProvider"],
            "actual_embedder_providers": ["CPUExecutionProvider"],
            "dropped_providers": [],
            "warning": None,
            "samples_total": 3,
            "samples_detected": 2,
            "samples_embedded": 2,
            "timings": {
                "detect": {"count": 3, "mean_ms": 20.0, "p95_ms": 29.0, "frames_per_second": 50.0},
                "align_embed": {
                    "count": 2,
                    "mean_ms": 10.0,
                    "p95_ms": 14.5,
                    "frames_per_second": 100.0,
                },
                "total": {
                    "count": 2,
                    "mean_ms": 30.0,
                    "p95_ms": 43.5,
                    "frames_per_second": 33.333,
                },
            },
        },
        {
            "label": "GPU",
            "status": "ok",
            "requested_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            "actual_detector_providers": ["CPUExecutionProvider"],
            "actual_embedder_providers": ["CPUExecutionProvider"],
            "dropped_providers": ["CUDAExecutionProvider"],
            "warning": "请求使用 CUDAExecutionProvider，但实际未启用 CUDA",
            "samples_total": 3,
            "samples_detected": 2,
            "samples_embedded": 2,
            "timings": {
                "detect": {"count": 3, "mean_ms": 20.0, "p95_ms": 29.0, "frames_per_second": 50.0},
                "align_embed": None,
                "total": None,
            },
        },
        {
            "label": "失败组",
            "status": "failed",
            "requested_providers": ["TensorrtExecutionProvider"],
            "error": "模型加载失败",
            "samples_total": 0,
            "samples_detected": 0,
            "samples_embedded": 0,
            "timings": {"detect": None, "align_embed": None, "total": None},
        },
    ]
    text = evaluate.format_benchmark_report(
        config_path="config/config.yaml",
        dataset_dir=Path("data/lfw"),
        seed=42,
        samples_requested=100,
        samples_available=500,
        samples_selected=100,
        samples_decoded=98,
        samples_decode_failed=2,
        results=results,
    )
    assert "性能基准测试" in text
    assert "采样：seed=42，请求 100 张，数据集可用 500 张，实际选中 100 张" in text
    assert "成功解码 98 张（解码失败 2 张）" in text
    assert "[CPU]" in text
    assert "[GPU]" in text
    assert "已丢弃/回退的 ExecutionProvider：CUDAExecutionProvider" in text
    assert "警告：请求使用 CUDAExecutionProvider，但实际未启用 CUDA" in text
    assert "检测耗时：均值 20.00 ms，P95 29.00 ms" in text
    assert "对齐+嵌入耗时：均值 10.00 ms，P95 14.50 ms" in text
    assert "合计耗时：均值 30.00 ms，P95 43.50 ms，吞吐 33.3 frames/s" in text
    assert "对齐+嵌入耗时：N/A" in text
    assert "失败组" not in text

# ---------------------------------------------------------------------------
# 报告格式化与 JSON 输出辅助
# ---------------------------------------------------------------------------


def _policy_outcomes() -> dict[str, Any]:
    ok = evaluate._ok_outcome
    fail = evaluate._failed_outcome
    return {
        "A/reg.jpg": ok(np.array([1.0, 0.0, 0.0], dtype=np.float32), 1),
        "B/reg.jpg": fail("blurry", 1),
        "A/q1.jpg": ok(np.array([0.98, 0.2, 0.0], dtype=np.float32), 1),
        "A/q2.jpg": fail("no_face", 0),
        "B/q1.jpg": ok(np.array([0.0, 1.0, 0.0], dtype=np.float32), 1),
        "S/s1.jpg": ok(np.array([0.2, 0.98, 0.0], dtype=np.float32), 1),
        "S/s2.jpg": fail("multiple_faces", 2),
    }


def test_format_open_set_report_contains_split_policies_and_table() -> None:
    split = _policy_split()
    outcomes = _policy_outcomes()
    runtime = evaluate.evaluate_open_set_policy(
        split,
        outcomes,
        policy=evaluate.POLICY_RUNTIME,
        threshold_step=0.25,
        config_threshold=0.45,
        safety_margin=0.05,
    )
    pure = evaluate.evaluate_open_set_policy(
        split,
        outcomes,
        policy=evaluate.POLICY_PURE,
        threshold_step=0.25,
        config_threshold=0.45,
        safety_margin=0.05,
    )
    text = evaluate.format_open_set_report(
        config_path="config/config.yaml",
        dataset_dir=Path("data/dataset"),
        split=split,
        evaluations=(runtime, pure),
        quality_thresholds=_QUALITY,
        split_out_path="out/split.json",
    )
    assert "开放集 1:N 人脸识别评测" in text
    assert "切分哈希：abc123def456" in text
    assert "切分清单已写入：out/split.json" in text
    assert "口径 A：运行时质量门控" in text
    assert "口径 B：跳过质量门控" in text
    assert "提取失败原因：no_face=1，multiple_faces=1，blurry=1" in text
    assert "当前配置阈值 0.450*" in text
    assert "推荐阈值：0.250**" in text
    assert "阈值扫描表" in text
    assert "| 0.450 * |" in text
    assert "| 0.250 ** |" in text

    empty_split = evaluate.OpenSetSplit(
        seed=1,
        min_images=2,
        register_count=1,
        max_identities=None,
        stranger_count=0,
        total_identities=1,
        candidate_identities=1,
        eligible_identities=1,
        excluded_candidates=0,
        selected_identities=("A",),
        unregistered_identities=0,
        entries=(evaluate.SplitEntry("A/reg.jpg", "A", evaluate.ROLE_REGISTER),),
        register_paths=("A/reg.jpg",),
        genuine_paths=(),
        stranger_paths=(),
        stranger_identity_count=0,
        stranger_shortfall=0,
        split_hash="ffffffffffff",
    )
    empty_eval = evaluate.evaluate_open_set_policy(
        empty_split,
        {"A/reg.jpg": evaluate._failed_outcome("blurry", 1)},
        policy=evaluate.POLICY_RUNTIME,
        threshold_step=0.05,
        config_threshold=0.45,
        safety_margin=0.05,
    )
    empty_text = evaluate.format_open_set_report(
        config_path="config/config.yaml",
        dataset_dir=Path("data/dataset"),
        split=empty_split,
        evaluations=(empty_eval,),
        quality_thresholds=_QUALITY,
        split_out_path=None,
    )
    assert "底库为空，无法计算 Rank-1、阈值曲线与推荐阈值。" in empty_text
    assert "切分清单已写入" not in empty_text


def test_format_open_set_report_no_evaluable_genuine_matches_shows_na() -> None:
    split = _policy_split()
    ok = evaluate._ok_outcome
    fail = evaluate._failed_outcome
    outcomes = {
        "A/reg.jpg": ok(np.array([1.0, 0.0, 0.0], dtype=np.float32), 1),
        "B/reg.jpg": fail("blurry", 1),
        "A/q1.jpg": fail("no_face", 0),
        "A/q2.jpg": fail("no_face", 0),
        # B 无模板：真匹配提取成功但无法评估。
        "B/q1.jpg": ok(np.array([0.0, 1.0, 0.0], dtype=np.float32), 1),
        "S/s1.jpg": ok(np.array([0.2, 0.98, 0.0], dtype=np.float32), 1),
        "S/s2.jpg": ok(np.array([0.1, 0.99, 0.0], dtype=np.float32), 1),
    }
    evaluation = evaluate.evaluate_open_set_policy(
        split,
        outcomes,
        policy=evaluate.POLICY_RUNTIME,
        threshold_step=0.25,
        config_threshold=0.45,
        safety_margin=0.05,
    )
    assert evaluation.gallery_empty is False
    assert evaluation.config_point is not None
    assert evaluation.genuine_evaluable == 0
    assert evaluation.recommendation is None

    text = "\n".join(evaluate._format_policy_lines(evaluation))
    assert "TAR=N/A，FRR=N/A（无可评估真匹配）" in text
    assert "TAR=0.0000" not in text
    assert "| N/A | N/A |" in text
    assert "真匹配查询无可评估样本，TAR/FRR 以 N/A 显示。" in text
    assert "Rank-1 准确率：N/A" in text


def test_format_lfw_report_contains_sections() -> None:
    pairs = [
        evaluate.LfwPair("a/a_0001.jpg", "a/a_0002.jpg", True, 1),
        evaluate.LfwPair("a/a_0003.jpg", "a/a_0004.jpg", True, 1),
        evaluate.LfwPair("a/a_0001.jpg", "b/b_0001.jpg", False, 1),
        evaluate.LfwPair("a/a_0002.jpg", "b/b_0002.jpg", False, 2),
    ]
    pair_results = [(pairs[0], 0.8), (pairs[1], None), (pairs[2], 0.2), (pairs[3], 0.6)]
    report = evaluate.evaluate_lfw_pairs(
        pair_results, config_threshold=0.47, threshold_step=0.3, fold_count=2
    )
    text = evaluate.format_lfw_report(
        report,
        config_path="config/config.yaml",
        dataset_dir=Path("data/lfw"),
        pairs_file=Path("data/lfw/pairs.txt"),
        quality_mode="off",
        embedder_version="arcface:0123456789ab",
        unique_images=4,
        failed_images=1,
        reason_counts=(("no_face", 1),),
    )
    assert "LFW 人脸验证评测" in text
    assert "embedder_version：arcface:0123456789ab" in text
    assert "提取失败 1 张（no_face=1）" in text
    assert "当前配置阈值 0.470" in text
    assert "EER：0." in text
    assert "2 折交叉验证准确率" in text
    assert "准确率随阈值变化" in text
    assert "| 0.470 * |" in text

    no_eer_report = evaluate.evaluate_lfw_pairs(
        [(pairs[0], 0.8), (pairs[1], 0.7)],
        config_threshold=0.45,
        threshold_step=0.5,
        fold_count=1,
    )
    no_eer_text = evaluate.format_lfw_report(
        no_eer_report,
        config_path="config/config.yaml",
        dataset_dir=Path("data/lfw"),
        pairs_file=Path("data/lfw/pairs.txt"),
        quality_mode="runtime",
        embedder_version="arcface:000000000000",
        unique_images=4,
        failed_images=0,
        reason_counts=(),
    )
    assert "EER：N/A（缺少可评估的同人/异人配对）" in no_eer_text
    assert "运行时质量门控（--quality-mode runtime）" in no_eer_text


def test_split_out_payload_fields() -> None:
    payload = evaluate._split_out_payload(_policy_split())
    assert payload["mode"] == "open-set"
    assert payload["split_hash"] == "abc123def456"
    assert payload["parameters"] == {
        "seed": 42,
        "min_images": 2,
        "register_count": 1,
        "max_identities": None,
        "stranger_count": 10,
    }
    assert payload["registered_identities"] == ["A", "B"]
    assert len(payload["entries"]) == 7
    assert payload["entries"][0] == {"path": "A/reg.jpg", "identity": "A", "role": "register"}
    assert payload["entries"][-1] == {
        "path": "S/s2.jpg",
        "identity": "S",
        "role": "stranger_query",
    }
    summary = payload["summary"]
    assert summary["split_hash"] == "abc123def456"
    assert summary["register_images"] == 2
    assert summary["genuine_query_images"] == 3
    assert summary["stranger_query_images"] == 2
    assert summary["stranger_shortfall"] == 8


def test_ordered_reason_counts_and_write_json(tmp_path: Path) -> None:
    from collections import Counter

    counts = evaluate._ordered_reason_counts(Counter({"custom": 2, "blurry": 1, "no_face": 3}))
    assert counts == (("no_face", 3), ("blurry", 1), ("custom", 2))

    target = tmp_path / "nested" / "dir" / "result.json"
    payload = {"名称": "中文结果", "数值": 0.5, "列表": [1, 2]}
    evaluate._write_json(str(target), payload)
    text = target.read_text(encoding="utf-8")
    assert "中文结果" in text
    assert "\\u4e2d" not in text
    assert json.loads(text) == payload

    with pytest.raises(evaluate.EvaluationError):
        evaluate._write_json(str(tmp_path / "nan.json"), {"值": float("nan")})


def test_resolve_pairs_path_and_require_dir(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "lfw"
    dataset_dir.mkdir()
    (dataset_dir / "pairs.txt").write_text("Alice 1 2\n", encoding="utf-8")
    assert evaluate._resolve_pairs_path(dataset_dir, None) == (dataset_dir / "pairs.txt").resolve()

    explicit = tmp_path / "custom_pairs.txt"
    explicit.write_text("Alice 1 2\n", encoding="utf-8")
    assert evaluate._resolve_pairs_path(dataset_dir, str(explicit)) == explicit.resolve()
    with pytest.raises(evaluate.EvaluationError):
        evaluate._resolve_pairs_path(dataset_dir, str(tmp_path / "missing.txt"))

    (dataset_dir / "pairs.txt").unlink()
    (tmp_path / "pairs.txt").write_text("Alice 1 2\n", encoding="utf-8")
    assert evaluate._resolve_pairs_path(dataset_dir, None) == (tmp_path / "pairs.txt").resolve()

    (tmp_path / "pairs.txt").unlink()
    with pytest.raises(evaluate.EvaluationError) as exc_info:
        evaluate._resolve_pairs_path(dataset_dir, None)
    assert "--pairs-file" in str(exc_info.value)

    assert evaluate._require_dir(str(dataset_dir)) == dataset_dir.resolve()
    with pytest.raises(evaluate.EvaluationError):
        evaluate._require_dir(str(tmp_path / "nope"))
    not_dir = tmp_path / "file.txt"
    not_dir.write_text("x", encoding="utf-8")
    with pytest.raises(evaluate.EvaluationError):
        evaluate._require_dir(str(not_dir))


# ---------------------------------------------------------------------------
# 图像读取
# ---------------------------------------------------------------------------


def _decode_png_bytes(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return bytes(buffer.tobytes())


def _decode_bmp_bytes(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".bmp", image)
    assert ok
    return bytes(buffer.tobytes())


def test_read_image_file_handles_chinese_path_png_bmp_and_gray(tmp_path: Path) -> None:
    color = np.zeros((20, 30, 3), dtype=np.uint8)
    color[:, :, 0] = 10
    color[:, :, 1] = 20
    color[:, :, 2] = 30
    png_path = tmp_path / "中文图片.png"
    png_path.write_bytes(_decode_png_bytes(color))
    loaded = evaluate.read_image_file(png_path, max_pixels=1_000_000)
    assert loaded.shape == (20, 30, 3)
    assert loaded.dtype == np.uint8
    assert loaded[0, 0].tolist() == [10, 20, 30]

    bmp_path = tmp_path / "中文目录名" / "位图.bmp"
    bmp_path.parent.mkdir()
    bmp_path.write_bytes(_decode_bmp_bytes(color))
    loaded_bmp = evaluate.read_image_file(bmp_path, max_pixels=1_000_000)
    assert loaded_bmp.shape == (20, 30, 3)
    assert loaded_bmp[0, 0].tolist() == [10, 20, 30]

    gray = np.full((20, 30), 128, dtype=np.uint8)
    gray_path = tmp_path / "gray.png"
    gray_path.write_bytes(_decode_png_bytes(gray))
    loaded_gray = evaluate.read_image_file(gray_path, max_pixels=1_000_000)
    assert loaded_gray.shape == (20, 30, 3)
    assert loaded_gray[0, 0].tolist() == [128, 128, 128]


def test_read_image_file_errors(tmp_path: Path) -> None:
    with pytest.raises(evaluate.EvaluationError) as exc_info:
        evaluate.read_image_file(tmp_path / "missing.png", max_pixels=1_000_000)
    assert "不存在" in str(exc_info.value)

    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(evaluate.EvaluationError) as exc_info:
        evaluate.read_image_file(empty, max_pixels=1_000_000)
    assert "为空" in str(exc_info.value)

    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not an image")
    with pytest.raises(evaluate.EvaluationError) as exc_info:
        evaluate.read_image_file(corrupt, max_pixels=1_000_000)
    assert "无法解码" in str(exc_info.value)

    image = np.zeros((20, 30, 3), dtype=np.uint8)
    too_large_png = tmp_path / "large.png"
    too_large_png.write_bytes(_decode_png_bytes(image))
    with pytest.raises(evaluate.EvaluationError) as exc_info:
        evaluate.read_image_file(too_large_png, max_pixels=100)
    assert "超过上限" in str(exc_info.value)

    too_large_bmp = tmp_path / "large.bmp"
    too_large_bmp.write_bytes(_decode_bmp_bytes(image))
    with pytest.raises(evaluate.EvaluationError) as exc_info:
        evaluate.read_image_file(too_large_bmp, max_pixels=100)
    assert "超过上限" in str(exc_info.value)


def test_load_image_for_path_reason_codes(tmp_path: Path) -> None:
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    (tmp_path / "ok.png").write_bytes(_decode_png_bytes(image))
    (tmp_path / "bad.png").write_bytes(b"broken")

    loaded, reason = evaluate._load_image_for_path(tmp_path, "ok.png", 1_000_000)
    assert loaded is not None and reason is None
    assert loaded.shape == (8, 8, 3)

    missing, missing_reason = evaluate._load_image_for_path(tmp_path, "nope.png", 1_000_000)
    assert missing is None and missing_reason == "file_missing"

    invalid, invalid_reason = evaluate._load_image_for_path(tmp_path, "bad.png", 1_000_000)
    assert invalid is None and invalid_reason == "invalid_image"


# ---------------------------------------------------------------------------
# 参数校验与 CLI
# ---------------------------------------------------------------------------


def test_option_validators() -> None:
    assert evaluate._validate_threshold_step(0.05) == pytest.approx(0.05)
    assert evaluate._validate_threshold_step(1) == pytest.approx(1.0)
    for bad in (0.0, -0.1, 1.01, float("nan"), float("inf"), True, "0.1"):
        with pytest.raises(evaluate.EvaluationError):
            evaluate._validate_threshold_step(bad)

    assert evaluate._validate_safety_margin(0.0) == pytest.approx(0.0)
    assert evaluate._validate_safety_margin(0.05) == pytest.approx(0.05)
    for bad in (-0.01, float("nan"), float("inf"), True, "0.05"):
        with pytest.raises(evaluate.EvaluationError):
            evaluate._validate_safety_margin(bad)

    assert evaluate._validate_int_option("--x", 3, minimum=1) == 3
    assert evaluate._validate_int_option("--x", 0, minimum=0) == 0
    for bad in (0, -1, True, 1.5, "3"):
        with pytest.raises(evaluate.EvaluationError):
            evaluate._validate_int_option("--x", bad, minimum=1)


def test_normalize_cli_argv() -> None:
    assert evaluate.normalize_cli_argv(["--mode", "open-set", "--dataset-dir", "d"]) == [
        "open-set",
        "--dataset-dir",
        "d",
    ]
    assert evaluate.normalize_cli_argv(
        ["lfw-verify", "--mode=lfw-verify", "--dataset-dir", "d"]
    ) == ["lfw-verify", "--dataset-dir", "d"]
    assert evaluate.normalize_cli_argv(["--config", "c.yaml", "--mode", "benchmark"]) == [
        "benchmark",
        "--config",
        "c.yaml",
    ]
    assert evaluate.normalize_cli_argv(["lfw-verify", "--dataset-dir", "d"]) == [
        "lfw-verify",
        "--dataset-dir",
        "d",
    ]

    for bad in (
        ["lfw-verify", "--mode", "open-set"],
        ["--mode", "nope"],
        ["--mode"],
        ["--mode", "open-set", "--mode", "benchmark"],
    ):
        with pytest.raises(ValueError):
            evaluate.normalize_cli_argv(bad)


def test_main_errors_are_chinese_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        evaluate.main([])
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "必须指定评测模式" in captured.err

    assert evaluate.main(["--mode", "nope"]) == 1
    captured = capsys.readouterr()
    assert "参数错误" in captured.err
    assert "未知模式" in captured.err
    assert "Traceback" not in captured.err

    missing_config = tmp_path / "missing.yaml"
    code = evaluate.main(
        [
            "lfw-verify",
            "--dataset-dir",
            str(tmp_path),
            "--config",
            str(missing_config),
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "评测失败" in captured.err
    assert "配置" in captured.err
    assert "Traceback" not in captured.err

    with pytest.raises(SystemExit) as exc_info:
        evaluate.main(["lfw-verify", "--config", str(missing_config)])
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "缺少必需参数" in captured.err
    assert "Traceback" not in captured.err


def test_main_resolve_config_path_error_is_chinese_without_traceback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("{}", encoding="utf-8")

    def _raise(_path: object) -> Path:
        raise RuntimeError("配置路径解析失败（模拟）")

    monkeypatch.setattr(evaluate, "resolve_config_path", _raise)
    code = evaluate.main(
        [
            "lfw-verify",
            "--dataset-dir",
            str(tmp_path),
            "--config",
            str(config_file),
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "评测失败" in captured.err
    assert "配置路径解析失败" in captured.err
    assert "Traceback" not in captured.err


def test_main_help_lists_all_modes(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        evaluate.main(["--help"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    for mode in ("lfw-verify", "open-set", "benchmark"):
        assert mode in captured.out

    for mode in ("lfw-verify", "open-set", "benchmark"):
        with pytest.raises(SystemExit) as exc_info:
            evaluate.main([mode, "--help"])
        assert exc_info.value.code == 0
        assert "--dataset-dir" in capsys.readouterr().out

