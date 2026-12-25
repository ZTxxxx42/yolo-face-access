"""离线人脸识别评测脚本（LFW 验证 / 开放集 1:N / 性能基准）。

用法：
    uv run python scripts/evaluate_recognition.py lfw-verify --dataset-dir DIR [选项]
    uv run python scripts/evaluate_recognition.py open-set --dataset-dir DIR [选项]
    uv run python scripts/evaluate_recognition.py benchmark --dataset-dir DIR [选项]

也兼容 ``--mode {lfw-verify,open-set,benchmark}`` 写法。三种模式均复用项目
运行时链路（``face_access.infrastructure.vision`` 检测 → 五点对齐 → ArcFace
嵌入，以及 ``face_access.domain.quality`` 质量规则），只读本地数据、不联网、
不写数据库、不启动服务。

- ``lfw-verify``：读取标准 LFW ``pairs.txt``（6,000 对、10 折），输出当前配置
  阈值准确率、10 折交叉验证准确率、EER 与阈值扫描表；默认不做质量门控
  （``--quality-mode runtime`` 可切到运行时质量门控以便对照）；
- ``open-set``：按 ``<身份>/<图片>`` 布局做确定性切分（注册 / 真匹配查询 /
  陌生人查询），同时给出「运行时质量门控」与「跳过质量门控」两种口径的覆盖率、
  拒绝原因、Rank-1、TAR/FRR/FAR/误识别率、分数分布与推荐阈值；
- ``benchmark``：固定随机种子抽样，分别在 CPU 与 CUDA→CPU 上测量检测、对齐+
  嵌入与合计耗时（均值 / P95 / frames/s），并核对实际生效的 ExecutionProvider。

成功时向 stdout 打印中文摘要并以退出码 0 结束；失败时向 stderr 打印脱敏后的
中文错误（不打印 Traceback）并以退出码 1 结束。
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from face_access.domain.enums import FaceQualityRejection, api_quality_code
from face_access.domain.errors import ValidationError
from face_access.domain.quality import (
    FaceQualityMetrics,
    QualityThresholds,
    build_metrics,
    evaluate_recognition_quality,
)
from face_access.infrastructure.config import (
    ConfigError,
    Settings,
    load_config,
    resolve_config_path,
)
from face_access.infrastructure.logging_setup import redact_text
from face_access.infrastructure.media.image_codec import (
    ImageDecodeError,
    ImageTooLargeError,
    decode_image,
    laplacian_variance,
)
from face_access.infrastructure.vision import (
    ALIGNED_FACE_SIZE,
    FivePointFaceAligner,
    VisionError,
    load_vision_models,
    validate_landmarks,
)

# ---------------------------------------------------------------------------
# 通用常量与错误类型
# ---------------------------------------------------------------------------

MODES: tuple[str, ...] = ("lfw-verify", "open-set", "benchmark")

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
)

ROLE_REGISTER = "register"
ROLE_GENUINE = "genuine_query"
ROLE_STRANGER = "stranger_query"

POLICY_RUNTIME = "runtime"
POLICY_PURE = "pure"

DEFAULT_SEED = 42
DEFAULT_THRESHOLD_STEP = 0.05
DEFAULT_MIN_IMAGES = 5
DEFAULT_REGISTER_COUNT = 1
DEFAULT_STRANGER_COUNT = 1000
DEFAULT_SAFETY_MARGIN = 0.05
DEFAULT_BENCHMARK_SAMPLES = 100
DEFAULT_LFW_FOLDS = 10
DEFAULT_LFW_PER_FOLD = 300
MIN_THRESHOLD_STEP = 0.001

LOADER_WARMUP_REPEATS = 3
BENCHMARK_WARMUP_SAMPLE_REPEATS = 2

# 运行时执行 provider 的默认基准规格：CPU 与 GPU（CUDA 优先、失败回退 CPU）。
DEFAULT_BENCHMARK_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("CPU", ("CPUExecutionProvider",)),
    ("GPU", ("CUDAExecutionProvider", "CPUExecutionProvider")),
)

# 失败原因输出排序（运行时 API 质量码在前，其后为提取/读图阶段原因）。
REASON_ORDER: tuple[str, ...] = (
    "no_face",
    "multiple_faces",
    "face_too_small",
    "face_ratio_too_small",
    "low_detection_score",
    "blurry",
    "landmarks_invalid",
    "alignment_failed",
    "embedding_failed",
    "invalid_detection",
    "invalid_image",
    "file_missing",
)


class EvaluationError(Exception):
    """评测流程中的可预期错误（输出中文提示并以退出码 1 结束）。"""


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


class _ArgumentParser(argparse.ArgumentParser):
    """参数错误时输出中文提示并以退出码 1 结束（不打印英文 usage 中的 traceback）。"""

    def error(self, message: str) -> None:  # type: ignore[override]
        translated = _translate_argparse_message(message)
        self.print_usage(sys.stderr)
        print(f"参数错误：{translated}", file=sys.stderr)
        raise SystemExit(1)


def _translate_argparse_message(message: str) -> str:
    text = message
    replacements = (
        ("the following arguments are required: ", "缺少必需参数："),
        ("unrecognized arguments: ", "无法识别的参数："),
        ("expected one argument", "需要一个参数"),
        ("invalid choice: ", "无效取值："),
        ("choose from ", "可选："),
        ("invalid int value: ", "无效的整数："),
        ("invalid float value: ", "无效的数值："),
        ("argument ", "参数 "),
    )
    for source, target in replacements:
        text = text.replace(source, target)
    return text


def _quiet_logger() -> logging.Logger:
    """评测脚本自用的安静 logger，避免模型加载日志混入评测报告。"""

    logger = logging.getLogger("face_access.evaluate_recognition")
    if not any(isinstance(handler, logging.NullHandler) for handler in logger.handlers):
        logger.addHandler(logging.NullHandler())
    logger.propagate = False
    logger.setLevel(logging.CRITICAL + 1)
    return logger


def _same_threshold(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) <= 1e-9


def _search_display_path(raw: str | Path) -> Path:
    return Path(raw).expanduser().resolve()


def _require_dir(raw: str) -> Path:
    path = _search_display_path(raw)
    try:
        exists = path.exists()
        is_dir = path.is_dir() if exists else False
    except OSError as exc:
        raise EvaluationError(f"无法访问数据集目录（{exc.__class__.__name__}）") from exc
    if not exists:
        raise EvaluationError(f"数据集目录不存在：{path}")
    if not is_dir:
        raise EvaluationError(f"数据集路径不是目录：{path}")
    return path


def _validate_threshold_step(step: float) -> float:
    if isinstance(step, bool) or not isinstance(step, (int, float)):
        raise EvaluationError("--threshold-step 必须是数值")
    value = float(step)
    if not math.isfinite(value):
        raise EvaluationError("--threshold-step 必须是有限数值")
    if value < MIN_THRESHOLD_STEP or value > 1.0:
        raise EvaluationError(
            f"--threshold-step 必须在 {MIN_THRESHOLD_STEP}~1.0 之间（当前 {value}）"
        )
    return value


def _validate_int_option(name: str, value: Any, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise EvaluationError(f"{name} 必须是不小于 {minimum} 的整数（当前 {value!r}）")
    return value


def _validate_safety_margin(margin: float) -> float:
    if isinstance(margin, bool) or not isinstance(margin, (int, float)):
        raise EvaluationError("--safety-margin 必须是数值")
    value = float(margin)
    if not math.isfinite(value) or value < 0.0:
        raise EvaluationError(f"--safety-margin 必须是不小于 0 的有限数值（当前 {value}）")
    return value


def _quality_thresholds(settings: Settings) -> QualityThresholds:
    quality = settings.quality
    return QualityThresholds(
        min_face_size_px=float(quality.min_face_size_px),
        min_face_ratio=float(quality.min_face_ratio),
        min_det_score=float(quality.min_det_score),
        min_blur_score=float(quality.min_blur_score),
    )


def _quality_to_dict(thresholds: QualityThresholds) -> dict[str, float]:
    return {
        "min_face_size_px": float(thresholds.min_face_size_px),
        "min_face_ratio": float(thresholds.min_face_ratio),
        "min_det_score": float(thresholds.min_det_score),
        "min_blur_score": float(thresholds.min_blur_score),
    }


def _write_json(path_raw: str, payload: Mapping[str, Any]) -> None:
    path = Path(path_raw).expanduser()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
        path.write_text(text + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        raise EvaluationError(
            f"无法写入 JSON 文件：{path}（{exc.__class__.__name__}）"
        ) from exc


def _ordered_reason_counts(counter: Counter[str]) -> tuple[tuple[str, int], ...]:
    known = [(reason, counter[reason]) for reason in REASON_ORDER if counter.get(reason)]
    extra = sorted(
        (reason, count) for reason, count in counter.items() if reason not in REASON_ORDER
    )
    return tuple(known + extra)


def _format_reason_counts(counts: Sequence[tuple[str, int]]) -> str:
    if not counts:
        return "无"
    return "，".join(f"{reason}={count}" for reason, count in counts)


def _format_rate(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}"


def _format_ms(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}"


def _threshold_cell(
    threshold: float,
    *,
    config_threshold: float | None = None,
    recommended_threshold: float | None = None,
) -> str:
    marks: list[str] = []
    if config_threshold is not None and _same_threshold(threshold, config_threshold):
        marks.append("*")
    if recommended_threshold is not None and _same_threshold(threshold, recommended_threshold):
        marks.append("**")
    suffix = f" {' '.join(marks)}" if marks else ""
    return f"{threshold:.3f}{suffix}"


# ---------------------------------------------------------------------------
# 图像读取
# ---------------------------------------------------------------------------


def read_image_file(path: Path, *, max_pixels: int) -> np.ndarray:
    """读取本地图片为 BGR uint8 HxWx3 数组，兼容中文路径与 BMP 等格式。"""

    try:
        data = path.read_bytes()
    except FileNotFoundError as exc:
        raise EvaluationError("图片文件不存在") from exc
    except OSError as exc:
        raise EvaluationError(f"无法读取图片（{exc.__class__.__name__}）") from exc
    if not data:
        raise EvaluationError("图片文件为空")
    try:
        image = decode_image(data, max_pixels=max_pixels)
    except ImageTooLargeError as exc:
        raise EvaluationError("图片像素数超过上限") from exc
    except ImageDecodeError:
        # decode_image 仅识别 JPEG/PNG/WebP 魔数；BMP 等回退 OpenCV，同样校验像素上限。
        buffer = np.frombuffer(data, dtype=np.uint8)
        decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR) if buffer.size else None
        if decoded is None or decoded.size == 0:
            raise EvaluationError("图片无法解码") from None
        height, width = int(decoded.shape[0]), int(decoded.shape[1])
        if height * width > max_pixels:
            raise EvaluationError("图片像素数超过上限") from None
        image = decoded
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise EvaluationError("图片格式非法（需要三通道 8 位彩色图）")
    return np.ascontiguousarray(image)


def _load_image_for_path(
    dataset_dir: Path, relative_path: str, max_pixels: int
) -> tuple[np.ndarray | None, str | None]:
    path = dataset_dir / Path(relative_path)
    if not path.is_file():
        return None, "file_missing"
    try:
        return read_image_file(path, max_pixels=max_pixels), None
    except EvaluationError:
        return None, "invalid_image"


# ---------------------------------------------------------------------------
# LFW pairs 解析
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LfwPair:
    """单条 LFW 配对。``fold`` 为 1 起始折号；``same_person`` 表示同人配对。"""

    image_a: str
    image_b: str
    same_person: bool
    fold: int


@dataclass(frozen=True, slots=True)
class LfwPairs:
    pairs: tuple[LfwPair, ...]
    fold_count: int


def _lfw_image_path(identity: str, number: str) -> str:
    return f"{identity}/{identity}_{int(number):04d}.jpg"


def _validate_lfw_identity(identity: str, line_number: int) -> str:
    if not identity or identity in {".", ".."}:
        raise EvaluationError(f"pairs 文件第 {line_number} 行：身份名为空或非法")
    if "/" in identity or "\\" in identity or ".." in identity:
        raise EvaluationError(f"pairs 文件第 {line_number} 行：身份名包含非法路径字符")
    if any(ch.isspace() for ch in identity):
        raise EvaluationError(f"pairs 文件第 {line_number} 行：身份名包含空白字符")
    return identity


def _parse_lfw_number(token: str, line_number: int) -> int:
    if not token.isdigit() or int(token) <= 0:
        raise EvaluationError(f"pairs 文件第 {line_number} 行：图片编号必须为正整数")
    return int(token)


def parse_lfw_pairs(text: str) -> LfwPairs:
    """解析标准 LFW ``pairs.txt``。

    支持首行 ``<折数> <每折对数>`` 头部（如 ``10 300``）；无头部时默认 10 折。
    同人行：``name n1 n2``；异人行：``name1 n1 name2 n2``。空行被忽略。
    标准文件按折连续分块：每折连续 ``2 * per_fold`` 行（前 ``per_fold`` 行同人、
    后 ``per_fold`` 行异人），据此为每对标注折号 1..fold_count（超出部分循环归折）。
    报错只包含行号，不回显身份名。
    """

    lines = text.splitlines()
    fold_count = DEFAULT_LFW_FOLDS
    per_fold = DEFAULT_LFW_PER_FOLD
    start_index = 0
    for index, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped:
            continue
        tokens = stripped.split()
        if len(tokens) == 2 and tokens[0].isdigit() and tokens[1].isdigit():
            fold_count = int(tokens[0])
            per_fold = int(tokens[1])
            if fold_count <= 0 or per_fold <= 0:
                raise EvaluationError(f"pairs 文件第 {index + 1} 行：折数/每折对数必须为正整数")
            start_index = index + 1
        else:
            start_index = index
        break
    if start_index >= len(lines) and fold_count == DEFAULT_LFW_FOLDS:
        # 空文件或仅空白行，由调用方决定是否报错。
        return LfwPairs(pairs=(), fold_count=fold_count)

    entries: list[tuple[str, str, bool]] = []
    for line_index in range(start_index, len(lines)):
        raw_line = lines[line_index]
        line_number = line_index + 1
        stripped = raw_line.strip()
        if not stripped:
            continue
        tokens = stripped.split()
        if len(tokens) == 3:
            identity = _validate_lfw_identity(tokens[0], line_number)
            n1 = _parse_lfw_number(tokens[1], line_number)
            n2 = _parse_lfw_number(tokens[2], line_number)
            if n1 == n2:
                raise EvaluationError(f"pairs 文件第 {line_number} 行：同人配对的两个编号相同")
            image_a = _lfw_image_path(identity, str(n1))
            image_b = _lfw_image_path(identity, str(n2))
            entries.append((image_a, image_b, True))
        elif len(tokens) == 4:
            identity_a = _validate_lfw_identity(tokens[0], line_number)
            n1 = _parse_lfw_number(tokens[1], line_number)
            identity_b = _validate_lfw_identity(tokens[2], line_number)
            n2 = _parse_lfw_number(tokens[3], line_number)
            image_a = _lfw_image_path(identity_a, str(n1))
            image_b = _lfw_image_path(identity_b, str(n2))
            entries.append((image_a, image_b, False))
        else:
            raise EvaluationError(
                f"pairs 文件第 {line_number} 行：列数应为 3（同人）或 4（异人），"
                f"实际 {len(tokens)} 列"
            )

    pairs: list[LfwPair] = []
    for index, (image_a, image_b, same_person) in enumerate(entries):
        fold = (index // (2 * per_fold)) % fold_count + 1
        pairs.append(
            LfwPair(image_a=image_a, image_b=image_b, same_person=same_person, fold=fold)
        )
    return LfwPairs(pairs=tuple(pairs), fold_count=fold_count)


# ---------------------------------------------------------------------------
# LFW 验证指标（纯函数）
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VerifyMetrics:
    threshold: float
    accuracy: float
    tar: float
    far: float
    frr: float
    correct: int
    total: int
    same_total: int
    diff_total: int


@dataclass(frozen=True, slots=True)
class EerResult:
    eer: float
    threshold: float
    far: float
    frr: float


@dataclass(frozen=True, slots=True)
class FoldResult:
    fold: int
    threshold: float | None
    accuracy: float | None
    correct: int
    total: int
    training_pairs: int


@dataclass(frozen=True, slots=True)
class CrossValidationResult:
    folds: tuple[FoldResult, ...]
    pooled_accuracy: float | None
    mean_fold_accuracy: float | None
    pooled_correct: int
    pooled_total: int


@dataclass(frozen=True, slots=True)
class LfwReport:
    fold_count: int
    pairs_total: int
    scorable_pairs: int
    unscorable_pairs: int
    same_total: int
    diff_total: int
    scorable_same: int
    scorable_diff: int
    config_threshold: float
    config_metrics: VerifyMetrics
    curve: tuple[VerifyMetrics, ...]
    eer: EerResult | None
    cv: CrossValidationResult


def build_threshold_grid(
    step: float, *, extra: Sequence[float] = ()
) -> tuple[float, ...]:
    """生成 0.0~1.0 的阈值网格（含端点），并合并去重 ``extra`` 中的额外阈值。"""

    if isinstance(step, bool) or not isinstance(step, (int, float)):
        raise ValueError("step 必须是数值")
    step_value = float(step)
    if not math.isfinite(step_value) or step_value <= 0.0 or step_value > 1.0:
        raise ValueError("step 必须在 (0, 1] 范围内")
    if step_value < MIN_THRESHOLD_STEP:
        raise ValueError(f"step 不能小于 {MIN_THRESHOLD_STEP}")
    values: list[float] = []
    index = 0
    while True:
        value = round(index * step_value, 10)
        if value > 1.0 + 1e-9:
            break
        if value > 1.0:
            value = 1.0
        values.append(value)
        index += 1
        if index > 100_000:
            raise ValueError("step 过小，阈值网格过大")
    if not values or values[-1] < 1.0 - 1e-9:
        values.append(1.0)
    merged = list(values)
    for extra_value in extra:
        if extra_value is None:
            continue
        numeric = float(extra_value)
        if not math.isfinite(numeric):
            continue
        if not any(_same_threshold(existing, numeric) for existing in merged):
            merged.append(numeric)
    merged.sort()
    return tuple(merged)


def verify_metrics_at_threshold(
    same_scores: Sequence[float], diff_scores: Sequence[float], threshold: float
) -> VerifyMetrics:
    """LFW 配对验证指标：同人 score >= t 接受，异人 score >= t 误接受。"""

    same = [float(value) for value in same_scores]
    diff = [float(value) for value in diff_scores]
    same_total = len(same)
    diff_total = len(diff)
    correct_same = sum(1 for value in same if value >= threshold)
    correct_diff = sum(1 for value in diff if value < threshold)
    correct = correct_same + correct_diff
    total = same_total + diff_total
    accuracy = correct / total if total else 0.0
    tar = correct_same / same_total if same_total else 0.0
    far = (diff_total - correct_diff) / diff_total if diff_total else 0.0
    frr = 1.0 - tar if same_total else 0.0
    return VerifyMetrics(
        threshold=float(threshold),
        accuracy=accuracy,
        tar=tar,
        far=far,
        frr=frr,
        correct=correct,
        total=total,
        same_total=same_total,
        diff_total=diff_total,
    )


def compute_eer(
    same_scores: Sequence[float], diff_scores: Sequence[float]
) -> EerResult | None:
    """计算等错误率（FAR 与 FRR 交点，跨阈值点线性插值）。"""

    same = [float(value) for value in same_scores]
    diff = [float(value) for value in diff_scores]
    if not same or not diff:
        return None
    thresholds = sorted(set(same) | set(diff), reverse=True)
    same_total = len(same)
    diff_total = len(diff)
    prev_threshold: float | None = None
    prev_far = 0.0
    prev_frr = 1.0
    for threshold in thresholds:
        far = sum(1 for value in diff if value >= threshold) / diff_total
        frr = sum(1 for value in same if value < threshold) / same_total
        gap = far - frr
        if gap >= 0.0:
            prev_gap = prev_far - prev_frr
            # 仅当当前点精确相等（gap == 0）时直接取该点；到达这里时 prev_gap
            # 恒严格小于 0（上一轮 gap >= 0 已返回），微小负值仍应按线性插值处理。
            if gap <= 1e-12:
                eer = max(0.0, min(1.0, far))
                return EerResult(eer=eer, threshold=threshold, far=eer, frr=eer)
            alpha = -prev_gap / (gap - prev_gap)
            eer = prev_far + alpha * (far - prev_far)
            eer = max(0.0, min(1.0, eer))
            if prev_threshold is None:
                crossing = threshold
            else:
                crossing = prev_threshold + alpha * (threshold - prev_threshold)
            return EerResult(eer=eer, threshold=crossing, far=eer, frr=eer)
        prev_threshold = threshold
        prev_far = far
        prev_frr = frr
    # 理论上不可达（最低阈值处 FAR=1, FRR=0）；保守兜底取最后一个点。
    far = sum(1 for value in diff if value >= thresholds[-1]) / diff_total
    frr = sum(1 for value in same if value < thresholds[-1]) / same_total
    eer = max(0.0, min(1.0, (far + frr) / 2.0))
    return EerResult(eer=eer, threshold=thresholds[-1], far=eer, frr=eer)


def select_best_threshold(
    same_scores: Sequence[float], diff_scores: Sequence[float]
) -> float | None:
    """在训练分数上选择最大化准确率的阈值；并列时取较大阈值（完全确定性）。"""

    same = [float(value) for value in same_scores]
    diff = [float(value) for value in diff_scores]
    candidates = sorted(set(same) | set(diff), reverse=True)
    if not candidates:
        return None
    best_threshold: float | None = None
    best_correct = -1
    for threshold in candidates:
        correct = sum(1 for value in same if value >= threshold) + sum(
            1 for value in diff if value < threshold
        )
        if correct > best_correct:
            best_correct = correct
            best_threshold = threshold
    return best_threshold


def cross_validate_folds(
    fold_scores: Mapping[int, tuple[Sequence[float], Sequence[float]]]
) -> CrossValidationResult:
    """10 折交叉验证：每折阈值在其余 9 折上选出（最大准确率，并列取大），再应用于本折。"""

    results: list[FoldResult] = []
    pooled_correct = 0
    pooled_total = 0
    fold_accuracies: list[float] = []
    for fold in sorted(fold_scores):
        test_same, test_diff = fold_scores[fold]
        train_same: list[float] = []
        train_diff: list[float] = []
        for other, (other_same, other_diff) in fold_scores.items():
            if other == fold:
                continue
            train_same.extend(float(value) for value in other_same)
            train_diff.extend(float(value) for value in other_diff)
        training_pairs = len(train_same) + len(train_diff)
        test_total = len(test_same) + len(test_diff)
        threshold = select_best_threshold(train_same, train_diff)
        if threshold is None or test_total == 0:
            results.append(
                FoldResult(
                    fold=fold,
                    threshold=threshold,
                    accuracy=None,
                    correct=0,
                    total=test_total,
                    training_pairs=training_pairs,
                )
            )
            continue
        metrics = verify_metrics_at_threshold(test_same, test_diff, threshold)
        results.append(
            FoldResult(
                fold=fold,
                threshold=threshold,
                accuracy=metrics.accuracy,
                correct=metrics.correct,
                total=metrics.total,
                training_pairs=training_pairs,
            )
        )
        pooled_correct += metrics.correct
        pooled_total += metrics.total
        fold_accuracies.append(metrics.accuracy)
    pooled_accuracy = pooled_correct / pooled_total if pooled_total else None
    mean_fold_accuracy = (
        sum(fold_accuracies) / len(fold_accuracies) if fold_accuracies else None
    )
    return CrossValidationResult(
        folds=tuple(results),
        pooled_accuracy=pooled_accuracy,
        mean_fold_accuracy=mean_fold_accuracy,
        pooled_correct=pooled_correct,
        pooled_total=pooled_total,
    )


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """两个向量（通常为已 L2 归一化的嵌入）的余弦相似度，截断到 [-1, 1]。"""

    vector_a = np.asarray(a, dtype=np.float64).reshape(-1)
    vector_b = np.asarray(b, dtype=np.float64).reshape(-1)
    if vector_a.size == 0 or vector_a.size != vector_b.size:
        raise ValueError("两个嵌入向量维度不一致或为空")
    if not np.all(np.isfinite(vector_a)) or not np.all(np.isfinite(vector_b)):
        raise ValueError("嵌入向量包含非有限值")
    norm_a = float(np.linalg.norm(vector_a))
    norm_b = float(np.linalg.norm(vector_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        raise ValueError("嵌入向量模长为 0")
    value = float(np.dot(vector_a, vector_b) / (norm_a * norm_b))
    return max(-1.0, min(1.0, value))


def score_lfw_pairs(
    pairs: Sequence[LfwPair], embeddings: Mapping[str, np.ndarray | None]
) -> list[tuple[LfwPair, float | None]]:
    """为每条配对计算余弦相似度；任一图片提取失败则该配对与分数记为 None。"""

    results: list[tuple[LfwPair, float | None]] = []
    for pair in pairs:
        embedding_a = embeddings.get(pair.image_a)
        embedding_b = embeddings.get(pair.image_b)
        if embedding_a is None or embedding_b is None:
            results.append((pair, None))
        else:
            results.append((pair, cosine_similarity(embedding_a, embedding_b)))
    return results


def evaluate_lfw_pairs(
    pair_results: Sequence[tuple[LfwPair, float | None]],
    *,
    config_threshold: float,
    threshold_step: float,
    fold_count: int,
) -> LfwReport:
    """汇总 LFW 验证评测结果（纯函数）。"""

    effective_fold_count = max(
        int(fold_count),
        max((pair.fold for pair, _score in pair_results), default=0),
    )
    fold_map: dict[int, tuple[list[float], list[float]]] = {
        fold: ([], []) for fold in range(1, effective_fold_count + 1)
    }
    same_scores: list[float] = []
    diff_scores: list[float] = []
    total_pairs = len(pair_results)
    scorable_pairs = 0
    for pair, score in pair_results:
        if score is None:
            continue
        scorable_pairs += 1
        numeric = float(score)
        fold_same, fold_diff = fold_map.setdefault(pair.fold, ([], []))
        if pair.same_person:
            same_scores.append(numeric)
            fold_same.append(numeric)
        else:
            diff_scores.append(numeric)
            fold_diff.append(numeric)
    extra = (float(config_threshold),)
    thresholds = build_threshold_grid(threshold_step, extra=extra)
    curve = tuple(
        verify_metrics_at_threshold(same_scores, diff_scores, threshold)
        for threshold in thresholds
    )
    config_metrics = verify_metrics_at_threshold(
        same_scores, diff_scores, float(config_threshold)
    )
    eer = compute_eer(same_scores, diff_scores)
    cv = cross_validate_folds(fold_map)
    return LfwReport(
        fold_count=effective_fold_count,
        pairs_total=total_pairs,
        scorable_pairs=scorable_pairs,
        unscorable_pairs=total_pairs - scorable_pairs,
        same_total=sum(1 for pair, _ in pair_results if pair.same_person),
        diff_total=sum(1 for pair, _ in pair_results if not pair.same_person),
        scorable_same=len(same_scores),
        scorable_diff=len(diff_scores),
        config_threshold=float(config_threshold),
        config_metrics=config_metrics,
        curve=curve,
        eer=eer,
        cv=cv,
    )


# ---------------------------------------------------------------------------
# 单图提取：运行时质量门控口径 vs 纯嵌入对照口径
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FaceExtractionOutcome:
    ok: bool
    reason: str | None
    embedding: np.ndarray | None
    face_count: int


def _ok_outcome(embedding: np.ndarray, face_count: int) -> FaceExtractionOutcome:
    return FaceExtractionOutcome(
        ok=True, reason=None, embedding=embedding, face_count=face_count
    )


def _failed_outcome(reason: str, face_count: int = 0) -> FaceExtractionOutcome:
    return FaceExtractionOutcome(
        ok=False, reason=reason, embedding=None, face_count=face_count
    )


def _top_detection(detections: Sequence[Any]) -> Any:
    """取检测置信度最高的脸；并列时保留检测器原始顺序中的第一张。"""

    best = detections[0]
    best_score = float(best.score)
    for detection in detections[1:]:
        score = float(detection.score)
        if score > best_score:
            best = detection
            best_score = score
    return best


def _normalize_bbox(raw: Any) -> tuple[float, float, float, float]:
    values = tuple(float(item) for item in raw)
    if len(values) != 4:
        raise ValueError("bbox 必须包含 4 个坐标")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("bbox 包含非有限值")
    return (values[0], values[1], values[2], values[3])


def _is_valid_aligned(aligned: Any) -> bool:
    return (
        isinstance(aligned, np.ndarray)
        and aligned.dtype == np.uint8
        and aligned.ndim == 3
        and aligned.shape == (ALIGNED_FACE_SIZE, ALIGNED_FACE_SIZE, 3)
    )


def _normalize_embedding(raw: Any, expected_dim: int) -> np.ndarray:
    """与运行时 _normalize_embedding 对齐：校验维度、有限性、模长并做 L2 归一化。"""

    vector = np.asarray(raw, dtype=np.float32)
    if vector.ndim != 1 or vector.size != expected_dim:
        raise ValueError(f"嵌入维度非法（期望 {expected_dim}，实际 {vector.shape}）")
    if not np.all(np.isfinite(vector)):
        raise ValueError("嵌入包含非有限值")
    norm = float(np.linalg.norm(vector.astype(np.float64)))
    if norm < 1e-12:
        raise ValueError("嵌入模长接近 0")
    normalized = (vector.astype(np.float64) / norm).astype(np.float32)
    return normalized


def _quality_metrics_or_none(
    *,
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
    det_score: float,
    blur_score: float,
) -> FaceQualityMetrics | None:
    try:
        return build_metrics(
            bbox=bbox,
            frame_width=width,
            frame_height=height,
            det_score=det_score,
            blur_score=blur_score,
        )
    except ValidationError:
        return None


def _quality_reason_code(reason: FaceQualityRejection | None) -> str:
    if reason is None:
        return "quality_rejected"
    return api_quality_code(reason)


def extract_both_faces(
    image: np.ndarray,
    *,
    detector: Any,
    aligner: Any,
    embedder: Any,
    thresholds: QualityThresholds,
) -> tuple[FaceExtractionOutcome, FaceExtractionOutcome]:
    """对单张图片只检测一次，同时给出两种口径的提取结果。

    返回 ``(runtime_outcome, pure_outcome)``：

    - ``runtime``：复用运行时质量门控顺序（与 ``inference/extraction.py`` 一致）：
      0 脸→``no_face``；多脸→``multiple_faces``；预质量（忽略清晰度）→
      关键点/对齐失败→``blurry``；清晰度与完整质量→嵌入失败→``embedding_failed``。
    - ``pure``：跳过质量门控，仅要求检测到脸（多脸取置信度最高者），失败原因
      为 ``no_face`` / ``landmarks_invalid`` / ``alignment_failed`` / ``embedding_failed``。

    注意：``runtime`` 口径的失败原因码复用接口/质量码命名（``api_quality_code``
    口径，如 ``blurry``、``low_detection_score``、``multiple_faces``），与
    ``inference/pipeline.py`` 的拒绝原因码命名（如 ``low_det_score``、
    ``landmarks_invalid``、``alignment_failed``）不同但语义等价、拒绝集合一致；
    对照推理服务日志排障时注意映射。
    """

    height, width = int(image.shape[0]), int(image.shape[1])
    detections = list(detector.detect(image))
    face_count = len(detections)
    if face_count == 0:
        failed = _failed_outcome("no_face", 0)
        return failed, failed

    top = _top_detection(detections)
    top_score = float(top.score)
    bbox: tuple[float, float, float, float] | None
    try:
        bbox = _normalize_bbox(top.bbox)
    except (TypeError, ValueError):
        bbox = None

    points: np.ndarray | None = None
    aligned_valid = False
    blur_score = 0.0
    embedding: np.ndarray | None = None
    expected_dim = int(getattr(embedder, "dim", 512))
    if bbox is not None:
        points, _landmark_reason = validate_landmarks(
            top.landmarks, width=width, height=height, bbox=bbox
        )
        if points is not None:
            aligned = aligner.align(image, points)
            if _is_valid_aligned(aligned):
                aligned_valid = True
                blur_score = float(laplacian_variance(aligned))
                try:
                    embedding = _normalize_embedding(embedder.embed(aligned), expected_dim)
                except Exception:  # noqa: BLE001 - 单图嵌入失败计入失败原因
                    embedding = None

    # 口径 B：跳过质量门控纯嵌入对照。
    if points is None:
        pure = _failed_outcome("landmarks_invalid", face_count)
    elif not aligned_valid:
        pure = _failed_outcome("alignment_failed", face_count)
    elif embedding is None:
        pure = _failed_outcome("embedding_failed", face_count)
    else:
        pure = _ok_outcome(embedding, face_count)

    # 口径 A：运行时质量门控。
    if face_count > 1:
        runtime = _failed_outcome("multiple_faces", face_count)
    elif bbox is None:
        runtime = _failed_outcome("invalid_detection", 1)
    else:
        pre_metrics = _quality_metrics_or_none(
            bbox=bbox,
            width=width,
            height=height,
            det_score=top_score,
            blur_score=0.0,
        )
        if pre_metrics is None:
            runtime = _failed_outcome("invalid_detection", 1)
        else:
            pre_quality = evaluate_recognition_quality(pre_metrics, thresholds)
            if (
                not pre_quality.passed
                and pre_quality.reason is not FaceQualityRejection.BLURRY
            ):
                runtime = _failed_outcome(_quality_reason_code(pre_quality.reason), 1)
            elif points is None or not aligned_valid:
                runtime = _failed_outcome("blurry", 1)
            else:
                full_metrics = _quality_metrics_or_none(
                    bbox=bbox,
                    width=width,
                    height=height,
                    det_score=top_score,
                    blur_score=blur_score,
                )
                if full_metrics is None:
                    runtime = _failed_outcome("invalid_detection", 1)
                else:
                    quality = evaluate_recognition_quality(full_metrics, thresholds)
                    if not quality.passed:
                        runtime = _failed_outcome(_quality_reason_code(quality.reason), 1)
                    elif embedding is None:
                        runtime = _failed_outcome("embedding_failed", 1)
                    else:
                        runtime = _ok_outcome(embedding, 1)
    return runtime, pure


# ---------------------------------------------------------------------------
# 开放集：目录扫描与确定性切分
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IdentityImages:
    identity: str
    images: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SplitEntry:
    relative_path: str
    identity: str
    role: str


@dataclass(frozen=True, slots=True)
class OpenSetSplit:
    seed: int
    min_images: int
    register_count: int
    max_identities: int | None
    stranger_count: int
    total_identities: int
    candidate_identities: int
    eligible_identities: int
    excluded_candidates: int
    selected_identities: tuple[str, ...]
    unregistered_identities: int
    entries: tuple[SplitEntry, ...]
    register_paths: tuple[str, ...]
    genuine_paths: tuple[str, ...]
    stranger_paths: tuple[str, ...]
    stranger_identity_count: int
    stranger_shortfall: int
    split_hash: str


def _stable_key(seed: int, *parts: str) -> str:
    """由固定种子与标签派生稳定排序键（跨平台、跨 Python 版本一致）。"""

    payload = ":".join((str(seed), *parts))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def scan_identity_directories(dataset_dir: Path) -> tuple[IdentityImages, ...]:
    """扫描 ``<身份>/<图片>`` 布局；身份目录与图片均按名称/相对路径排序。"""

    if not dataset_dir.exists():
        raise EvaluationError(f"数据集目录不存在：{dataset_dir}")
    if not dataset_dir.is_dir():
        raise EvaluationError(f"数据集路径不是目录：{dataset_dir}")
    identities: list[IdentityImages] = []
    try:
        children = sorted(dataset_dir.iterdir(), key=lambda entry: entry.name)
    except OSError as exc:
        raise EvaluationError(f"无法读取数据集目录（{exc.__class__.__name__}）") from exc
    for child in children:
        if not child.is_dir():
            continue
        try:
            files = sorted(
                f"{child.name}/{item.name}"
                for item in child.iterdir()
                if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
            )
        except OSError as exc:
            raise EvaluationError(
                f"无法读取身份目录（{exc.__class__.__name__}）"
            ) from exc
        if files:
            identities.append(IdentityImages(identity=child.name, images=tuple(files)))
    if not identities:
        raise EvaluationError(
            "数据集目录下未找到按身份分组的图片（期望 <身份>/<图片> 子目录布局）"
        )
    return tuple(identities)


def compute_split_hash(
    *,
    seed: int,
    min_images: int,
    register_count: int,
    max_identities: int | None,
    stranger_count: int,
    register_paths: Sequence[str],
    genuine_paths: Sequence[str],
    stranger_paths: Sequence[str],
) -> str:
    """切分哈希：模式+seed+参数+三类相对路径排序列表的 canonical JSON sha256 前 12 位。"""

    payload = {
        "mode": "open-set",
        "seed": int(seed),
        "min_images": int(min_images),
        "register_count": int(register_count),
        "max_identities": max_identities,
        "stranger_count": int(stranger_count),
        "register": sorted(register_paths),
        "genuine_queries": sorted(genuine_paths),
        "stranger_queries": sorted(stranger_paths),
    }
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def build_open_set_split(
    dataset_dir: Path,
    *,
    min_images: int = DEFAULT_MIN_IMAGES,
    register_count: int = DEFAULT_REGISTER_COUNT,
    max_identities: int | None = None,
    seed: int = DEFAULT_SEED,
    stranger_count: int = DEFAULT_STRANGER_COUNT,
) -> OpenSetSplit:
    """按固定规则与种子确定性地切分注册图、真匹配查询与陌生人查询。"""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise EvaluationError("seed 必须是整数")
    _validate_int_option("--min-images", min_images, minimum=1)
    _validate_int_option("--register-count", register_count, minimum=1)
    if max_identities is not None:
        _validate_int_option("--max-identities", max_identities, minimum=1)
    _validate_int_option("--stranger-count", stranger_count, minimum=0)

    identities = scan_identity_directories(dataset_dir)
    all_images: dict[str, tuple[str, ...]] = {
        item.identity: item.images for item in identities
    }
    all_identities = [item.identity for item in identities]
    candidates = [
        identity for identity in all_identities if len(all_images[identity]) >= min_images
    ]
    eligible = [
        identity for identity in candidates if len(all_images[identity]) > register_count
    ]
    excluded_candidates = len(candidates) - len(eligible)
    if not eligible:
        raise EvaluationError(
            "没有满足条件的身份：需图片数 >= "
            f"min_images({min_images}) 且 > register_count({register_count})；"
            f"候选身份 {len(candidates)} 个中可用身份为 0"
        )

    ordered_eligible = sorted(
        eligible, key=lambda identity: (_stable_key(seed, "identity", identity), identity)
    )
    chosen = (
        ordered_eligible[:max_identities]
        if max_identities is not None
        else ordered_eligible
    )
    selected_identities = tuple(sorted(chosen))

    entries: list[SplitEntry] = []
    register_paths: list[str] = []
    genuine_paths: list[str] = []
    for identity in selected_identities:
        images = all_images[identity]
        ordered_images = sorted(
            images,
            key=lambda path: (_stable_key(seed, "register", identity, path), path),
        )
        register_set = set(ordered_images[:register_count])
        register_list = sorted(register_set)
        query_list = sorted(path for path in images if path not in register_set)
        for path in register_list:
            entries.append(
                SplitEntry(relative_path=path, identity=identity, role=ROLE_REGISTER)
            )
            register_paths.append(path)
        for path in query_list:
            entries.append(
                SplitEntry(relative_path=path, identity=identity, role=ROLE_GENUINE)
            )
            genuine_paths.append(path)

    registered_set = set(selected_identities)
    unregistered = [identity for identity in all_identities if identity not in registered_set]
    stranger_records: list[tuple[str, str]] = []
    used_paths: set[str] = set()
    if stranger_count > 0 and unregistered:
        first_pass = sorted(
            unregistered,
            key=lambda identity: (_stable_key(seed, "stranger-identity", identity), identity),
        )
        for identity in first_pass:
            if len(stranger_records) >= stranger_count:
                break
            images = all_images[identity]
            chosen_image = min(
                images,
                key=lambda path: (_stable_key(seed, "stranger-image", identity, path), path),
            )
            stranger_records.append((chosen_image, identity))
            used_paths.add(chosen_image)
        if len(stranger_records) < stranger_count:
            remaining = [
                (path, identity)
                for identity in unregistered
                for path in all_images[identity]
                if path not in used_paths
            ]
            remaining.sort(
                key=lambda item: (_stable_key(seed, "stranger-extra", item[0]), item[0])
            )
            needed = stranger_count - len(stranger_records)
            for path, identity in remaining[:needed]:
                stranger_records.append((path, identity))
                used_paths.add(path)
    stranger_records.sort(key=lambda item: item[0])
    for path, identity in stranger_records:
        entries.append(
            SplitEntry(relative_path=path, identity=identity, role=ROLE_STRANGER)
        )
    stranger_paths = tuple(path for path, _ in stranger_records)
    stranger_identity_count = len({identity for _, identity in stranger_records})
    stranger_shortfall = max(0, stranger_count - len(stranger_records))

    split_hash = compute_split_hash(
        seed=seed,
        min_images=min_images,
        register_count=register_count,
        max_identities=max_identities,
        stranger_count=stranger_count,
        register_paths=register_paths,
        genuine_paths=genuine_paths,
        stranger_paths=stranger_paths,
    )
    return OpenSetSplit(
        seed=seed,
        min_images=min_images,
        register_count=register_count,
        max_identities=max_identities,
        stranger_count=stranger_count,
        total_identities=len(all_identities),
        candidate_identities=len(candidates),
        eligible_identities=len(eligible),
        excluded_candidates=excluded_candidates,
        selected_identities=selected_identities,
        unregistered_identities=len(unregistered),
        entries=tuple(entries),
        register_paths=tuple(register_paths),
        genuine_paths=tuple(genuine_paths),
        stranger_paths=stranger_paths,
        stranger_identity_count=stranger_identity_count,
        stranger_shortfall=stranger_shortfall,
        split_hash=split_hash,
    )


def scan_all_images(dataset_dir: Path) -> tuple[str, ...]:
    """递归扫描目录下全部常见扩展名图片，返回排序后的相对路径。"""

    if not dataset_dir.exists():
        raise EvaluationError(f"数据集目录不存在：{dataset_dir}")
    if not dataset_dir.is_dir():
        raise EvaluationError(f"数据集路径不是目录：{dataset_dir}")
    try:
        images = sorted(
            path.relative_to(dataset_dir).as_posix()
            for path in dataset_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    except OSError as exc:
        raise EvaluationError(f"无法扫描数据集目录（{exc.__class__.__name__}）") from exc
    if not images:
        raise EvaluationError("数据集目录下未找到可用的图片文件")
    return tuple(images)


# ---------------------------------------------------------------------------
# 开放集匹配与指标（纯函数）
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GalleryIndex:
    matrix: np.ndarray
    person_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class QueryMatch:
    top1_person: str
    top1_score: float
    top2_person: str | None
    top2_score: float | None
    person_scores: dict[str, float]


@dataclass(frozen=True, slots=True)
class GenuineMatch:
    identity: str
    top1_person: str
    top1_score: float
    true_score: float


@dataclass(frozen=True, slots=True)
class StrangerMatch:
    top1_person: str
    top1_score: float


@dataclass(frozen=True, slots=True)
class OpenSetPoint:
    threshold: float
    tar: float
    frr: float
    far: float
    misidentification_rate: float
    correct_accepts: int
    wrong_accepts: int
    stranger_accepts: int
    genuine_total: int
    stranger_total: int


@dataclass(frozen=True, slots=True)
class DistributionStats:
    count: int
    minimum: float
    p5: float
    median: float
    mean: float
    maximum: float
    p95: float
    p99: float


@dataclass(frozen=True, slots=True)
class ThresholdRecommendation:
    candidate_threshold: float
    raw_candidate: float
    safety_margin: float
    max_impostor: float
    genuine_p5: float
    safe: bool
    genuine_below_candidate_rate: float
    reason: str


@dataclass(frozen=True, slots=True)
class PolicyEvaluation:
    policy: str
    total_images: int
    extracted_images: int
    coverage: float
    reason_counts: tuple[tuple[str, int], ...]
    register_images_total: int
    register_images_used: int
    registered_identities_total: int
    registered_identities_with_template: int
    gallery_templates: int
    gallery_empty: bool
    genuine_total: int
    genuine_extracted: int
    genuine_evaluable: int
    genuine_without_template: int
    stranger_total: int
    stranger_extracted: int
    stranger_evaluated: int
    rank1_accuracy: float | None
    rank1_correct: int
    config_threshold: float
    config_point: OpenSetPoint | None
    recommendation: ThresholdRecommendation | None
    recommendation_point: OpenSetPoint | None
    table: tuple[OpenSetPoint, ...]
    genuine_distribution: DistributionStats | None
    impostor_distribution: DistributionStats | None


def percentile(values: Sequence[float], q: float) -> float:
    """线性插值百分位（与 numpy.percentile 默认口径一致）；``q`` 取 0~100。"""

    data = sorted(float(value) for value in values)
    if not data:
        raise ValueError("values 不能为空")
    if not math.isfinite(q) or q < 0.0 or q > 100.0:
        raise ValueError("q 必须在 0~100 范围内")
    if len(data) == 1:
        return data[0]
    position = (len(data) - 1) * (q / 100.0)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return data[lower]
    fraction = position - lower
    return data[lower] + (data[upper] - data[lower]) * fraction


def summarize_latencies(values_ms: Sequence[float]) -> LatencyStats | None:
    data = [float(value) for value in values_ms]
    if not data:
        return None
    mean_ms = sum(data) / len(data)
    p95_ms = percentile(data, 95.0)
    frames_per_second = 1000.0 / mean_ms if mean_ms > 0.0 else 0.0
    return LatencyStats(
        count=len(data),
        mean_ms=mean_ms,
        p95_ms=p95_ms,
        frames_per_second=frames_per_second,
    )


def describe_distribution(values: Sequence[float]) -> DistributionStats | None:
    data = [float(value) for value in values]
    if not data:
        return None
    ordered = sorted(data)
    return DistributionStats(
        count=len(ordered),
        minimum=ordered[0],
        p5=percentile(ordered, 5.0),
        median=percentile(ordered, 50.0),
        mean=sum(ordered) / len(ordered),
        maximum=ordered[-1],
        p95=percentile(ordered, 95.0),
        p99=percentile(ordered, 99.0),
    )


def build_gallery_index(
    vectors: Sequence[np.ndarray], person_ids: Sequence[str]
) -> GalleryIndex:
    """构建不可变底库矩阵（每行 L2 归一化），支持每人多个模板。"""

    if len(vectors) == 0 or len(vectors) != len(person_ids):
        raise ValueError("底库模板与人员编号数量必须一致且非空")
    normalized_rows: list[np.ndarray] = []
    expected_dim: int | None = None
    for vector in vectors:
        row = np.asarray(vector, dtype=np.float64).reshape(-1)
        if expected_dim is None:
            expected_dim = row.size
        if row.size == 0 or row.size != expected_dim:
            raise ValueError("底库模板向量维度不一致或为空")
        if not np.all(np.isfinite(row)):
            raise ValueError("底库模板向量包含非有限值")
        norm = float(np.linalg.norm(row))
        if norm < 1e-12:
            raise ValueError("底库模板向量模长接近 0")
        normalized_rows.append(row / norm)
    matrix = np.stack(normalized_rows, axis=0).astype(np.float64)
    return GalleryIndex(matrix=matrix, person_ids=tuple(str(pid) for pid in person_ids))


def match_query(index: GalleryIndex, query_embedding: np.ndarray) -> QueryMatch:
    """查询向量与底库全部模板算余弦相似度，每人取最高分并给出 top1/top2 人员。"""

    query = np.asarray(query_embedding, dtype=np.float64).reshape(-1)
    if query.size == 0 or query.size != index.matrix.shape[1]:
        raise ValueError("查询向量维度与底库模板不一致")
    if not np.all(np.isfinite(query)):
        raise ValueError("查询向量包含非有限值")
    norm = float(np.linalg.norm(query))
    if norm < 1e-12:
        raise ValueError("查询向量模长接近 0")
    scores = index.matrix @ (query / norm)
    person_scores: dict[str, float] = {}
    for person, score in zip(index.person_ids, scores, strict=True):
        value = max(-1.0, min(1.0, float(score)))
        previous = person_scores.get(person)
        if previous is None or value > previous:
            person_scores[person] = value
    ranked = sorted(person_scores.items(), key=lambda item: (-item[1], item[0]))
    top1_person, top1_score = ranked[0]
    if len(ranked) > 1:
        top2_person, top2_score = ranked[1]
    else:
        top2_person, top2_score = None, None
    return QueryMatch(
        top1_person=top1_person,
        top1_score=top1_score,
        top2_person=top2_person,
        top2_score=top2_score,
        person_scores=person_scores,
    )


def open_set_metrics_at_threshold(
    genuine_matches: Sequence[GenuineMatch],
    stranger_matches: Sequence[StrangerMatch],
    threshold: float,
) -> OpenSetPoint:
    """开放集指标：TAR/FRR 针对真匹配，FAR 针对陌生人，误识别率为真匹配 top1 错人且被接受。"""

    genuine = list(genuine_matches)
    strangers = list(stranger_matches)
    genuine_total = len(genuine)
    stranger_total = len(strangers)
    correct_accepts = sum(
        1
        for match in genuine
        if match.top1_person == match.identity and match.top1_score >= threshold
    )
    wrong_accepts = sum(
        1
        for match in genuine
        if match.top1_person != match.identity and match.top1_score >= threshold
    )
    stranger_accepts = sum(
        1 for match in strangers if match.top1_score >= threshold
    )
    tar = correct_accepts / genuine_total if genuine_total else 0.0
    frr = 1.0 - tar if genuine_total else 0.0
    far = stranger_accepts / stranger_total if stranger_total else 0.0
    misidentification_rate = wrong_accepts / genuine_total if genuine_total else 0.0
    return OpenSetPoint(
        threshold=float(threshold),
        tar=tar,
        frr=frr,
        far=far,
        misidentification_rate=misidentification_rate,
        correct_accepts=correct_accepts,
        wrong_accepts=wrong_accepts,
        stranger_accepts=stranger_accepts,
        genuine_total=genuine_total,
        stranger_total=stranger_total,
    )


def rank1_accuracy(genuine_matches: Sequence[GenuineMatch]) -> tuple[float | None, int]:
    total = len(genuine_matches)
    if total == 0:
        return None, 0
    correct = sum(
        1 for match in genuine_matches if match.top1_person == match.identity
    )
    return correct / total, correct


def recommend_threshold(
    genuine_scores: Sequence[float],
    impostor_scores: Sequence[float],
    safety_margin: float = DEFAULT_SAFETY_MARGIN,
) -> ThresholdRecommendation | None:
    """误接受优先的推荐阈值：候选 = max(冒充分数) + 安全间隔（3 位小数），须 <= 真匹配 P5。"""

    genuine = [float(value) for value in genuine_scores]
    impostor = [float(value) for value in impostor_scores]
    if not genuine or not impostor:
        return None
    margin = float(safety_margin)
    max_impostor = max(impostor)
    genuine_p5 = percentile(genuine, 5.0)
    raw_candidate = round(max_impostor + margin, 3)
    candidate = max(-1.0, min(1.0, raw_candidate))
    below = sum(1 for value in genuine if value < candidate) / len(genuine)
    safe = candidate <= genuine_p5
    reason = (
        "存在安全阈值：候选值不高于真匹配 P5"
        if safe
        else "分布重叠，无安全阈值，优先改进注册照质量"
    )
    return ThresholdRecommendation(
        candidate_threshold=candidate,
        raw_candidate=raw_candidate,
        safety_margin=margin,
        max_impostor=max_impostor,
        genuine_p5=genuine_p5,
        safe=safe,
        genuine_below_candidate_rate=below,
        reason=reason,
    )


def _find_point(
    table: Sequence[OpenSetPoint], threshold: float
) -> OpenSetPoint | None:
    for point in table:
        if _same_threshold(point.threshold, threshold):
            return point
    return None


def evaluate_open_set_policy(
    split: OpenSetSplit,
    outcomes: Mapping[str, FaceExtractionOutcome],
    *,
    policy: str,
    threshold_step: float,
    config_threshold: float,
    safety_margin: float,
) -> PolicyEvaluation:
    """按给定口径汇总覆盖率、原因分布、匹配指标、阈值扫描与推荐阈值。"""

    register_entries = [
        entry for entry in split.entries if entry.role == ROLE_REGISTER
    ]
    genuine_entries = [entry for entry in split.entries if entry.role == ROLE_GENUINE]
    stranger_entries = [
        entry for entry in split.entries if entry.role == ROLE_STRANGER
    ]
    total_images = len(split.entries)
    extracted_images = sum(
        1 for entry in split.entries if outcomes[entry.relative_path].ok
    )
    coverage = extracted_images / total_images if total_images else 0.0
    failure_counter: Counter[str] = Counter()
    for entry in split.entries:
        outcome = outcomes[entry.relative_path]
        if not outcome.ok:
            failure_counter[outcome.reason or "unknown"] += 1
    reason_counts = _ordered_reason_counts(failure_counter)

    template_vectors: list[np.ndarray] = []
    template_persons: list[str] = []
    identities_with_template: set[str] = set()
    for entry in register_entries:
        outcome = outcomes[entry.relative_path]
        if outcome.ok and outcome.embedding is not None:
            template_vectors.append(outcome.embedding)
            template_persons.append(entry.identity)
            identities_with_template.add(entry.identity)
    register_images_used = len(template_vectors)
    gallery: GalleryIndex | None = None
    if template_vectors:
        gallery = build_gallery_index(template_vectors, template_persons)

    genuine_matches: list[GenuineMatch] = []
    genuine_extracted = 0
    genuine_without_template = 0
    for entry in genuine_entries:
        outcome = outcomes[entry.relative_path]
        if not outcome.ok or outcome.embedding is None:
            continue
        genuine_extracted += 1
        if gallery is None or entry.identity not in identities_with_template:
            genuine_without_template += 1
            continue
        query_match = match_query(gallery, outcome.embedding)
        true_score = query_match.person_scores.get(entry.identity)
        if true_score is None:
            genuine_without_template += 1
            continue
        genuine_matches.append(
            GenuineMatch(
                identity=entry.identity,
                top1_person=query_match.top1_person,
                top1_score=query_match.top1_score,
                true_score=true_score,
            )
        )

    stranger_matches: list[StrangerMatch] = []
    stranger_extracted = 0
    for entry in stranger_entries:
        outcome = outcomes[entry.relative_path]
        if not outcome.ok or outcome.embedding is None:
            continue
        stranger_extracted += 1
        if gallery is None:
            continue
        query_match = match_query(gallery, outcome.embedding)
        stranger_matches.append(
            StrangerMatch(
                top1_person=query_match.top1_person,
                top1_score=query_match.top1_score,
            )
        )

    rank1, rank1_correct = rank1_accuracy(genuine_matches)
    genuine_distribution = describe_distribution(
        [match.true_score for match in genuine_matches]
    )
    impostor_distribution = describe_distribution(
        [match.top1_score for match in stranger_matches]
    )
    recommendation = recommend_threshold(
        [match.true_score for match in genuine_matches],
        [match.top1_score for match in stranger_matches],
        safety_margin,
    )
    table: tuple[OpenSetPoint, ...] = ()
    config_point: OpenSetPoint | None = None
    recommendation_point: OpenSetPoint | None = None
    if gallery is not None:
        extra: list[float] = [float(config_threshold)]
        if recommendation is not None:
            extra.append(recommendation.candidate_threshold)
        thresholds = build_threshold_grid(threshold_step, extra=extra)
        table = tuple(
            open_set_metrics_at_threshold(genuine_matches, stranger_matches, threshold)
            for threshold in thresholds
        )
        config_point = _find_point(table, float(config_threshold))
        if recommendation is not None:
            recommendation_point = _find_point(
                table, recommendation.candidate_threshold
            )
    return PolicyEvaluation(
        policy=policy,
        total_images=total_images,
        extracted_images=extracted_images,
        coverage=coverage,
        reason_counts=reason_counts,
        register_images_total=len(register_entries),
        register_images_used=register_images_used,
        registered_identities_total=len(split.selected_identities),
        registered_identities_with_template=len(identities_with_template),
        gallery_templates=len(template_vectors),
        gallery_empty=gallery is None,
        genuine_total=len(genuine_entries),
        genuine_extracted=genuine_extracted,
        genuine_evaluable=len(genuine_matches),
        genuine_without_template=genuine_without_template,
        stranger_total=len(stranger_entries),
        stranger_extracted=stranger_extracted,
        stranger_evaluated=len(stranger_matches),
        rank1_accuracy=rank1,
        rank1_correct=rank1_correct,
        config_threshold=float(config_threshold),
        config_point=config_point,
        recommendation=recommendation,
        recommendation_point=recommendation_point,
        table=table,
        genuine_distribution=genuine_distribution,
        impostor_distribution=impostor_distribution,
    )


# ---------------------------------------------------------------------------
# 性能基准（纯函数）
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LatencyStats:
    count: int
    mean_ms: float
    p95_ms: float
    frames_per_second: float


@dataclass(frozen=True, slots=True)
class BenchmarkMeasurement:
    samples_total: int
    samples_detected: int
    samples_embedded: int
    detect: LatencyStats | None
    align_embed: LatencyStats | None
    total: LatencyStats | None


def benchmark_samples(
    images: Sequence[Any],
    *,
    detector: Any,
    aligner: Any,
    embedder: Any,
    warmup_repeats: int = BENCHMARK_WARMUP_SAMPLE_REPEATS,
    perf_counter: Callable[[], float] = time.perf_counter,
) -> BenchmarkMeasurement:
    """测量逐图检测、对齐+嵌入与合计耗时（毫秒）。

    - 预热：先对「首个能成功检测并完成对齐的样本」执行 ``warmup_repeats`` 轮
      检测 → 选取最高分脸 → 对齐 → 嵌入，全部不计时；无此类样本时跳过预热。
    - 计时：每张图分别计时 ``detect`` 与（检测到脸后选最高分脸）``align+embed``；
      无脸样本只计入 detect 统计，不进入 align+embed / 合计统计。
    - ``total_ms = detect_ms + align_embed_ms``（合计统计仅含成功嵌入的样本）。
    """

    if isinstance(warmup_repeats, bool) or not isinstance(warmup_repeats, int):
        raise ValueError("warmup_repeats 必须是整数")
    if warmup_repeats < 0:
        raise ValueError("warmup_repeats 不能为负数")

    if warmup_repeats > 0:
        for image in images:
            detections = list(detector.detect(image))
            if not detections:
                continue
            top = _top_detection(detections)
            landmarks = getattr(top, "landmarks", None)
            aligned = aligner.align(image, landmarks) if landmarks is not None else None
            if not _is_valid_aligned(aligned):
                continue
            embedder.embed(aligned)
            for _ in range(warmup_repeats - 1):
                warm_detections = list(detector.detect(image))
                if not warm_detections:
                    break
                warm_top = _top_detection(warm_detections)
                warm_landmarks = getattr(warm_top, "landmarks", None)
                warm_aligned = (
                    aligner.align(image, warm_landmarks)
                    if warm_landmarks is not None
                    else None
                )
                if _is_valid_aligned(warm_aligned):
                    embedder.embed(warm_aligned)
            break

    detect_times: list[float] = []
    align_times: list[float] = []
    total_times: list[float] = []
    samples_detected = 0
    samples_embedded = 0

    for image in images:
        start = perf_counter()
        detections = list(detector.detect(image))
        detect_end = perf_counter()
        detect_ms = (detect_end - start) * 1000.0
        detect_times.append(detect_ms)
        if not detections:
            continue
        samples_detected += 1
        top = _top_detection(detections)
        landmarks = getattr(top, "landmarks", None)
        align_start = perf_counter()
        aligned = aligner.align(image, landmarks) if landmarks is not None else None
        if not _is_valid_aligned(aligned):
            continue
        try:
            embedding = embedder.embed(aligned)
        except Exception:  # noqa: BLE001 - 单样本嵌入异常只跳过该样本，不打印敏感数据
            continue
        embed_end = perf_counter()
        if embedding is None or np.asarray(embedding).size == 0:
            continue
        align_ms = (embed_end - align_start) * 1000.0
        align_times.append(align_ms)
        total_times.append(detect_ms + align_ms)
        samples_embedded += 1

    return BenchmarkMeasurement(
        samples_total=len(images),
        samples_detected=samples_detected,
        samples_embedded=samples_embedded,
        detect=summarize_latencies(detect_times),
        align_embed=summarize_latencies(align_times),
        total=summarize_latencies(total_times),
    )


def parse_provider_specs(
    values: Sequence[str] | None,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """解析 ``--providers``；未提供时默认依次测试 CPU 与 GPU（CUDA→CPU）。"""

    if not values:
        return DEFAULT_BENCHMARK_SPECS
    specs: list[tuple[str, tuple[str, ...]]] = []
    for index, raw in enumerate(values, start=1):
        parts = tuple(part.strip() for part in raw.split(",") if part.strip())
        if not parts:
            raise EvaluationError(
                f"第 {index} 组 --providers 为空，请提供 ExecutionProvider 名称"
            )
        label = f"自定义{index}（{'+'.join(parts)}）"
        specs.append((label, parts))
    return tuple(specs)


def provider_is_cuda(name: str) -> bool:
    return "cuda" in name.strip().lower()


# ---------------------------------------------------------------------------
# 报告格式化与 JSON 序列化辅助
# ---------------------------------------------------------------------------


def _verify_metrics_to_dict(metrics: VerifyMetrics) -> dict[str, Any]:
    return {
        "threshold": metrics.threshold,
        "accuracy": metrics.accuracy if metrics.total else None,
        "tar": metrics.tar,
        "far": metrics.far,
        "frr": metrics.frr,
        "correct": metrics.correct,
        "total": metrics.total,
        "same_total": metrics.same_total,
        "diff_total": metrics.diff_total,
    }


def _point_to_dict(
    point: OpenSetPoint,
    *,
    config_threshold: float,
    recommended_threshold: float | None,
) -> dict[str, Any]:
    return {
        "threshold": point.threshold,
        "tar": point.tar,
        "frr": point.frr,
        "far": point.far,
        "misidentification_rate": point.misidentification_rate,
        "correct_accepts": point.correct_accepts,
        "wrong_accepts": point.wrong_accepts,
        "stranger_accepts": point.stranger_accepts,
        "genuine_total": point.genuine_total,
        "stranger_total": point.stranger_total,
        "is_config_threshold": _same_threshold(point.threshold, config_threshold),
        "is_recommended": recommended_threshold is not None
        and _same_threshold(point.threshold, recommended_threshold),
    }


def _distribution_to_dict(distribution: DistributionStats | None) -> dict[str, Any] | None:
    if distribution is None:
        return None
    return {
        "count": distribution.count,
        "min": distribution.minimum,
        "p5": distribution.p5,
        "median": distribution.median,
        "mean": distribution.mean,
        "max": distribution.maximum,
        "p95": distribution.p95,
        "p99": distribution.p99,
    }


def _recommendation_to_dict(
    recommendation: ThresholdRecommendation | None,
) -> dict[str, Any] | None:
    if recommendation is None:
        return None
    return {
        "candidate_threshold": recommendation.candidate_threshold,
        "raw_candidate": recommendation.raw_candidate,
        "safety_margin": recommendation.safety_margin,
        "max_impostor": recommendation.max_impostor,
        "genuine_p5": recommendation.genuine_p5,
        "safe": recommendation.safe,
        "genuine_below_candidate_rate": recommendation.genuine_below_candidate_rate,
        "reason": recommendation.reason,
    }


def _policy_to_dict(evaluation: PolicyEvaluation) -> dict[str, Any]:
    recommended = (
        evaluation.recommendation.candidate_threshold
        if evaluation.recommendation is not None
        else None
    )
    return {
        "policy": evaluation.policy,
        "coverage": {
            "total_images": evaluation.total_images,
            "extracted_images": evaluation.extracted_images,
            "coverage": evaluation.coverage,
            "reason_counts": dict(evaluation.reason_counts),
        },
        "gallery": {
            "register_images_total": evaluation.register_images_total,
            "register_images_used": evaluation.register_images_used,
            "registered_identities_total": evaluation.registered_identities_total,
            "registered_identities_with_template": (
                evaluation.registered_identities_with_template
            ),
            "templates": evaluation.gallery_templates,
            "empty": evaluation.gallery_empty,
        },
        "genuine_queries": {
            "total": evaluation.genuine_total,
            "extracted": evaluation.genuine_extracted,
            "evaluable": evaluation.genuine_evaluable,
            "without_template": evaluation.genuine_without_template,
            "rank1_accuracy": evaluation.rank1_accuracy,
            "rank1_correct": evaluation.rank1_correct,
        },
        "stranger_queries": {
            "total": evaluation.stranger_total,
            "extracted": evaluation.stranger_extracted,
            "evaluated": evaluation.stranger_evaluated,
        },
        "config_threshold": evaluation.config_threshold,
        "config_point": (
            _point_to_dict(
                evaluation.config_point,
                config_threshold=evaluation.config_threshold,
                recommended_threshold=recommended,
            )
            if evaluation.config_point is not None
            else None
        ),
        "recommendation": _recommendation_to_dict(evaluation.recommendation),
        "recommendation_point": (
            _point_to_dict(
                evaluation.recommendation_point,
                config_threshold=evaluation.config_threshold,
                recommended_threshold=recommended,
            )
            if evaluation.recommendation_point is not None
            else None
        ),
        "distribution": {
            "genuine_true_scores": _distribution_to_dict(
                evaluation.genuine_distribution
            ),
            "impostor_top1_scores": _distribution_to_dict(
                evaluation.impostor_distribution
            ),
        },
        "threshold_table": [
            _point_to_dict(
                point,
                config_threshold=evaluation.config_threshold,
                recommended_threshold=recommended,
            )
            for point in evaluation.table
        ],
    }


def _split_summary_to_dict(split: OpenSetSplit) -> dict[str, Any]:
    return {
        "split_hash": split.split_hash,
        "parameters": {
            "seed": split.seed,
            "min_images": split.min_images,
            "register_count": split.register_count,
            "max_identities": split.max_identities,
            "stranger_count": split.stranger_count,
        },
        "total_identities": split.total_identities,
        "candidate_identities": split.candidate_identities,
        "eligible_identities": split.eligible_identities,
        "excluded_candidates": split.excluded_candidates,
        "selected_identities": list(split.selected_identities),
        "unregistered_identities": split.unregistered_identities,
        "register_images": len(split.register_paths),
        "genuine_query_images": len(split.genuine_paths),
        "stranger_query_images": len(split.stranger_paths),
        "stranger_identities": split.stranger_identity_count,
        "stranger_shortfall": split.stranger_shortfall,
    }


def _split_out_payload(split: OpenSetSplit) -> dict[str, Any]:
    return {
        "mode": "open-set",
        "split_hash": split.split_hash,
        "parameters": {
            "seed": split.seed,
            "min_images": split.min_images,
            "register_count": split.register_count,
            "max_identities": split.max_identities,
            "stranger_count": split.stranger_count,
        },
        "summary": _split_summary_to_dict(split),
        "registered_identities": list(split.selected_identities),
        "entries": [
            {
                "path": entry.relative_path,
                "identity": entry.identity,
                "role": entry.role,
            }
            for entry in split.entries
        ],
    }


def _latency_to_dict(stats: LatencyStats | None) -> dict[str, Any] | None:
    if stats is None:
        return None
    return {
        "count": stats.count,
        "mean_ms": stats.mean_ms,
        "p95_ms": stats.p95_ms,
        "frames_per_second": stats.frames_per_second,
    }


def format_lfw_report(
    report: LfwReport,
    *,
    config_path: str,
    dataset_dir: Path,
    pairs_file: Path,
    quality_mode: str,
    embedder_version: str,
    unique_images: int,
    failed_images: int,
    reason_counts: Sequence[tuple[str, int]],
) -> str:
    lines: list[str] = [
        "LFW 人脸验证评测",
        f"  配置文件：{config_path}",
        f"  数据集目录：{dataset_dir}",
        f"  pairs 文件：{pairs_file}",
        "  提取口径："
        + (
            "运行时质量门控（--quality-mode runtime）"
            if quality_mode == "runtime"
            else "仅检测→选脸→对齐→嵌入（不做质量门控，标准 LFW 验证协议）"
        ),
        f"  embedder_version：{embedder_version}",
        (
            f"  配对：总计 {report.pairs_total} 对（同人 {report.same_total} / "
            f"异人 {report.diff_total}）；可评估 {report.scorable_pairs} 对"
            f"（同人 {report.scorable_same} / 异人 {report.scorable_diff}），"
            f"不可评估 {report.unscorable_pairs} 对"
        ),
        (
            f"  图像：唯一图片 {unique_images} 张，提取失败 {failed_images} 张"
            f"（{_format_reason_counts(reason_counts)}），影响配对 {report.unscorable_pairs} 对"
        ),
    ]
    config_metrics = report.config_metrics
    if config_metrics.total:
        lines.append(
            f"  当前配置阈值 {report.config_threshold:.3f}：准确率 "
            f"{config_metrics.accuracy:.4f}（正确 {config_metrics.correct}/"
            f"{config_metrics.total}），TAR={config_metrics.tar:.4f}，"
            f"FAR={config_metrics.far:.4f}"
        )
    else:
        lines.append(
            f"  当前配置阈值 {report.config_threshold:.3f}：无可评估配对，准确率 N/A"
        )
    if report.eer is not None:
        lines.append(
            f"  EER：{report.eer.eer:.4f}（阈值 {report.eer.threshold:.3f}，"
            f"FAR={report.eer.far:.4f}，FRR={report.eer.frr:.4f}）"
        )
    else:
        lines.append("  EER：N/A（缺少可评估的同人/异人配对）")

    cv = report.cv
    lines.append(
        f"  {report.fold_count} 折交叉验证准确率：合并准确率 "
        f"{_format_rate(cv.pooled_accuracy)}（正确 {cv.pooled_correct}/"
        f"{cv.pooled_total}），折均准确率 {_format_rate(cv.mean_fold_accuracy)}"
    )
    lines.append("    | 折 | 训练选择阈值 | 测试准确率 | 测试正确/总数 | 训练对数 |")
    lines.append("    | --- | --- | --- | --- | --- |")
    for fold in cv.folds:
        threshold_text = "N/A" if fold.threshold is None else f"{fold.threshold:.3f}"
        if fold.accuracy is None:
            accuracy_text = "N/A"
            correct_text = f"N/A/{fold.total}"
        else:
            accuracy_text = f"{fold.accuracy:.4f}"
            correct_text = f"{fold.correct}/{fold.total}"
        lines.append(
            f"    | {fold.fold} | {threshold_text} | {accuracy_text} | "
            f"{correct_text} | {fold.training_pairs} |"
        )

    lines.append("  准确率随阈值变化（0.0~1.0 网格，含当前配置阈值）：")
    lines.append("    | 阈值 | 准确率 | TAR | FAR |")
    lines.append("    | --- | --- | --- | --- |")
    for point in report.curve:
        cell = _threshold_cell(
            point.threshold, config_threshold=report.config_threshold
        )
        if point.total == 0:
            lines.append(f"    | {cell} | N/A | N/A | N/A |")
        else:
            lines.append(
                f"    | {cell} | {point.accuracy:.4f} | {point.tar:.4f} | "
                f"{point.far:.4f} |"
            )
    lines.append(
        "  注：* 当前配置阈值 recognition.similarity_threshold；"
        "准确率/TAR/FAR 取值范围 0~1。"
    )
    return "\n".join(lines)


def _format_policy_lines(evaluation: PolicyEvaluation) -> list[str]:
    if evaluation.policy == POLICY_RUNTIME:
        title = "口径 A：运行时质量门控"
    else:
        title = "口径 B：跳过质量门控（仅检测→最高分脸对齐→嵌入）"
    lines: list[str] = [
        f"[{title}]",
        (
            f"  覆盖率：提取成功 {evaluation.extracted_images}/"
            f"{evaluation.total_images}（{evaluation.coverage:.2%}）；"
            f"提取失败原因：{_format_reason_counts(evaluation.reason_counts)}"
        ),
        (
            f"  底库模板：{evaluation.register_images_used}/"
            f"{evaluation.register_images_total} 张注册图可用；"
            f"{evaluation.registered_identities_with_template}/"
            f"{evaluation.registered_identities_total} 个注册身份有模板"
            f"（共 {evaluation.gallery_templates} 个模板）"
        ),
        (
            f"  真匹配查询：总计 {evaluation.genuine_total}，提取成功 "
            f"{evaluation.genuine_extracted}，可评估 {evaluation.genuine_evaluable}"
            f"（真实身份无模板 {evaluation.genuine_without_template}）"
        ),
        (
            f"  陌生人查询：总计 {evaluation.stranger_total}，提取成功 "
            f"{evaluation.stranger_extracted}，可评估 {evaluation.stranger_evaluated}"
        ),
    ]
    if evaluation.gallery_empty or evaluation.config_point is None:
        lines.append("  底库为空，无法计算 Rank-1、阈值曲线与推荐阈值。")
        return lines

    lines.append(
        f"  Rank-1 准确率：{_format_rate(evaluation.rank1_accuracy)}"
        f"（正确 {evaluation.rank1_correct}/{evaluation.genuine_evaluable}）"
    )
    config_point = evaluation.config_point
    no_genuine = evaluation.genuine_evaluable == 0
    if no_genuine:
        tar_frr_text = "TAR=N/A，FRR=N/A（无可评估真匹配）"
    else:
        tar_frr_text = f"TAR={config_point.tar:.4f}，FRR={config_point.frr:.4f}"
    lines.append(
        f"  当前配置阈值 {config_point.threshold:.3f}*：{tar_frr_text}，"
        f"FAR={config_point.far:.4f}，"
        f"误识别率={config_point.misidentification_rate:.4f}"
    )
    genuine_dist = evaluation.genuine_distribution
    if genuine_dist is not None:
        lines.append(
            f"  真匹配分数分布（真实身份分数，n={genuine_dist.count}）："
            f"min={genuine_dist.minimum:.4f}，P5={genuine_dist.p5:.4f}，"
            f"median={genuine_dist.median:.4f}，mean={genuine_dist.mean:.4f}"
        )
    else:
        lines.append("  真匹配分数分布：N/A（无可评估真匹配）")
    impostor_dist = evaluation.impostor_distribution
    if impostor_dist is not None:
        lines.append(
            f"  冒充分数分布（陌生人 top1 分数，n={impostor_dist.count}）："
            f"max={impostor_dist.maximum:.4f}，P95={impostor_dist.p95:.4f}，"
            f"P99={impostor_dist.p99:.4f}，mean={impostor_dist.mean:.4f}"
        )
    else:
        lines.append("  冒充分数分布：N/A（无可评估陌生人查询）")

    recommendation = evaluation.recommendation
    recommendation_point = evaluation.recommendation_point
    if recommendation is None:
        lines.append("  推荐阈值：N/A（缺少可评估的真匹配或陌生人查询，无法给出推荐）")
    elif recommendation.safe:
        point_text = ""
        if recommendation_point is not None:
            point_text = (
                f"；该阈值下 TAR={recommendation_point.tar:.4f}，"
                f"FRR={recommendation_point.frr:.4f}，"
                f"FAR={recommendation_point.far:.4f}，"
                f"误识别率={recommendation_point.misidentification_rate:.4f}"
            )
        lines.append(
            f"  推荐阈值：{recommendation.candidate_threshold:.3f}**"
            f"（max 冒充分数 {recommendation.max_impostor:.4f} + 安全间隔 "
            f"{recommendation.safety_margin:g}；<= 真匹配 P5 "
            f"{recommendation.genuine_p5:.4f}）→ 存在安全阈值，推荐采用{point_text}"
        )
    else:
        point_text = ""
        if recommendation_point is not None:
            point_text = (
                f"；候选值下 TAR={recommendation_point.tar:.4f}，"
                f"FRR={recommendation_point.frr:.4f}，"
                f"FAR={recommendation_point.far:.4f}，"
                f"误识别率={recommendation_point.misidentification_rate:.4f}"
            )
        cap_note = ""
        if abs(recommendation.raw_candidate - recommendation.candidate_threshold) > 1e-12:
            cap_note = (
                f"；未截断候选值 {recommendation.raw_candidate:.3f} 超出 [-1,1]，"
                f"已截断为 {recommendation.candidate_threshold:.3f}"
            )
        lines.append(
            f"  推荐阈值：无安全阈值（候选值 {recommendation.candidate_threshold:.3f}**"
            f" = max 冒充分数 {recommendation.max_impostor:.4f} + 安全间隔 "
            f"{recommendation.safety_margin:g} > 真匹配 P5 "
            f"{recommendation.genuine_p5:.4f}{cap_note}；真匹配低于候选值比例 "
            f"{recommendation.genuine_below_candidate_rate:.2%}）→ "
            f"{recommendation.reason}{point_text}"
        )

    lines.append("  阈值扫描表：")
    lines.append("    | 阈值 | TAR | FRR | FAR | 误识别率 |")
    lines.append("    | --- | --- | --- | --- | --- |")
    recommended_threshold = (
        recommendation.candidate_threshold if recommendation is not None else None
    )
    for point in evaluation.table:
        cell = _threshold_cell(
            point.threshold,
            config_threshold=evaluation.config_threshold,
            recommended_threshold=recommended_threshold,
        )
        if no_genuine:
            tar_cell = frr_cell = "N/A"
        else:
            tar_cell = f"{point.tar:.4f}"
            frr_cell = f"{point.frr:.4f}"
        lines.append(
            f"    | {cell} | {tar_cell} | {frr_cell} | "
            f"{point.far:.4f} | {point.misidentification_rate:.4f} |"
        )
    if no_genuine:
        lines.append("  注：真匹配查询无可评估样本，TAR/FRR 以 N/A 显示。")
    if recommended_threshold is not None:
        lines.append(
            "  注：* 当前配置阈值 recognition.similarity_threshold；"
            "** 推荐阈值候选；TAR/FRR/FAR/误识别率取值范围 0~1。"
        )
    else:
        lines.append(
            "  注：* 当前配置阈值 recognition.similarity_threshold；"
            "TAR/FRR/FAR/误识别率取值范围 0~1。"
        )
    return lines


def format_open_set_report(
    *,
    config_path: str,
    dataset_dir: Path,
    split: OpenSetSplit,
    evaluations: Sequence[PolicyEvaluation],
    quality_thresholds: QualityThresholds,
    split_out_path: str | None,
) -> str:
    shortfall_note = ""
    if split.stranger_shortfall > 0:
        shortfall_note = (
            f"（未注册身份可用图片不足，请求 {split.stranger_count} 张，"
            f"实际取用 {len(split.stranger_paths)} 张，缺口 {split.stranger_shortfall} 张）"
        )
    lines: list[str] = [
        "开放集 1:N 人脸识别评测",
        f"  配置文件：{config_path}",
        f"  数据集目录：{dataset_dir}",
        f"  切分哈希：{split.split_hash}",
        (
            f"  切分参数：seed={split.seed}，min_images={split.min_images}，"
            f"register_count={split.register_count}，"
            "max_identities="
            f"{split.max_identities if split.max_identities is not None else '全部'}，"
            f"stranger_count={split.stranger_count}"
        ),
        (
            f"  身份：总计 {split.total_identities} 个；候选（图片数 >= "
            f"{split.min_images}）{split.candidate_identities} 个；可用 "
            f"{split.eligible_identities} 个；因图片数 <= register_count 排除候选 "
            f"{split.excluded_candidates} 个；选中注册 {len(split.selected_identities)} 个"
        ),
        f"  未注册身份：{split.unregistered_identities} 个",
        (
            f"  图片：注册 {len(split.register_paths)} 张，真匹配查询 "
            f"{len(split.genuine_paths)} 张，陌生人查询 {len(split.stranger_paths)} 张"
            f"（来自 {split.stranger_identity_count} 个身份）{shortfall_note}"
        ),
        (
            "  运行时质量阈值："
            f"min_face_size_px={quality_thresholds.min_face_size_px:g}，"
            f"min_face_ratio={quality_thresholds.min_face_ratio:g}，"
            f"min_det_score={quality_thresholds.min_det_score:g}，"
            f"min_blur_score={quality_thresholds.min_blur_score:g}"
        ),
    ]
    if split_out_path is not None:
        lines.append(f"  切分清单已写入：{split_out_path}")
    for evaluation in evaluations:
        lines.append("")
        lines.extend(_format_policy_lines(evaluation))
    return "\n".join(lines)


def format_benchmark_report(
    *,
    config_path: str,
    dataset_dir: Path,
    seed: int,
    samples_requested: int,
    samples_available: int,
    samples_selected: int,
    samples_decoded: int,
    samples_decode_failed: int,
    results: Sequence[Mapping[str, Any]],
) -> str:
    lines: list[str] = [
        "性能基准测试",
        f"  配置文件：{config_path}",
        f"  数据集目录：{dataset_dir}",
        (
            f"  采样：seed={seed}，请求 {samples_requested} 张，数据集可用 "
            f"{samples_available} 张，实际选中 {samples_selected} 张，成功解码 "
            f"{samples_decoded} 张（解码失败 {samples_decode_failed} 张）"
        ),
        (
            f"  预热：模型加载阶段零输入预热 {LOADER_WARMUP_REPEATS} 次；每套模型对"
            f"首个可检测样本额外预热 {BENCHMARK_WARMUP_SAMPLE_REPEATS} 轮"
            "（均不计入耗时）；读盘与解码不计入耗时"
        ),
    ]
    for result in results:
        if result.get("status") != "ok":
            continue
        lines.append(f"[{result['label']}]")
        requested = result.get("requested_providers") or []
        actual_detector = result.get("actual_detector_providers") or []
        actual_embedder = result.get("actual_embedder_providers") or []
        lines.append(
            f"  providers：请求 {', '.join(requested) or 'N/A'}；实际 detector="
            f"{', '.join(actual_detector) or 'N/A'}，embedder="
            f"{', '.join(actual_embedder) or 'N/A'}"
        )
        dropped = result.get("dropped_providers") or []
        if dropped:
            lines.append(
                f"  已丢弃/回退的 ExecutionProvider：{', '.join(dropped)}"
            )
        warning = result.get("warning")
        if warning:
            lines.append(f"  警告：{warning}")
        lines.append(
            f"  样本：检测到人脸 {result['samples_detected']}/{result['samples_total']}，"
            f"对齐并提取特征 {result['samples_embedded']}/{result['samples_total']}"
        )
        timings = result["timings"]
        detect = timings.get("detect")
        align_embed = timings.get("align_embed")
        total = timings.get("total")
        if detect is not None:
            lines.append(
                f"  检测耗时：均值 {_format_ms(detect['mean_ms'])} ms，"
                f"P95 {_format_ms(detect['p95_ms'])} ms"
            )
        else:
            lines.append("  检测耗时：N/A")
        if align_embed is not None:
            lines.append(
                f"  对齐+嵌入耗时：均值 {_format_ms(align_embed['mean_ms'])} ms，"
                f"P95 {_format_ms(align_embed['p95_ms'])} ms"
            )
        else:
            lines.append("  对齐+嵌入耗时：N/A")
        if total is not None:
            lines.append(
                f"  合计耗时：均值 {_format_ms(total['mean_ms'])} ms，"
                f"P95 {_format_ms(total['p95_ms'])} ms，"
                f"吞吐 {_format_ms(total['frames_per_second'], 1)} frames/s"
            )
        else:
            lines.append("  合计耗时：N/A")
    return "\n".join(lines)


def _print_config_errors(exc: ConfigError) -> None:
    errors = list(getattr(exc, "errors", []) or [])
    print(f"评测失败：配置校验失败（共 {len(errors)} 项）：", file=sys.stderr)
    for item in errors:
        print(f"  - {redact_text(str(item))}", file=sys.stderr)


# ---------------------------------------------------------------------------
# 各模式主流程
# ---------------------------------------------------------------------------


def _resolve_pairs_path(dataset_dir: Path, explicit: str | None) -> Path:
    if explicit is not None:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise EvaluationError(f"pairs 文件不存在或不是文件：{path}")
        return path
    candidates = (dataset_dir / "pairs.txt", dataset_dir.parent / "pairs.txt")
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise EvaluationError(
        "未找到 pairs.txt：请放在数据集目录 "
        f"{dataset_dir} 或其上级目录 {dataset_dir.parent}，或用 --pairs-file 指定路径"
    )


def _run_lfw_verify(args: argparse.Namespace, settings: Settings, config_path: Any) -> int:
    threshold_step = _validate_threshold_step(args.threshold_step)
    dataset_dir = _require_dir(args.dataset_dir)
    pairs_path = _resolve_pairs_path(dataset_dir, args.pairs_file)
    try:
        pairs_text = pairs_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise EvaluationError(f"pairs 文件编码非法（需 UTF-8）：{pairs_path}") from exc
    except OSError as exc:
        raise EvaluationError(
            f"无法读取 pairs 文件：{pairs_path}（{exc.__class__.__name__}）"
        ) from exc
    parsed = parse_lfw_pairs(pairs_text)
    if not parsed.pairs:
        raise EvaluationError(f"pairs 文件中没有有效配对：{pairs_path}")

    loaded = load_vision_models(settings, logger=_quiet_logger())
    aligner = FivePointFaceAligner()
    thresholds = _quality_thresholds(settings)
    max_pixels = int(settings.quality.max_upload_pixels)
    quality_mode = str(args.quality_mode)

    unique_paths = sorted(
        {pair.image_a for pair in parsed.pairs} | {pair.image_b for pair in parsed.pairs}
    )
    embeddings: dict[str, np.ndarray | None] = {}
    failure_counter: Counter[str] = Counter()
    total_unique = len(unique_paths)
    for index, relative_path in enumerate(unique_paths, start=1):
        image, error_reason = _load_image_for_path(dataset_dir, relative_path, max_pixels)
        if image is None:
            failure_counter[error_reason or "invalid_image"] += 1
            embeddings[relative_path] = None
        else:
            runtime_outcome, pure_outcome = extract_both_faces(
                image,
                detector=loaded.detector,
                aligner=aligner,
                embedder=loaded.embedder,
                thresholds=thresholds,
            )
            outcome = runtime_outcome if quality_mode == "runtime" else pure_outcome
            if outcome.ok and outcome.embedding is not None:
                embeddings[relative_path] = outcome.embedding
            else:
                failure_counter[outcome.reason or "unknown"] += 1
                embeddings[relative_path] = None
        if total_unique >= 1000 and index % 1000 == 0:
            print(f"进度：已提取 {index}/{total_unique} 张图片", file=sys.stderr)

    pair_results = score_lfw_pairs(parsed.pairs, embeddings)
    config_threshold = float(settings.recognition.similarity_threshold)
    report = evaluate_lfw_pairs(
        pair_results,
        config_threshold=config_threshold,
        threshold_step=threshold_step,
        fold_count=parsed.fold_count,
    )
    reason_counts = _ordered_reason_counts(failure_counter)
    failed_images = sum(count for _, count in reason_counts)
    embedder_version = str(getattr(loaded.embedder, "version", "unknown"))
    print(
        format_lfw_report(
            report,
            config_path=str(config_path),
            dataset_dir=dataset_dir,
            pairs_file=pairs_path,
            quality_mode=quality_mode,
            embedder_version=embedder_version,
            unique_images=total_unique,
            failed_images=failed_images,
            reason_counts=reason_counts,
        )
    )
    if args.json_out is not None:
        eer_payload = None
        if report.eer is not None:
            eer_payload = {
                "eer": report.eer.eer,
                "threshold": report.eer.threshold,
                "far": report.eer.far,
                "frr": report.eer.frr,
            }
        payload = {
            "mode": "lfw-verify",
            "config_path": str(config_path),
            "dataset_dir": str(dataset_dir),
            "pairs_file": str(pairs_path),
            "quality_mode": quality_mode,
            "config_threshold": config_threshold,
            "threshold_step": threshold_step,
            "embedder_version": embedder_version,
            "pairs_total": report.pairs_total,
            "scorable_pairs": report.scorable_pairs,
            "unscorable_pairs": report.unscorable_pairs,
            "same_person_pairs": report.same_total,
            "different_person_pairs": report.diff_total,
            "scorable_same_pairs": report.scorable_same,
            "scorable_different_pairs": report.scorable_diff,
            "unique_images": total_unique,
            "failed_images": failed_images,
            "failed_reasons": dict(reason_counts),
            "config_metrics": _verify_metrics_to_dict(report.config_metrics),
            "eer": eer_payload,
            "curve": [_verify_metrics_to_dict(point) for point in report.curve],
            "cross_validation": {
                "fold_count": report.fold_count,
                "pooled_accuracy": report.cv.pooled_accuracy,
                "mean_fold_accuracy": report.cv.mean_fold_accuracy,
                "pooled_correct": report.cv.pooled_correct,
                "pooled_total": report.cv.pooled_total,
                "folds": [
                    {
                        "fold": fold.fold,
                        "threshold": fold.threshold,
                        "accuracy": fold.accuracy,
                        "correct": fold.correct,
                        "total": fold.total,
                        "training_pairs": fold.training_pairs,
                    }
                    for fold in report.cv.folds
                ],
            },
        }
        _write_json(args.json_out, payload)
    return 0


def _run_open_set(args: argparse.Namespace, settings: Settings, config_path: Any) -> int:
    threshold_step = _validate_threshold_step(args.threshold_step)
    safety_margin = _validate_safety_margin(args.safety_margin)
    dataset_dir = _require_dir(args.dataset_dir)
    split = build_open_set_split(
        dataset_dir,
        min_images=args.min_images,
        register_count=args.register_count,
        max_identities=args.max_identities,
        seed=args.seed,
        stranger_count=args.stranger_count,
    )
    if args.split_out is not None:
        _write_json(args.split_out, _split_out_payload(split))

    loaded = load_vision_models(settings, logger=_quiet_logger())
    aligner = FivePointFaceAligner()
    thresholds = _quality_thresholds(settings)
    max_pixels = int(settings.quality.max_upload_pixels)
    runtime_outcomes: dict[str, FaceExtractionOutcome] = {}
    pure_outcomes: dict[str, FaceExtractionOutcome] = {}
    unique_paths = list(dict.fromkeys(entry.relative_path for entry in split.entries))
    total_unique = len(unique_paths)
    for index, relative_path in enumerate(unique_paths, start=1):
        image, error_reason = _load_image_for_path(dataset_dir, relative_path, max_pixels)
        if image is None:
            failed = _failed_outcome(error_reason or "invalid_image")
            runtime_outcomes[relative_path] = failed
            pure_outcomes[relative_path] = failed
        else:
            runtime_outcome, pure_outcome = extract_both_faces(
                image,
                detector=loaded.detector,
                aligner=aligner,
                embedder=loaded.embedder,
                thresholds=thresholds,
            )
            runtime_outcomes[relative_path] = runtime_outcome
            pure_outcomes[relative_path] = pure_outcome
        if total_unique >= 500 and index % 500 == 0:
            print(f"进度：已提取 {index}/{total_unique} 张图片", file=sys.stderr)

    config_threshold = float(settings.recognition.similarity_threshold)
    runtime_eval = evaluate_open_set_policy(
        split,
        runtime_outcomes,
        policy=POLICY_RUNTIME,
        threshold_step=threshold_step,
        config_threshold=config_threshold,
        safety_margin=safety_margin,
    )
    pure_eval = evaluate_open_set_policy(
        split,
        pure_outcomes,
        policy=POLICY_PURE,
        threshold_step=threshold_step,
        config_threshold=config_threshold,
        safety_margin=safety_margin,
    )
    print(
        format_open_set_report(
            config_path=str(config_path),
            dataset_dir=dataset_dir,
            split=split,
            evaluations=(runtime_eval, pure_eval),
            quality_thresholds=thresholds,
            split_out_path=args.split_out,
        )
    )
    if args.json_out is not None:
        embedder_version = str(getattr(loaded.embedder, "version", "unknown"))
        payload = {
            "mode": "open-set",
            "config_path": str(config_path),
            "dataset_dir": str(dataset_dir),
            "config_threshold": config_threshold,
            "threshold_step": threshold_step,
            "safety_margin": safety_margin,
            "embedder_version": embedder_version,
            "quality": _quality_to_dict(thresholds),
            "split": _split_summary_to_dict(split),
            "policies": {
                POLICY_RUNTIME: _policy_to_dict(runtime_eval),
                POLICY_PURE: _policy_to_dict(pure_eval),
            },
        }
        _write_json(args.json_out, payload)
    return 0


def _failed_spec_result(
    label: str, requested: Sequence[str], error: str
) -> dict[str, Any]:
    return {
        "label": label,
        "status": "failed",
        "requested_providers": list(requested),
        "actual_detector_providers": [],
        "actual_embedder_providers": [],
        "dropped_providers": [],
        "requested_cuda": any(provider_is_cuda(name) for name in requested),
        "fell_back_to_cpu": False,
        "warning": None,
        "error": error,
        "samples_total": 0,
        "samples_detected": 0,
        "samples_embedded": 0,
        "timings": {"detect": None, "align_embed": None, "total": None},
    }


def _benchmark_one_spec(
    settings: Settings,
    label: str,
    requested: tuple[str, ...],
    images: Sequence[np.ndarray],
) -> dict[str, Any]:
    models_settings = settings.model_copy(
        update={
            "models": settings.models.model_copy(
                update={"providers_priority": list(requested)}
            )
        }
    )
    try:
        loaded = load_vision_models(models_settings, logger=_quiet_logger())
    except Exception as exc:  # noqa: BLE001 - 单组 EP 加载失败不阻断其它组
        error_text = redact_text(str(exc)) or exc.__class__.__name__
        return _failed_spec_result(label, requested, f"模型加载失败：{error_text}")
    try:
        actual_detector = tuple(str(name) for name in loaded.detector_model.providers)
        actual_embedder = tuple(str(name) for name in loaded.embedder_model.providers)
        dropped_list: list[str] = []
        for name in (
            *loaded.detector_model.dropped_providers,
            *loaded.embedder_model.dropped_providers,
        ):
            text = str(name)
            if text not in dropped_list:
                dropped_list.append(text)
        requested_cuda = any(provider_is_cuda(name) for name in requested)
        actual_cuda = any(
            provider_is_cuda(name) for name in actual_detector
        ) and any(provider_is_cuda(name) for name in actual_embedder)
        fell_back = requested_cuda and not actual_cuda
        warning: str | None = None
        if fell_back:
            warning = (
                "请求使用 CUDAExecutionProvider，但实际未启用 CUDA"
                f"（detector={list(actual_detector)}，"
                f"embedder={list(actual_embedder)}）；"
                "已回退运行，以下结果仅反映实际生效设备"
            )
        aligner = FivePointFaceAligner()
        measurement = benchmark_samples(
            images,
            detector=loaded.detector,
            aligner=aligner,
            embedder=loaded.embedder,
        )
        status = "ok" if measurement.samples_embedded > 0 else "no_embedded_samples"
        error = (
            None
            if status == "ok"
            else "未检测到可提取人脸的样本，无法计算对齐+嵌入耗时"
        )
        return {
            "label": label,
            "status": status,
            "requested_providers": list(requested),
            "actual_detector_providers": list(actual_detector),
            "actual_embedder_providers": list(actual_embedder),
            "dropped_providers": dropped_list,
            "requested_cuda": requested_cuda,
            "fell_back_to_cpu": fell_back,
            "warning": warning,
            "error": error,
            "samples_total": measurement.samples_total,
            "samples_detected": measurement.samples_detected,
            "samples_embedded": measurement.samples_embedded,
            "timings": {
                "detect": _latency_to_dict(measurement.detect),
                "align_embed": _latency_to_dict(measurement.align_embed),
                "total": _latency_to_dict(measurement.total),
            },
        }
    finally:
        del loaded
        gc.collect()


def _run_benchmark(args: argparse.Namespace, settings: Settings, config_path: Any) -> int:
    samples = _validate_int_option("--samples", args.samples, minimum=1)
    if isinstance(args.seed, bool) or not isinstance(args.seed, int):
        raise EvaluationError("seed 必须是整数")
    dataset_dir = _require_dir(args.dataset_dir)
    all_images = scan_all_images(dataset_dir)
    ordered = sorted(
        all_images,
        key=lambda rel: (_stable_key(args.seed, "benchmark", rel), rel),
    )
    selected = sorted(ordered[:samples])
    max_pixels = int(settings.quality.max_upload_pixels)
    images: list[np.ndarray] = []
    decode_failed = 0
    for relative_path in selected:
        image, _error_reason = _load_image_for_path(dataset_dir, relative_path, max_pixels)
        if image is None:
            decode_failed += 1
            continue
        images.append(image)
    if not images:
        raise EvaluationError("抽样图片全部无法读取或解码，无法进行性能测试")

    specs = parse_provider_specs(args.providers)
    results: list[dict[str, Any]] = []
    for label, requested in specs:
        try:
            result = _benchmark_one_spec(settings, label, requested, images)
        except Exception as exc:  # noqa: BLE001 - 单组 EP 失败不阻断其它组
            error_text = redact_text(str(exc)) or exc.__class__.__name__
            result = _failed_spec_result(
                label, requested, f"性能测试执行失败：{error_text}"
            )
        results.append(result)

    for result in results:
        status = result["status"]
        if status == "failed":
            print(
                f"性能测试 [{result['label']}] 失败：{result['error']}",
                file=sys.stderr,
            )
        elif status == "no_embedded_samples":
            print(
                f"性能测试 [{result['label']}] 未检测到可提取特征的人脸"
                f"（检测到 {result['samples_detected']}/{result['samples_total']}），"
                "无法计算对齐+嵌入耗时，已跳过该组结果",
                file=sys.stderr,
            )
    successes = [result for result in results if result["status"] == "ok"]
    if not successes:
        raise EvaluationError("所有 ExecutionProvider 配置均未能完成性能测试")

    print(
        format_benchmark_report(
            config_path=str(config_path),
            dataset_dir=dataset_dir,
            seed=args.seed,
            samples_requested=samples,
            samples_available=len(all_images),
            samples_selected=len(selected),
            samples_decoded=len(images),
            samples_decode_failed=decode_failed,
            results=results,
        )
    )
    if args.json_out is not None:
        payload = {
            "mode": "benchmark",
            "config_path": str(config_path),
            "dataset_dir": str(dataset_dir),
            "seed": args.seed,
            "samples_requested": samples,
            "samples_available": len(all_images),
            "samples_selected": len(selected),
            "samples_decoded": len(images),
            "samples_decode_failed": decode_failed,
            "warmup": {
                "loader_zero_input_repeats": LOADER_WARMUP_REPEATS,
                "sample_repeats": BENCHMARK_WARMUP_SAMPLE_REPEATS,
            },
            "specs": results,
        }
        _write_json(args.json_out, payload)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def normalize_cli_argv(argv: Sequence[str]) -> list[str]:
    """把 ``--mode NAME`` 规范化为子命令，使两种调用写法都可用。"""

    tokens = [str(token) for token in argv]
    mode_value: str | None = None
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "--mode":
            if index + 1 >= len(tokens):
                raise ValueError("--mode 缺少模式取值")
            if mode_value is not None:
                raise ValueError("--mode 只能指定一次")
            mode_value = tokens[index + 1]
            del tokens[index : index + 2]
            continue
        if token.startswith("--mode="):
            if mode_value is not None:
                raise ValueError("--mode 只能指定一次")
            mode_value = token.split("=", 1)[1]
            del tokens[index]
            continue
        index += 1
    if mode_value is None:
        return tokens
    if mode_value not in MODES:
        raise ValueError(
            f"未知模式：{mode_value}（可选：{', '.join(MODES)}）"
        )
    if tokens and tokens[0] in MODES:
        if tokens[0] != mode_value:
            raise ValueError("同时指定了多个模式")
        return tokens
    return [mode_value, *tokens]


def _build_parser() -> _ArgumentParser:
    config_help = "配置文件路径；默认取环境变量 FACE_ACCESS_CONFIG，否则当前目录 config/config.yaml"
    parser = _ArgumentParser(
        prog="python scripts/evaluate_recognition.py",
        description=(
            "边缘门禁人脸识别离线评测（LFW 验证 / 开放集 1:N / 性能基准）。"
            "复用运行时检测、对齐、嵌入与质量规则，只读本地数据、不联网。"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "调用示例：\n"
            "  python scripts/evaluate_recognition.py lfw-verify "
            "--dataset-dir ./data/lfw --config config/config.yaml\n"
            "  python scripts/evaluate_recognition.py open-set "
            "--dataset-dir ./data/lfw --config config/config.yaml\n"
            "  python scripts/evaluate_recognition.py benchmark "
            "--dataset-dir ./data/lfw --samples 100\n"
            "也支持 --mode lfw-verify / --mode open-set / --mode benchmark 写法。\n"
        ),
    )
    parser.add_argument(
        "--config", dest="config_global", default=None, metavar="PATH", help=config_help
    )
    subparsers = parser.add_subparsers(
        dest="mode", metavar="{lfw-verify,open-set,benchmark}"
    )

    lfw = subparsers.add_parser(
        "lfw-verify",
        help="LFW 配对验证：准确率、10 折交叉验证、EER、阈值扫描表",
        description="读取标准 LFW pairs.txt 评测检测→选脸→对齐→嵌入链路的验证准确率。",
    )
    lfw.add_argument("--config", default=None, metavar="PATH", help=config_help)
    lfw.add_argument(
        "--dataset-dir",
        required=True,
        metavar="DIR",
        help="LFW 数据集根目录（含身份子目录及 pairs.txt）",
    )
    lfw.add_argument(
        "--pairs-file",
        default=None,
        metavar="PATH",
        help="pairs.txt 路径；缺省依次查找 <dataset-dir>/pairs.txt 与 <dataset-dir>/../pairs.txt",
    )
    lfw.add_argument(
        "--threshold-step",
        type=float,
        default=DEFAULT_THRESHOLD_STEP,
        metavar="STEP",
        help="阈值扫描步长（0.001~1.0，默认 0.05）",
    )
    lfw.add_argument(
        "--quality-mode",
        choices=("off", "runtime"),
        default="off",
        help=(
            "提取口径：off=仅检测→选脸→对齐→嵌入（默认，标准 LFW 验证协议）；"
            "runtime=启用运行时质量门控以观测拒绝影响"
        ),
    )
    lfw.add_argument(
        "--json-out", default=None, metavar="PATH", help="将结果写入 JSON 文件"
    )

    open_set = subparsers.add_parser(
        "open-set",
        help="开放集 1:N：确定性切分、双口径覆盖率、Rank-1、阈值扫描与推荐阈值",
        description=(
            "读取 <身份>/<图片> 目录布局，按固定种子切分注册图、真匹配查询与陌生人查询，"
            "同时报告运行时质量门控与跳过质量门控两种口径的指标。"
        ),
    )
    open_set.add_argument("--config", default=None, metavar="PATH", help=config_help)
    open_set.add_argument(
        "--dataset-dir",
        required=True,
        metavar="DIR",
        help="数据集根目录（<身份>/<图片> 子目录布局）",
    )
    open_set.add_argument(
        "--min-images",
        type=int,
        default=DEFAULT_MIN_IMAGES,
        metavar="N",
        help="候选身份所需最少图片数（默认 5）",
    )
    open_set.add_argument(
        "--register-count",
        type=int,
        default=DEFAULT_REGISTER_COUNT,
        metavar="N",
        help="每个注册身份选取的注册图数量（默认 1）",
    )
    open_set.add_argument(
        "--max-identities",
        type=int,
        default=None,
        metavar="N",
        help="最多选中的注册身份数（默认全部可用身份）",
    )
    open_set.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        metavar="N",
        help="切分随机种子（默认 42）",
    )
    open_set.add_argument(
        "--threshold-step",
        type=float,
        default=DEFAULT_THRESHOLD_STEP,
        metavar="STEP",
        help="阈值扫描步长（0.001~1.0，默认 0.05）",
    )
    open_set.add_argument(
        "--stranger-count",
        type=int,
        default=DEFAULT_STRANGER_COUNT,
        metavar="N",
        help="陌生人查询图片总数上限（默认 1000）",
    )
    open_set.add_argument(
        "--safety-margin",
        type=float,
        default=DEFAULT_SAFETY_MARGIN,
        metavar="M",
        help="推荐阈值安全间隔：max(冒充分数) + M（默认 0.05）",
    )
    open_set.add_argument(
        "--split-out",
        default=None,
        metavar="PATH",
        help="将切分清单（文件名、身份、角色、哈希）写入 JSON 文件",
    )
    open_set.add_argument(
        "--json-out", default=None, metavar="PATH", help="将结果写入 JSON 文件"
    )

    benchmark = subparsers.add_parser(
        "benchmark",
        help="性能基准：CPU / GPU 上检测与对齐+嵌入耗时（均值、P95、frames/s）",
        description=(
            "固定随机种子抽样图片，分别在 CPU 与 CUDA→CPU 上测量检测、对齐+嵌入与合计耗时，"
            "并核对实际生效的 ExecutionProvider 防止 GPU 静默回退。"
        ),
    )
    benchmark.add_argument("--config", default=None, metavar="PATH", help=config_help)
    benchmark.add_argument(
        "--dataset-dir",
        required=True,
        metavar="DIR",
        help="数据集根目录（递归扫描常见扩展名图片）",
    )
    benchmark.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_BENCHMARK_SAMPLES,
        metavar="N",
        help="抽样图片数量（默认 100）",
    )
    benchmark.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        metavar="N",
        help="抽样随机种子（默认 42）",
    )
    benchmark.add_argument(
        "--providers",
        action="append",
        default=None,
        metavar="PROVIDERS",
        help=(
            "自定义 ExecutionProvider 优先级（逗号分隔，如 "
            "CUDAExecutionProvider,CPUExecutionProvider），可重复指定多组；"
            "缺省依次测试 CPU 与 CUDA→CPU"
        ),
    )
    benchmark.add_argument(
        "--json-out", default=None, metavar="PATH", help="将结果写入 JSON 文件"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()
    try:
        normalized = normalize_cli_argv(raw_argv)
    except ValueError as exc:
        print(f"参数错误：{exc}", file=sys.stderr)
        return 1
    args = parser.parse_args(normalized)
    if args.mode is None:
        parser.error("必须指定评测模式：lfw-verify、open-set 或 benchmark（使用子命令或 --mode）")
    config_arg = (
        args.config
        if getattr(args, "config", None) is not None
        else getattr(args, "config_global", None)
    )
    try:
        settings = load_config(config_arg)
    except ConfigError as exc:
        _print_config_errors(exc)
        return 1
    try:
        config_path = resolve_config_path(config_arg)
        if args.mode == "lfw-verify":
            return _run_lfw_verify(args, settings, config_path)
        if args.mode == "open-set":
            return _run_open_set(args, settings, config_path)
        if args.mode == "benchmark":
            return _run_benchmark(args, settings, config_path)
        print(f"参数错误：未知模式 {args.mode}", file=sys.stderr)
        return 1
    except ConfigError as exc:
        _print_config_errors(exc)
        return 1
    except EvaluationError as exc:
        message = redact_text(str(exc)) or exc.__class__.__name__
        print(f"评测失败：{message}", file=sys.stderr)
        return 1
    except VisionError as exc:
        message = redact_text(str(exc)) or exc.__class__.__name__
        print(f"评测失败：{message}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("评测已中断。", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - 脚本统一兜底，避免打印 Traceback
        message = redact_text(str(exc)) or exc.__class__.__name__
        print(f"评测失败：{message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())



