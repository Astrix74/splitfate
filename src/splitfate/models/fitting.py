"""逐折构造模型，验证每行预测的形状和取值，先在克隆内、再跨重复求平均。"""

import math

import numpy as np

from ..errors import PredictionError
from ..types import Array, Exam, Model, ModelFactory, clone_means
from .folds import iter_folds, training_targets


def _prediction_limit(exam: Exam, means: Array) -> float:
    """按评估克隆还原未修正的总体方差。只将尺度用于检查输出，不向模型传递留出克隆的信息。"""
    if exam.spreads is None:
        return 0.0
    center = math.fsum(means[exam.graded]) / exam.graded.sum()
    variance = (
        math.fsum(
            math.fsum((exam.branches[i] - center) ** 2 + exam.spreads[i]) / len(exam.branches[i])
            for i in np.flatnonzero(exam.graded)
        )
        / exam.graded.sum()
    )
    return 1e9 * math.sqrt(variance)


def _predict(model: Model, x: Array, shape: tuple[int, ...], limit: float) -> Array:
    """在克隆内平均之前逐行检查答卷，防止无效的预测被其他观测抵消。"""
    prediction = model.predict(x)
    try:
        result = np.asarray(prediction)
    except (ValueError, TypeError) as exc:
        raise PredictionError(
            f"请返回形状为 {shape} 的数值数组。", f"Return a numeric array of shape {shape}."
        ) from exc
    if result.shape != shape:
        raise PredictionError(
            f"返回的数组形状为 {result.shape}，应为 {shape}。",
            f"Return an array of shape {shape} instead of {result.shape}.",
        )
    if result.dtype.kind not in "fiu":
        raise PredictionError(
            f"请返回实数，实际类型为 {result.dtype}。",
            f"Return real numbers instead of {result.dtype}.",
        )

    def check(invalid: Array | np.bool_, zh: str, en: str) -> None:
        """每项检查单独执行，发现错误就指出第一条不合格的观测。"""
        if invalid.any():
            row = np.flatnonzero(invalid)[0] + 1
            raise PredictionError(f"第 {row} 行有误，{zh}。", f"Check row {row}. {en}.")

    if result.ndim == 1:
        check(~np.isfinite(result), "预测必须是有限数", "Use a finite prediction")
        result = result.astype(float, copy=False)
        check(
            np.abs(result) > 1e100,
            "预测绝对值不能超过 1e100",
            "Keep the magnitude at or below 1e100",
        )
        check(
            np.abs(result) > limit,
            "预测绝对值超过评估克隆变化幅度的 10 亿倍。请核对预测，或先从结局和预测中减去同一个数",
            "The prediction exceeds a billion times the variation of the scored clones. "
            "Check it or subtract the same number from outcomes and predictions",
        )
        return result

    check(~np.isfinite(result).all(axis=1), "概率必须是有限数", "Use finite probabilities")
    check((result < 0).any(axis=1), "概率不能为负", "Use nonnegative probabilities")
    # 先排除单项已超过总和上限的行，避免极大值相加时溢出。
    sum_error = ("各类概率之和必须为 1，允许误差 1e-6", "Probabilities must sum to 1 within 1e-6")
    check((result > 1 + 1e-6).any(axis=1), *sum_error)
    result = result.astype(float, copy=False)
    # 与预测表同样精确求和并比较闭区间。先减 1 会让下端点 0.999999 看似越界。
    totals = np.fromiter(map(math.fsum, result), dtype=float, count=len(result))
    check((totals < 1 - 1e-6) | (totals > 1 + 1e-6), *sum_error)
    return result


def cross_fit(
    exam: Exam, make_model: ModelFactory, fold_numbers: Array, seed: int, fraction: float = 1.0
) -> Array:
    """每折先排除留出克隆，再抽取整个克隆训练。每个克隆先平均观测行的预测，再平均各次重复。"""
    means = training_targets(exam)
    limit = _prediction_limit(exam, means)
    result = np.zeros_like(means, dtype=float)
    result[~exam.graded | (np.bincount(exam.rows, minlength=len(means)) == 0)] = np.nan
    for fold in iter_folds(exam, fold_numbers, seed, fraction):
        model = make_model()
        model.fit(exam.features[fold.train], means[exam.rows[fold.train]], fold.weight)
        test = exam.features[fold.test]
        predictions = _predict(model, test, (len(test), *means.shape[1:]), limit)
        result[fold.held] += clone_means(predictions, fold.sizes)
    return np.asarray(result / len(fold_numbers))
