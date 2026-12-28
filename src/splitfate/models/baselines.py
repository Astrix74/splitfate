"""固定每个克隆的留出折，训练内置方法或提交的模型，汇总未见过该克隆的模型给出的预测。"""

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression, Ridge  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from ..errors import PredictionError
from ..types import Array, Exam, Model, ModelFactory, clone_means


def _assign(order: Array, folds: int, rng: np.random.Generator) -> Array:
    """把排好序的克隆打乱后轮流发给各折，按原克隆下标返回折号。"""
    assignment = np.empty(len(order), dtype=int)
    assignment[rng.permutation(order)] = np.arange(len(order)) % folds
    return assignment


def fold_numbers(clones: Sequence[str], folds: int, repeats: int, seed: int) -> Array:
    """生成导出分组表和交叉拟合共用的折号。每行是一次重复，每列对应一个克隆。"""
    if folds < 2 or repeats < 1:
        raise ValueError("交叉拟合至少需要两折、一次重复。")
    order = np.argsort(clones)
    rng = np.random.default_rng(seed)
    return np.stack([_assign(order, folds, rng) for _ in range(repeats)])


class _Classifier:
    """把比例标签交给只接受离散类别的分类器，预测时再补齐训练折里没出现的类别。"""

    def __init__(self, estimator: LogisticRegression | RandomForestClassifier) -> None:
        """每次拟合只使用本折新建的分类器。"""
        self.estimator = estimator

    def fit(self, x: Array, y: Array, weight: Array) -> None:
        """每行按各类占比拆分权重。保留零权重的副本，因为森林默认按行数决定抽样次数。"""
        self.width = y.shape[1]
        self.columns = np.flatnonzero(y.any(axis=0))
        count = len(self.columns)
        if count == 1:
            return
        self.estimator.fit(
            np.repeat(x, count, axis=0),
            np.tile(self.columns, len(x)),
            sample_weight=(y[:, self.columns] * weight[:, None]).ravel(),
        )
        if isinstance(self.estimator, RandomForestClassifier):
            # 训练时树之间独立。预测时按固定顺序累加，避免线程调度改变末位小数。
            self.estimator.n_jobs = 1

    def predict(self, x: Array) -> Array:
        """单类训练折直接预测该类，其余折按原来的列号写回概率。"""
        result = np.zeros((len(x), self.width))
        if len(self.columns) == 1:
            result[:, self.columns] = 1
        else:
            result[:, self.columns] = self.estimator.predict_proba(x)
        return result


class _Regressor:
    """只用训练折的范围缩放结局，避免回归树在大偏移或小量纲下误判分裂收益。"""

    def __init__(self, estimator: Ridge | RandomForestRegressor) -> None:
        """各折使用独立的回归器和独立的单位换算。"""
        self.estimator = estimator

    def fit(self, x: Array, y: Array, weight: Array) -> None:
        """训练折结局完全相同时，缩放后为全零，预测还原后仍是同一个常量。"""
        self.origin = float(y.min())
        self.scale = float(np.ptp(y)) or 1.0
        self.estimator.fit(x, (y - self.origin) / self.scale, sample_weight=weight)
        if isinstance(self.estimator, RandomForestRegressor):
            self.estimator.n_jobs = 1

    def predict(self, x: Array) -> Array:
        """以原单位交回每条观测的预测，克隆内平均和跨轮平均仍由交叉拟合负责。"""
        return np.asarray(self.estimator.predict(x) * self.scale + self.origin)


def _linear(alpha: float, numeric: bool) -> Model:
    """两种线性模型共用四档正则强度。逻辑回归的 alpha 等于 C 的倒数。"""
    if numeric:
        return _Regressor(Ridge(alpha=alpha))
    return _Classifier(LogisticRegression(alpha=alpha, l1_ratio=0, max_iter=1000))


def _clone_sizes(weight: Array) -> Array:
    """模型接口不传克隆编号。同一克隆的行连续且每行权重是行数的倒数，因此能逐克隆读出边界。"""
    sizes = []
    start = 0
    while start < len(weight):
        if not 0 < weight[start] <= 1:
            raise ValueError("训练时的观测权重应为该克隆观测条数的倒数。")
        size = round(1 / weight[start])
        sizes.append(size)
        start += size
    return np.array(sizes)


def _fit_scaler(x: Array, weight: Array) -> StandardScaler:
    """常数列的方差已知为零。先精确居中再拟合，避免加权求和把方差算成负数。"""
    constant = (x == x[0]).all(axis=0)
    if not constant.any():
        return StandardScaler().fit(x, sample_weight=weight)
    centered = x.copy()
    centered[:, constant] = 0
    scaler = StandardScaler().fit(centered, sample_weight=weight)
    # 变换仍接收原始特征。常数列按训练常量居中，零方差对应的尺度已是 1。
    scaler.mean_[constant] = x[0, constant]
    return scaler


def _choose_alpha(x: Array, y: Array, weight: Array) -> float:
    """只在当前训练克隆内再分三折，按所有验证克隆的平均预测损失选正则强度。两个克隆时互相验证。"""
    candidates = (1000.0, 100.0, 10.0, 1.0)
    numeric = y.ndim == 1
    sizes = _clone_sizes(weight)
    if len(sizes) == 1 or (not numeric and np.count_nonzero(y.any(axis=0)) == 1):
        return candidates[0]

    # 用固定种子划分内层，保证按公开分组表在外部训练也能选出相同的强度。
    assignment = _assign(np.arange(len(sizes)), 3, np.random.default_rng(0))
    losses = np.zeros(len(candidates))
    for fold in np.unique(assignment):
        held = assignment == fold
        test = np.repeat(held, sizes)
        train = ~test
        scaler = _fit_scaler(x[train], weight[train])
        x_train = scaler.transform(x[train])
        x_test = scaler.transform(x[test])
        # 标签在同一克隆内相同，预测则要先将该克隆各行取平均，再计算损失。
        counts = sizes[held]
        target = y[test][np.cumsum(counts) - 1]
        for i, alpha in enumerate(candidates):
            model = _linear(alpha, numeric)
            model.fit(x_train, y[train], weight[train])
            f = clone_means(model.predict(x_test), counts)
            if numeric:
                losses[i] += ((f - target) ** 2).sum()
            else:
                losses[i] += (1 - 2 * (f * target).sum(1) + (f * f).sum(1)).sum()
    # 每个候选都验证了全部克隆，省去相同的分母。强正则排在前面，平局时取第一档。
    return candidates[int(np.argmin(losses))]


class _Linear:
    """先用内层验证选正则强度，再用整份训练折重新标准化并拟合。"""

    def fit(self, x: Array, y: Array, weight: Array) -> None:
        """标准化和训练都按克隆等权，避免观测较多的克隆主导结果。"""
        self.model = _linear(_choose_alpha(x, y, weight), y.ndim == 1)
        self.scaler = _fit_scaler(x, weight)
        self.model.fit(self.scaler.transform(x), y, weight)

    def predict(self, x: Array) -> Array:
        """留出观测只用训练折的均值和标准差变换。"""
        return self.model.predict(self.scaler.transform(x))


# 每折新建 400 棵树。训练时限制并行数，预测时按固定顺序累加。
_FOREST = {"n_estimators": 400, "min_samples_leaf": 10, "random_state": 0, "n_jobs": 3}
CLASSIFIERS: Mapping[str, ModelFactory] = {
    "logistic": _Linear,
    "forest": lambda: _Classifier(RandomForestClassifier(**_FOREST)),
}
REGRESSORS: Mapping[str, ModelFactory] = {
    "ridge": _Linear,
    "forest": lambda: _Regressor(RandomForestRegressor(**_FOREST)),
}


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


@dataclass(frozen=True)
class Fold:
    """一次模型调用的行下标和权重，训练和外部导出共用同一个顺序。"""

    repeat: int
    number: int
    train: Array
    test: Array
    weight: Array
    held: Array  # 本折参与计分的克隆掩码
    sizes: Array  # 按留出克隆顺序排列的观测数


def training_targets(exam: Exam) -> Array:
    """按克隆取各分支的等权均值，分折后只交出训练行的标签。"""
    # 数值用精确求和，交换分支名后送进回归树的标签也要逐位相同。
    return np.array(
        [p.mean(axis=0) if exam.classes else math.fsum(p) / len(p) for p in exam.branches]
    )


def iter_folds(exam: Exam, fold_numbers: Array, seed: int, fraction: float = 1.0) -> Iterator[Fold]:
    """按轮次和折号留出评估克隆，只从其余折抽取整个克隆训练。"""
    if not 0 < fraction <= 1:
        raise ValueError("训练克隆比例必须大于 0 且不超过 1。")
    n = len(exam.clones)
    if fold_numbers.ndim != 2 or fold_numbers.shape[1] != n or len(fold_numbers) == 0:
        raise ValueError(f"折号应为二维数组，每次重复一行，包含全部 {n} 个克隆。")

    # lexsort 以最后一个键为主键。克隆编号本身已按名称排序，同一克隆内再按特征从左到右排。
    order = np.lexsort((*exam.features.T[::-1], exam.rows))
    rows = exam.rows[order]
    counts = np.bincount(rows, minlength=n)
    observed = counts > 0
    graded = exam.graded & observed
    rng = np.random.default_rng(seed)
    for repeat, assignment in enumerate(fold_numbers):
        for fold in np.unique(assignment[graded]):
            held = graded & (assignment == fold)
            available = np.flatnonzero(observed & (assignment != fold))
            if len(available) == 0:
                raise ValueError(f"留出第 {fold} 折后没有带观测的训练克隆，请调整折数或种子。")
            if fraction < 1:
                size = max(1, int(fraction * len(available)))
                available = rng.permutation(available)[:size]
            train = np.isin(rows, available)
            yield Fold(
                repeat,
                int(fold),
                order[train],
                order[held[rows]],
                1 / counts[rows[train]],
                held,
                counts[held],
            )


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
