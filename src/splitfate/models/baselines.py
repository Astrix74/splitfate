"""内置的线性模型和随机森林。只用当前训练集选择正则强度和拟合标准化变换。"""

from collections.abc import Mapping

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression, Ridge  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from ..types import Array, Model, ModelFactory, clone_means
from .folds import assign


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


def _fit_scaler(x: Array, weight: Array, shared_scale: bool) -> StandardScaler:
    """按克隆等权拟合训练折的均值和方差，再决定各列是否共用一个尺度。"""
    constant = (x == x[0]).all(axis=0)
    # 常数列先精确居中，避免加权求和算出负方差。变换时仍减去原始常量。
    centered = x
    if constant.any():
        centered = x.copy()
        centered[:, constant] = 0
    scaler = StandardScaler().fit(centered, sample_weight=weight)
    scaler.mean_[constant] = x[0, constant]
    if shared_scale:
        scaler.scale_.fill(np.sqrt(scaler.var_.mean()) or 1.0)
    return scaler


def _choose_alpha(x: Array, y: Array, weight: Array, shared_scale: bool) -> float:
    """只在当前训练克隆内再分三折，按所有验证克隆的平均预测损失选正则强度。两个克隆时互相验证。"""
    candidates = (1000.0, 100.0, 10.0, 1.0)
    numeric = y.ndim == 1
    sizes = _clone_sizes(weight)
    if len(sizes) == 1 or (not numeric and np.count_nonzero(y.any(axis=0)) == 1):
        return candidates[0]

    # 用固定种子划分内层，保证按公开分组表在外部训练也能选出相同的强度。
    assignment = assign(np.arange(len(sizes)), 3, np.random.default_rng(0))
    losses = np.zeros(len(candidates))
    for fold in np.unique(assignment):
        held = assignment == fold
        test = np.repeat(held, sizes)
        train = ~test
        scaler = _fit_scaler(x[train], weight[train], shared_scale)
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

    def __init__(self, *, shared_scale: bool = False) -> None:
        """内外层采用同一缩放规则，各自只在训练数据上估计尺度。"""
        self.shared_scale = shared_scale

    def fit(self, x: Array, y: Array, weight: Array) -> None:
        """标准化和训练都按克隆等权，避免观测较多的克隆主导结果。"""
        self.model = _linear(_choose_alpha(x, y, weight, self.shared_scale), y.ndim == 1)
        self.scaler = _fit_scaler(x, weight, self.shared_scale)
        self.model.fit(self.scaler.transform(x), y, weight)

    def predict(self, x: Array) -> Array:
        """留出观测只用训练折的均值和尺度变换。"""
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
SHARED_CLASSIFIERS: Mapping[str, ModelFactory] = {
    "logistic_shared": lambda: _Linear(shared_scale=True),
}
SHARED_REGRESSORS: Mapping[str, ModelFactory] = {"ridge_shared": lambda: _Linear(shared_scale=True)}
