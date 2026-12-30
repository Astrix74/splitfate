"""从重复结局计算起点上限和每份答卷的得分，再按克隆配对抽样。公式见 docs/specs/scoring.md。"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import fsum, sqrt

import numpy as np

from ..types import (
    Array,
    Grade,
    Interval,
    Scores,
    TypicalErrors,
)

# 一批临时下标或浮点数约占 2 MiB。抽样和置换都按批做，避免复制整批试题。
BATCH_ELEMENTS = 262_144


def different_pairs(rows: Array) -> Array:
    """逐行计算不同类别的有序对总权重。对比例向量，这就是两次独立抽取的不一致率。"""
    # 每类只与前面的类别配对，再乘二。直接算异类对可避免用 1 减去接近 1 的数。
    previous = np.cumsum(rows[:, :-1], axis=1)
    return np.asarray(2 * (rows[:, 1:] * previous).sum(axis=1))


@dataclass(frozen=True)
class _Clones:
    """将分支归并成克隆均值、克隆内方差 D 和同一克隆差异 U。数值题另保留还原单位所需的平移量和尺度。"""

    means: Array
    variance: Array
    difference: Array
    center: float | None = None
    scale: float = 1.0

    def deviation(self) -> float:
        """在计分所用的尺度上计算数值题的 √M，供判定极小差别和复核拆分样本。"""
        return sqrt(float(self.variance.mean() + self.means.var()))

    def typical_error(self, squared: float) -> float:
        """均方根小于本题分辨率时按零报告，其余换回原单位。"""
        error = sqrt(squared)
        return 0.0 if error < self.deviation() * 1e-9 else error * self.scale

    def loss(self, forecast: Array) -> Array:
        """每条记录的平方误差等于预测到克隆均值的平方距离加上克隆内方差。"""
        f = np.asarray(forecast, dtype=float)
        if f.shape != self.means.shape:
            raise ValueError("每个克隆需要一份预测，形状须与克隆平均一致。")
        if self.center is not None:
            f = (f - self.center) / self.scale
        delta = (f - self.means).reshape(len(f), -1)
        return np.asarray((delta**2).sum(axis=1) + self.variance)


def categorical_clones(p: Array, starts: Array, sizes: Array) -> _Clones:
    """按各克隆的首行下标合并类别比例，原始结局和打乱后的结局共用同一公式。"""
    sums = np.add.reduceat(p, starts, axis=0)
    y = sums / sizes[:, None]
    # 从全克隆异类对中扣除同一分支内的异类对，只剩跨分支的不一致。
    diagonal = np.add.reduceat(different_pairs(p), starts)
    difference = (different_pairs(sums) - diagonal) / (sizes * (sizes - 1))
    return _Clones(y, different_pairs(y), difference)


def numeric_clones(
    p: Array, v: Array, starts: Array, sizes: Array, center: float, scale: float
) -> _Clones:
    """将已换算到同一尺度的分支均值和方差合并，打乱对照也按克隆等权计算。"""
    y = np.add.reduceat(p, starts) / sizes
    within = np.add.reduceat(v, starts) / sizes
    squared = np.add.reduceat((p - np.repeat(y, sizes)) ** 2, starts)
    return _Clones(y, within + squared / sizes, within + squared / (sizes - 1), center, scale)


def clone_statistics(branches: Sequence[Array], spreads: Sequence[Array] | None) -> _Clones:
    """先对分支等权汇总。类别用异类对直接算方差，既保留极小概率，也保持原来的求和顺序。"""
    sizes = np.array([len(p) for p in branches])
    if len(sizes) < 2 or np.any(sizes < 2):
        raise ValueError("计算起点上限至少需要两个克隆，每个克隆至少要有两个分支。")
    starts = sizes.cumsum() - sizes
    if np.ndim(branches[0]) == 2 and spreads is None:
        p = np.concatenate(branches, dtype=float)
        return categorical_clones(p, starts, sizes)

    if any(np.ndim(b) != 1 for b in branches) or (
        spreads is not None and [np.shape(v) for v in spreads] != [(b,) for b in sizes]
    ):
        raise ValueError("数值题的分支平均和方差须逐克隆对应，每个克隆各用一维数组。")
    # 平均和方差各自独立求和，固定顺序使分支改名不改变末位。
    p = np.concatenate([np.sort(b) for b in branches], dtype=float)
    v = (
        np.zeros_like(p)
        if spreads is None
        else np.concatenate([np.sort(s) for s in spreads], dtype=float)
    )
    if not np.isfinite(v).all() or np.any(v < 0):
        raise ValueError("分支方差必须是非负有限数。")
    # 先居中再缩放，避免大偏移吞掉变异。平均相同的分支内部仍可能有变异。
    origin = p.min()
    center = float(origin + (np.add.reduceat(p - origin, starts) / sizes).mean())
    p -= center
    scale = max(float(np.abs(p).max()), sqrt(float(v.max()))) or 1.0
    return numeric_clones(p / scale, v / scale / scale, starts, sizes, center, scale)


def largest_share(branches: Sequence[Array], spreads: Sequence[Array]) -> float:
    """计算单个评估克隆占未修正总差异的最大比例，供检查试题和判卷时提醒异常值。"""
    clones = clone_statistics(branches, spreads)
    contributions = (clones.means - clones.means.mean()) ** 2 + clones.variance
    return float(contributions.max() / contributions.sum())


def sample_means(columns: list[Array], draws: int, seed: int) -> Array:
    """对所有统计量用同一批克隆下标。第 0 列是原样本，其余每列是一次重抽样。"""
    n = len(columns[0])
    means = np.empty((len(columns), draws + 1))
    means[:, 0] = [column.mean() for column in columns]
    rng = np.random.default_rng(seed)
    batch = max(1, BATCH_ELEMENTS // n)
    for start in range(1, draws + 1, batch):
        stop = min(start + batch, draws + 1)
        indices = rng.integers(n, size=(stop - start, n))
        for i, column in enumerate(columns):
            means[i, start:stop] = column[indices].mean(axis=1)

    return means


def score_ratios(
    clones: _Clones, values: list[Array], draws: int = 0, seed: int = 0
) -> tuple[float, Array]:
    """用总变异 T 归一化同一克隆差异和每项损失，另返回原样本的 T 供逐克隆计算。"""
    y = clones.means
    columns = [clones.variance, clones.difference, *values]
    if clones.center is None:
        # 类别的边际方差由各类比例唯一确定，沿用异类对计数。
        means = sample_means([*y.T, *columns], draws, seed)
        marginal = different_pairs(means[: y.shape[1]].T)
        tolerance = 0.0
    else:
        # 数值的边际方差等于平均克隆内方差加克隆平均的方差。舍入导致的微小残差按零处理。
        means = sample_means([y, y**2, *columns], draws, seed)
        marginal = means[2] + (means[1] - means[0] ** 2)
        tolerance = 1e-12

    # M 减去 D 的均值就是小样本修正的分子。没有变异的一轮对所有答卷一起丢弃。
    averages = means[-len(columns) :]
    total = marginal + (marginal - averages[0]) / (len(y) - 1)
    if total[0] <= 0:
        raise ValueError("结局全部相同，没有变异可以计分。请提供不同的结局。")
    valid = total > total[0] * tolerance
    return float(total[0]), np.asarray(averages[1:, valid] / total[valid])


def bootstrap_interval(values: Array) -> Interval:
    """原样本给出点估计。重抽样的分位数给出范围，样本标准差给出标准误。"""
    samples = values[1:]
    if len(samples) < 2:
        raise ValueError("有效抽样少于两次，无法估计标准误。请增加抽样次数。")
    low, high = np.quantile(samples, [0.025, 0.975])
    # 合法的数值预测可达 1e100，得分还要再平方才能求标准误。仅在平方和有溢出风险时缩放。
    largest = float(np.abs(samples).max())
    scale = largest if largest > sqrt(np.finfo(float).max / len(samples)) / 2 else 1.0
    se = (samples / scale).std(ddof=1) * scale
    return Interval(float(values[0]), float(low), float(high), float(se))


def _check_share_values(values: Array, name: str) -> None:
    """只在公开公式入口检查分支和预测。判卷时这两项已经在读表或收取模型预测时检查过。"""
    if values.dtype.kind not in "bfiu" or not np.isfinite(values).all():
        raise ValueError(f"{name}必须是有限实数。")
    if values.ndim == 2:
        if np.any(values < 0):
            raise ValueError(f"{name}中的概率不能为负。")
        # 先排除单项过大的概率，避免求和溢出。直接比较两端，保留恰好等于 0.999999 的行。
        if np.any(values > 1 + 1e-6) or any(
            not 1 - 1e-6 <= fsum(row) <= 1 + 1e-6 for row in values
        ):
            raise ValueError(f"{name}中每行的概率之和与 1 相差不能超过 1e-6。")


def check_scale(
    branches: Sequence[Array],
    forecasts: Sequence[Array],
    spreads: Sequence[Array] | None,
    *,
    statistics: _Clones | None = None,
) -> None:
    """用当前样本的分支均值及分支内方差核对量纲。子集不能沿用全样本较宽的范围。"""
    clones = statistics if statistics is not None else clone_statistics(branches, spreads)
    deviation = clones.deviation() * clones.scale
    if deviation < 1e-46:
        raise ValueError("数值变异过小，请给结局和预测换个单位。")
    if any(
        np.any(np.abs(np.asarray(x, dtype=float)) > 1e9 * deviation)
        for x in (*branches, *forecasts)
    ):
        raise ValueError("数值绝对值超过变化幅度的 10 亿倍，请从结局和预测中减去同一个数。")


def split_shares(
    branches: Sequence[Array], f: Array, spreads: Sequence[Array] | None = None
) -> tuple[float, float, float]:
    """用分支比例或一维分支平均和留出预测计算得分、还没预测到、起点决定不了。数值分支有多条记录时用 spreads 给出方差。"""
    values = np.concatenate(branches)
    f = np.asarray(f)
    if f.ndim != values.ndim:
        raise ValueError("每个克隆需要一份预测，形状须与克隆平均一致。")
    _check_share_values(values, "分支")
    _check_share_values(f, "预测")
    # 直接调用时没有读表阶段的量纲检查，极端值可能在平移、平方或相除时溢出。
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            clones = clone_statistics(branches, spreads)
            if values.ndim == 1:
                check_scale(branches, [f], spreads, statistics=clones)
            _, (undecided, relative_loss) = score_ratios(clones, [clones.loss(f)])
            score = 1 - relative_loss[0]
            parts = float(score), float(1 - undecided[0] - score), float(undecided[0])
            if np.isfinite(parts).all():
                return parts
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("数值范围过大，无法可靠计分。请给结局和预测换个单位。") from exc
    raise ValueError("无法算出有限的分数，请给结局和预测换个单位。")


def grade(
    branches: Sequence[Array],
    forecasts: Mapping[str, Array],
    draws: int,
    seed: int,
    spreads: Sequence[Array] | None = None,
    walk: str | None = None,
) -> Grade:
    """在同一批评估克隆上给全部答卷计分，以第一份为基准。没有答卷时仍计算起点上限。"""
    clones = clone_statistics(branches, spreads)
    losses = [clones.loss(f) for f in forecasts.values()]
    total, ratios = score_ratios(clones, losses, draws, seed)
    undecided = ratios[0]
    ceiling = 1 - undecided
    scores = 1 - ratios[1:]
    reference = scores[list(forecasts).index(walk)] if walk is not None else None

    # 类别保留一致概率，数值用同一分母换算到分数尺度，使逐克隆平均等于上限。
    errors = None
    if clones.center is None:
        agreements = 1 - clones.difference
    else:
        agreements = 1 - clones.difference / total
        errors = TypicalErrors(
            clones.typical_error(total), clones.typical_error(clones.difference.mean())
        )
    entries = {}
    clues = {}
    for (name, f), loss, score in zip(forecasts.items(), losses, scores, strict=True):
        accuracy = typical_error = None
        if errors is None:
            y = clones.means
            clues[name] = agreements - (f * y).sum(axis=1)
            accuracy = float(y[np.arange(len(y)), np.argmax(f, axis=1)].mean())
        else:
            clues[name] = (loss - clones.difference) / total
            typical_error = clones.typical_error(loss.mean())
        entries[name] = Scores(
            score=bootstrap_interval(score),
            missed=bootstrap_interval(ceiling - score),
            versus_baseline=bootstrap_interval(score - scores[0]),
            versus_walk=None if reference is None else bootstrap_interval(score - reference),
            accuracy=accuracy,
            typical_error=typical_error,
        )
    return Grade(
        bootstrap_interval(ceiling),
        bootstrap_interval(undecided),
        entries,
        errors,
        agreements,
        clues,
    )
