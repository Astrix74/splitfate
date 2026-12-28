"""从重复结局计算起点上限和每份答卷的得分，再按组配对抽样。公式见 docs/method.md。"""

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from math import fsum, sqrt

import numpy as np

from ..types import (
    Array,
    ClassShare,
    Exam,
    Grade,
    Interval,
    Scores,
    Shuffled,
    TypicalErrors,
    UndecidedParts,
)

# 一批临时下标或浮点数约占 2 MiB。抽样和置换都按批做，避免复制整批试题。
_BATCH_ELEMENTS = 262_144
_PERMUTATIONS = 1_000
SHUFFLES = 200  # 每次在各环境内独立打乱克隆，次数也写进成绩单。


def _different_pairs(rows: Array) -> Array:
    """逐行计算不同类别的有序对总权重。对比例向量，这就是两次独立抽取的不一致率。"""
    # 每类只与前面的类别配对，再乘二。直接算异类对可避免用 1 减去接近 1 的数。
    previous = np.cumsum(rows[:, :-1], axis=1)
    return np.asarray(2 * (rows[:, 1:] * previous).sum(axis=1))


@dataclass(frozen=True)
class _Groups:
    """将分支归并成组均值、组内方差 D 和同组差异 U。数值题另保留还原单位所需的平移量和尺度。"""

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
        """每条记录的平方误差等于预测到组均值的平方距离加上组内方差。"""
        f = np.asarray(forecast, dtype=float)
        if f.shape != self.means.shape:
            raise ValueError("每组需要一份预测，形状须与组平均一致。")
        if self.center is not None:
            f = (f - self.center) / self.scale
        delta = (f - self.means).reshape(len(f), -1)
        return np.asarray((delta**2).sum(axis=1) + self.variance)


def _categorical_groups(p: Array, starts: Array, sizes: Array) -> _Groups:
    """按各组的首行下标合并类别比例，原始结局和打乱后的结局共用同一公式。"""
    sums = np.add.reduceat(p, starts, axis=0)
    y = sums / sizes[:, None]
    # 从全组异类对中扣除同一分支内的异类对，只剩跨分支的不一致。
    diagonal = np.add.reduceat(_different_pairs(p), starts)
    difference = (_different_pairs(sums) - diagonal) / (sizes * (sizes - 1))
    return _Groups(y, _different_pairs(y), difference)


def _group_statistics(branches: Sequence[Array], spreads: Sequence[Array] | None) -> _Groups:
    """先对分支等权汇总。类别用异类对直接算方差，既保留极小概率，也保持原来的求和顺序。"""
    sizes = np.array([len(p) for p in branches])
    if len(sizes) < 2 or np.any(sizes < 2):
        raise ValueError("计算起点上限至少需要两组，每组至少要有两个分支。")
    starts = sizes.cumsum() - sizes
    if np.ndim(branches[0]) == 2 and spreads is None:
        p = np.concatenate(branches, dtype=float)
        return _categorical_groups(p, starts, sizes)

    if any(np.ndim(b) != 1 for b in branches) or (
        spreads is not None and [np.shape(v) for v in spreads] != [(b,) for b in sizes]
    ):
        raise ValueError("数值题的分支平均和方差须逐组对应，每组各用一维数组。")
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
    return _numeric_groups(p / scale, v / scale / scale, starts, sizes, center, scale)


def _numeric_groups(
    p: Array, v: Array, starts: Array, sizes: Array, center: float, scale: float
) -> _Groups:
    """将已换算到同一尺度的分支均值和方差合并，打乱对照也按组等权计算。"""
    y = np.add.reduceat(p, starts) / sizes
    within = np.add.reduceat(v, starts) / sizes
    squared = np.add.reduceat((p - np.repeat(y, sizes)) ** 2, starts)
    return _Groups(y, within + squared / sizes, within + squared / (sizes - 1), center, scale)


def largest_share(branches: Sequence[Array], spreads: Sequence[Array]) -> float:
    """计算单个评估组占未修正总差异的最大比例，供检查试题和判卷时提醒异常值。"""
    groups = _group_statistics(branches, spreads)
    contributions = (groups.means - groups.means.mean()) ** 2 + groups.variance
    return float(contributions.max() / contributions.sum())


def _sample_means(columns: list[Array], draws: int, seed: int) -> Array:
    """对所有统计量用同一批组下标。第 0 列是原样本，其余每列是一次重抽样。"""
    n = len(columns[0])
    means = np.empty((len(columns), draws + 1))
    means[:, 0] = [column.mean() for column in columns]
    rng = np.random.default_rng(seed)
    batch = max(1, _BATCH_ELEMENTS // n)
    for start in range(1, draws + 1, batch):
        stop = min(start + batch, draws + 1)
        indices = rng.integers(n, size=(stop - start, n))
        for i, column in enumerate(columns):
            means[i, start:stop] = column[indices].mean(axis=1)

    return means


def _ratios(
    groups: _Groups, values: list[Array], draws: int = 0, seed: int = 0
) -> tuple[float, Array]:
    """用总变异 T 归一化同组差异和每项损失，另返回原样本的 T 供逐组计算。"""
    y = groups.means
    columns = [groups.variance, groups.difference, *values]
    if groups.center is None:
        # 类别的边际方差由各类比例唯一确定，沿用异类对计数。
        means = _sample_means([*y.T, *columns], draws, seed)
        marginal = _different_pairs(means[: y.shape[1]].T)
        tolerance = 0.0
    else:
        # 数值的边际方差等于平均组内方差加组平均的方差。舍入导致的微小残差按零处理。
        means = _sample_means([y, y**2, *columns], draws, seed)
        marginal = means[2] + (means[1] - means[0] ** 2)
        tolerance = 1e-12

    # M 减去 D 的均值就是小样本修正的分子。没有变异的一轮对所有答卷一起丢弃。
    averages = means[-len(columns) :]
    total = marginal + (marginal - averages[0]) / (len(y) - 1)
    if total[0] <= 0:
        raise ValueError("结局全部相同，没有变异可以计分。请提供不同的结局。")
    valid = total > total[0] * tolerance
    return float(total[0]), np.asarray(averages[1:, valid] / total[valid])


def _interval(values: Array) -> Interval:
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


def split_shares(
    branches: Sequence[Array], f: Array, spreads: Sequence[Array] | None = None
) -> tuple[float, float, float]:
    """用分支比例或一维分支平均和留出预测计算得分、还没预测到、起点决定不了。数值分支有多条记录时用 spreads 给出方差。"""
    values = np.concatenate(branches)
    f = np.asarray(f)
    if f.ndim != values.ndim:
        raise ValueError("每组需要一份预测，形状须与组平均一致。")
    _check_share_values(values, "分支")
    _check_share_values(f, "预测")
    # 直接调用时没有读表阶段的量纲检查，极端值可能在平移、平方或相除时溢出。
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            groups = _group_statistics(branches, spreads)
            _, (undecided, relative_loss) = _ratios(groups, [groups.loss(f)])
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
    """在同一批评估组上给全部答卷计分，以第一份为基准。没有答卷时仍计算起点上限。"""
    groups = _group_statistics(branches, spreads)
    losses = [groups.loss(f) for f in forecasts.values()]
    total, ratios = _ratios(groups, losses, draws, seed)
    undecided = ratios[0]
    ceiling = 1 - undecided
    scores = 1 - ratios[1:]
    reference = scores[list(forecasts).index(walk)] if walk is not None else None

    # 类别保留一致概率，数值用同一分母换算到分数尺度，使逐组平均等于上限。
    errors = None
    if groups.center is None:
        agreements = 1 - groups.difference
    else:
        agreements = 1 - groups.difference / total
        errors = TypicalErrors(
            groups.typical_error(total), groups.typical_error(groups.difference.mean())
        )
    entries = {}
    clues = {}
    for (name, f), loss, score in zip(forecasts.items(), losses, scores, strict=True):
        accuracy = typical_error = None
        if errors is None:
            y = groups.means
            clues[name] = agreements - (f * y).sum(axis=1)
            accuracy = float(y[np.arange(len(y)), np.argmax(f, axis=1)].mean())
        else:
            clues[name] = (loss - groups.difference) / total
            typical_error = groups.typical_error(loss.mean())
        entries[name] = Scores(
            score=_interval(score),
            missed=_interval(ceiling - score),
            versus_baseline=_interval(score - scores[0]),
            versus_walk=None if reference is None else _interval(score - reference),
            accuracy=accuracy,
            typical_error=typical_error,
        )
    return Grade(_interval(ceiling), _interval(undecided), entries, errors, agreements, clues)


def _graded_deviation(exam: Exam) -> float:
    """从数值试卷的评估组还原原单位的 √M，分支检验和拆分均以此为参照。"""
    assert exam.spreads is not None
    indices = np.flatnonzero(exam.graded)
    groups = _group_statistics(
        [exam.branches[i] for i in indices], [exam.spreads[i] for i in indices]
    )
    return groups.deviation() * groups.scale


def split_undecided(exam: Exam, draws: int, seed: int) -> UndecidedParts | None:
    """在全部成对组中筛出每个分支都有重复记录的组，单独估计分支内混合和分支间差异。"""
    if exam.records is None:
        return None
    sizes = [r.reshape(len(r), -1).sum(axis=1) for r in exam.records]
    indices = [i for i, size in enumerate(sizes) if len(size) >= 2 and np.all(size >= 2)]
    if len(indices) < 50:
        return None
    branches = [exam.branches[i] for i in indices]
    spreads = None if exam.spreads is None else [exam.spreads[i] for i in indices]
    groups = _group_statistics(branches, spreads)
    if not np.any(groups.variance) and np.all(groups.means == groups.means[0]):
        return None
    if exam.spreads is not None:
        deviation = groups.deviation() * groups.scale
        # 读表已逐条核对过原始结局。只有拆分组的变化幅度更小时，才需要更紧的上界。
        # 汇总后只剩均值和方差，m 条等权记录偏离均值最多 √((m−1)v)。
        if deviation < 1e-46 or (
            deviation < _graded_deviation(exam)
            and any(
                np.any(
                    np.abs(exam.branches[i]) + np.sqrt((sizes[i] - 1) * exam.spreads[i])
                    > 1e9 * deviation
                )
                for i in indices
            )
        ):
            return None
    mixtures = []
    for i in indices:
        size = sizes[i]
        # 分支内抽两条不同的记录。类别直接数异类对，数值把总体方差换成样本方差。
        if exam.spreads is None:
            different = _different_pairs(exam.records[i].astype(float)) / (size * (size - 1))
        else:
            different = exam.spreads[i] / groups.scale / groups.scale * size / (size - 1)
            different.sort()
        mixtures.append(different.mean())
    _, (undecided, within) = _ratios(groups, [np.asarray(mixtures)], draws, seed)
    return UndecidedParts(len(indices), _interval(within), _interval(undecided - within))


def _order_statistic(means: Array) -> Array:
    """计算各分支平均分布两两之间的平方距离之和，借助到中心的距离避免构造所有分支对。"""
    # 每个类别独立贡献平方差。固定各列的求和顺序，避免仅换标签时舍入误差打破平局。
    means = np.sort(means, axis=-2)
    centered = means - means.mean(axis=-2, keepdims=True)
    return np.asarray(means.shape[-2] * (centered**2).sum(axis=(-2, -1)))


def branch_order_p(exam: Exam, seed: int) -> float | None:
    """检查分支标签是否对应系统性差异。仅在至少八成成对组有完全相同的标签时做组内置换。"""
    # 读表时每组的分支已按名字排序。单分支组不进分母，也不要求有观测。
    counts = Counter(names for names in exam.branch_names if len(names) >= 2)
    if not counts:
        return None
    labels, n = counts.most_common(1)[0]
    if 5 * n < 4 * counts.total():
        return None
    data = np.stack(
        [p for p, names in zip(exam.branches, exam.branch_names, strict=True) if names == labels]
    )
    if data.ndim == 2:
        # 每组减去同一个数不改变分支均值的差。先消去组间偏移，再按评估组的尺度判零。
        data = (data - data.min(axis=1, keepdims=True))[:, :, None]
        data[data < _graded_deviation(exam) * 1e-9] = 0
    observed = _order_statistic(data.mean(axis=0))
    # 原统计量按标签对齐。置换只需每组的分支内容，先按整行类别比例排序，使改名不改变抽样。
    canonical = np.lexsort(data.transpose(2, 0, 1)[::-1])
    data = data[np.arange(n)[:, None], canonical]
    rng = np.random.default_rng(seed)
    b = len(labels)
    batch = max(1, _BATCH_ELEMENTS // data.size)
    extreme = 0
    for start in range(0, _PERMUTATIONS, batch):
        size = min(batch, _PERMUTATIONS - start)
        # 每组独立重排标签，整条分支的类别比例一起移动。
        order = rng.permuted(np.broadcast_to(np.arange(b), (size, n, b)), axis=-1)
        means = data[np.arange(n)[:, None], order].mean(axis=1)
        # 数学上相同的票差可能来自不同的分布，浮点运算后仍应按平局计入。
        extreme += int(np.count_nonzero(_order_statistic(means) >= observed * (1 - 1e-9)))
    # 将观测到的标签排列也算一次，连同打平的排列一并计入右尾。
    return (1 + extreme) / (1 + _PERMUTATIONS)


def by_class(
    branches: Sequence[Array],
    classes: Sequence[str],
    forecasts: Mapping[str, Array],
    draws: int,
    seed: int,
) -> tuple[ClassShare, ...]:
    """按评估组或全部成对组拆开类别题。每类只计自己的损失，稀有类别仍参与总变异。"""
    if not classes:
        return ()
    p = np.concatenate(branches, dtype=float)
    sizes = np.array([len(b) for b in branches])
    starts = sizes.cumsum() - sizes
    n = len(sizes)
    # 直接求其他类的和。某一类的概率接近 1 时，做减法会抹掉少见结局。
    other = np.zeros_like(p)
    other[:, 1:] = np.cumsum(p[:, :-1], axis=1)
    other[:, :-1] += np.cumsum(p[:, :0:-1], axis=1)[:, ::-1]
    sums = np.add.reduceat(p, starts, axis=0)
    rest = np.add.reduceat(other, starts, axis=0)
    y = sums / sizes[:, None]
    z = rest / sizes[:, None]
    appeared = np.count_nonzero(y, axis=0)
    # 不同分支中，前一个属于本类而后一个属于其他类的概率为 π_k − A_k 的组内项。
    across = (sums * rest - np.add.reduceat(p * other, starts, axis=0)) / (sizes * (sizes - 1))[
        :, None
    ]
    variance = y * z
    marginal = y.mean(axis=0) * z.mean(axis=0)
    total = (marginal + (marginal - variance.mean(axis=0)) / (n - 1)).sum()
    # 一次生成与总成绩同序的抽样，所有类别和所有答卷共用。单类缺失只影响该类的区间。
    selected = np.flatnonzero(appeared >= 20)
    if not len(selected):
        return ()
    columns = []
    for k in selected:
        columns.extend([y[:, k], z[:, k], variance[:, k], across[:, k]])
        columns.extend((f[:, k] - y[:, k]) ** 2 + variance[:, k] for f in forecasts.values())
    samples = _sample_means(columns, draws, seed).reshape(
        len(selected), 4 + len(forecasts), draws + 1
    )
    results = []
    for k, (a, b, within, different, *loss) in zip(selected, samples, strict=True):
        t = a * b + (a * b - within) / (n - 1)
        valid = t > 0
        ceiling, *scores = [_interval(1 - v[valid] / t[valid]) for v in [different, *loss]]
        results.append(
            ClassShare(
                classes[int(k)],
                int(appeared[k]),
                float(t[0] / total),
                ceiling,
                dict(zip(forecasts, scores, strict=True)),
            )
        )
    return tuple(results)


def _resample_weights(n: int, draws: int, seed: int) -> Iterator[tuple[slice, Array]]:
    """分批把抽到的组号换成次数。同一克隆在不同环境对中用同一次数，第一行是原样本。"""
    rng = np.random.default_rng(seed)
    yield slice(0, 1), np.ones((1, n))
    batch = max(1, _BATCH_ELEMENTS // n)
    for start in range(1, draws + 1, batch):
        count = min(batch, draws + 1 - start)
        indices = rng.integers(n, size=(count, n))
        indices += n * np.arange(count)[:, None]
        weights = np.bincount(indices.ravel(), minlength=n * count).reshape(count, n)
        yield slice(start, start + count), weights.astype(float)


def _environment_terms(x: Array, z: Array, weights: Array) -> tuple[Array, Array]:
    """从全部有序对中去掉克隆与自身的配对，得到 n_ef 倍的分子和分母。"""
    size = weights.sum(axis=1)
    # 同一环境减去固定向量不改变实际一致与碰巧一致的差。先居中，避免两项都接近 1。
    dx = x - x.mean(0)
    dz = z - z.mean(0)
    same = weights @ (dx * dz).sum(axis=1)
    top = size * same - ((weights @ dx) * (weights @ dz)).sum(axis=1)
    bottom = (
        _different_pairs(weights @ x)
        + _different_pairs(weights @ z)
        - weights @ (_different_pairs(x) + _different_pairs(z))
    ) / 2
    valid = (size >= 2) & (bottom > 0)
    factor = np.divide(1, size - 1, out=np.zeros_like(size), where=valid)
    return top * factor, bottom * factor


def agreement(
    counts: Array, pairs: Sequence[tuple[int, int]], draws: int, seed: int, least: int
) -> tuple[int, Interval | None]:
    """逐对扣除环境各自的类别比例，再按共同克隆数合并分子和分母，返回涉及的不同克隆数和区间。"""
    totals = counts.sum(axis=2)
    included = np.zeros(len(counts), dtype=bool)
    eligible = []
    for e, f in pairs:
        rows = np.flatnonzero((totals[:, e] > 0) & (totals[:, f] > 0))
        if len(rows) < max(least, 2):
            continue
        x = counts[rows, e] / totals[rows, e, None]
        z = counts[rows, f] / totals[rows, f, None]
        # 两边各自只有一种类型时 T 为零，不能为这一对定义参照。
        if np.count_nonzero(x.sum(0)) == np.count_nonzero(z.sum(0)) == 1:
            continue
        included[rows] = True
        eligible.append((rows, x, z))
    n = int(included.sum())
    if n < 20:
        return n, None

    # 只对进入比较的克隆抽样。相交的环境对一起抽，不能把它们当作独立样本。
    positions = included.cumsum() - 1
    numerator = np.zeros(draws + 1)
    denominator = np.zeros(draws + 1)
    for batch, weights in _resample_weights(n, draws, seed):
        for rows, x, z in eligible:
            top, bottom = _environment_terms(x, z, weights[:, positions[rows]])
            numerator[batch] += top
            denominator[batch] += bottom
    valid = denominator > 0
    if not valid[0] or valid.sum() < 3:
        return n, None
    return n, _interval(numerator[valid] / denominator[valid])


def shuffled(
    branches: Sequence[Array],
    branch_names: Sequence[Sequence[str]],
    seed: int,
    spreads: Sequence[Array] | None = None,
) -> Shuffled | None:
    """在每个分支名内独立打乱克隆，保留每组原有的分支组合。第零轮保留原配对，供右尾比较。"""
    slots: dict[str, list[int]] = {}
    sizes = np.array([len(names) for names in branch_names])
    rows = np.repeat(np.arange(len(sizes)), sizes)
    for i, name in enumerate(chain.from_iterable(branch_names)):
        slots.setdefault(name, []).append(i)
    if sum(len(idx) >= 20 for idx in slots.values()) < 2:
        return None
    values = np.concatenate(branches, dtype=float)
    numeric = values.ndim == 1
    variance = np.zeros(len(rows)) if spreads is None else np.concatenate(spreads)
    center, scale = 0.0, 1.0
    if numeric:
        original = _group_statistics(branches, spreads)
        assert original.center is not None
        center, scale = original.center, original.scale
        values = (values - center) / scale
        variance = variance / scale / scale

    def signature(idx: list[int]) -> tuple[bytes, bytes, bytes]:
        """按分支覆盖的组和实际内容分配随机序列，保证仅改名字不改变对照。"""
        return rows[idx].tobytes(), values[idx].tobytes(), variance[idx].tobytes()

    columns = sorted(slots.values(), key=signature)
    # 组内也按同一个顺序累加，避免三个以上分支换名时末位舍入不同。
    flat = np.concatenate(columns)
    canonical = flat[np.argsort(rows[flat], kind="stable")]
    rng = np.random.default_rng(seed)
    ceilings = np.empty(SHUFFLES + 1)
    batch = max(1, _BATCH_ELEMENTS // values.size)
    for start in range(0, SHUFFLES + 1, batch):
        count = min(batch, SHUFFLES + 1 - start)
        order = np.empty((count, len(rows)), dtype=int)
        if start == 0:
            order[0] = np.arange(len(rows))
        sample = order[1:] if start == 0 else order
        for idx in columns:
            sample[:, idx] = rng.permuted(np.broadcast_to(idx, (len(sample), len(idx))), axis=1)

        # 各轮首尾相接，沿用主公式的分组计算。均值与方差用同一份下标一起移动。
        repeated = np.tile(sizes, count)
        offsets = repeated.cumsum() - repeated
        indices = order[:, canonical].ravel()
        if numeric:
            stats = _numeric_groups(
                values[indices], variance[indices], offsets, repeated, center, scale
            )
        else:
            stats = _categorical_groups(values[indices], offsets, repeated)
        within = stats.variance.reshape(count, -1).mean(axis=1)
        difference = stats.difference.reshape(count, -1).mean(axis=1)
        if numeric:
            marginal = within + stats.means.reshape(count, -1).var(axis=1)
        else:
            marginal = _different_pairs(stats.means.reshape(count, len(sizes), -1).mean(axis=1))
        total = marginal + (marginal - within) / (len(sizes) - 1)
        ceilings[start : start + count] = 1 - difference / total

    sample = ceilings[1:]
    # 同一个理论值的末几位可能因求和次序不同而改变，右尾应包括平局。
    extreme = np.count_nonzero(
        (sample >= ceilings[0]) | np.isclose(sample, ceilings[0], rtol=1e-13, atol=1e-15)
    )
    return Shuffled(
        float(sample.mean()), float(sample.std(ddof=1)), (1 + int(extreme)) / (1 + SHUFFLES)
    )
