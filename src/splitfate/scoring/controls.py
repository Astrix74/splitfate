"""比较分支顺序和环境差异，计算固定环境内打乱克隆的对照。"""

from collections import Counter
from collections.abc import Iterator, Sequence
from itertools import chain

import numpy as np
from numpy.typing import NDArray

from ..types import (
    Array,
    Exam,
    Interval,
    Shuffled,
)
from .breakdown import graded_deviation
from .shares import (
    BATCH_ELEMENTS,
    bootstrap_interval,
    categorical_clones,
    clone_statistics,
    different_pairs,
    numeric_clones,
)

_PERMUTATIONS = 1_000
SHUFFLES = 200  # 每次在各环境内独立打乱克隆，次数也写进成绩单。


def _order_statistic(means: Array) -> Array:
    """计算各分支平均分布两两之间的平方距离之和，借助到中心的距离避免构造所有分支对。"""
    # 每个类别独立贡献平方差。固定各列的求和顺序，避免仅换标签时舍入误差打破平局。
    means = np.sort(means, axis=-2)
    centered = means - means.mean(axis=-2, keepdims=True)
    return np.asarray(means.shape[-2] * (centered**2).sum(axis=(-2, -1)))


def branch_order_p(exam: Exam, seed: int) -> float | None:
    """检查分支标签是否对应系统性差异。仅在至少八成成对克隆有完全相同的标签时做克隆内置换。"""
    # 读表时每个克隆的分支已按名字排序。单分支克隆不进分母，也不要求有观测。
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
        # 每个克隆减去同一个数不改变分支均值的差。先消去克隆间偏移，再按评估克隆的尺度判零。
        data = (data - data.min(axis=1, keepdims=True))[:, :, None]
        data[data < graded_deviation(exam) * 1e-9] = 0
    observed = _order_statistic(data.mean(axis=0))
    # 原统计量按标签对齐。置换只需每个克隆的分支内容，先按整行类别比例排序，使改名不改变抽样。
    canonical = np.lexsort(data.transpose(2, 0, 1)[::-1])
    data = data[np.arange(n)[:, None], canonical]
    rng = np.random.default_rng(seed)
    b = len(labels)
    batch = max(1, BATCH_ELEMENTS // data.size)
    extreme = 0
    for start in range(0, _PERMUTATIONS, batch):
        size = min(batch, _PERMUTATIONS - start)
        # 每个克隆独立重排标签，整条分支的类别比例一起移动。
        order = rng.permuted(np.broadcast_to(np.arange(b), (size, n, b)), axis=-1)
        means = data[np.arange(n)[:, None], order].mean(axis=1)
        # 数学上相同的票差可能来自不同的分布，浮点运算后仍应按平局计入。
        extreme += int(np.count_nonzero(_order_statistic(means) >= observed * (1 - 1e-9)))
    # 将观测到的标签排列也算一次，连同打平的排列一并计入右尾。
    return (1 + extreme) / (1 + _PERMUTATIONS)


def _resample_weights(n: int, draws: int, seed: int) -> Iterator[tuple[slice, Array]]:
    """分批把抽到的克隆编号换成次数。同一克隆在不同环境对中用同一次数，第一行是原样本。"""
    rng = np.random.default_rng(seed)
    yield slice(0, 1), np.ones((1, n))
    batch = max(1, BATCH_ELEMENTS // n)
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
        different_pairs(weights @ x)
        + different_pairs(weights @ z)
        - weights @ (different_pairs(x) + different_pairs(z))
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
    return n, bootstrap_interval(numerator[valid] / denominator[valid])


def _shuffled_ceilings(
    indices: Array,
    sizes: Array,
    count: int,
    values: Array,
    variance: Array,
    center: float,
    scale: float,
) -> Array:
    """将一批打乱的记录按克隆还原，沿用主公式计算每轮的上限。"""
    numeric = values.ndim == 1
    # 各轮首尾相接，沿用主公式的分组计算。均值与方差用同一份下标一起移动。
    repeated = np.tile(sizes, count)
    offsets = repeated.cumsum() - repeated
    if numeric:
        stats = numeric_clones(values[indices], variance[indices], offsets, repeated, center, scale)
    else:
        stats = categorical_clones(values[indices], offsets, repeated)
    # 沿克隆这一维求均值，每轮保留一个数。NumPy 2.2 的类型声明无法推断带轴的返回值。
    within: NDArray[np.float64] = stats.variance.reshape(count, -1).mean(axis=1)
    difference: NDArray[np.float64] = stats.difference.reshape(count, -1).mean(axis=1)
    if numeric:
        marginal: NDArray[np.float64] = within + stats.means.reshape(count, -1).var(axis=1)
    else:
        marginal = different_pairs(stats.means.reshape(count, len(sizes), -1).mean(axis=1))
    total = marginal + (marginal - within) / (len(sizes) - 1)
    return 1 - difference / total


def shuffled(
    branches: Sequence[Array],
    branch_names: Sequence[Sequence[str]],
    seed: int,
    spreads: Sequence[Array] | None = None,
) -> Shuffled | None:
    """在每个分支名内独立打乱克隆，保留每个克隆原有的分支组合。第零轮保留原配对，供右尾比较。"""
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
        original = clone_statistics(branches, spreads)
        assert original.center is not None
        center, scale = original.center, original.scale
        values = (values - center) / scale
        variance = variance / scale / scale

    def signature(idx: list[int]) -> tuple[bytes, bytes, bytes]:
        """按分支覆盖的克隆和实际内容分配随机序列，保证仅改名字不改变对照。"""
        return rows[idx].tobytes(), values[idx].tobytes(), variance[idx].tobytes()

    columns = sorted(slots.values(), key=signature)
    # 克隆内也按同一个顺序累加，避免三个以上分支换名时末位舍入不同。
    flat = np.concatenate(columns)
    canonical = flat[np.argsort(rows[flat], kind="stable")]
    rng = np.random.default_rng(seed)
    ceilings = np.empty(SHUFFLES + 1)
    batch = max(1, BATCH_ELEMENTS // values.size)
    for start in range(0, SHUFFLES + 1, batch):
        count = min(batch, SHUFFLES + 1 - start)
        order = np.empty((count, len(rows)), dtype=int)
        if start == 0:
            order[0] = np.arange(len(rows))
        sample = order[1:] if start == 0 else order
        for idx in columns:
            sample[:, idx] = rng.permuted(np.broadcast_to(idx, (len(sample), len(idx))), axis=1)

        ceilings[start : start + count] = _shuffled_ceilings(
            order[:, canonical].ravel(), sizes, count, values, variance, center, scale
        )
    sample = ceilings[1:]
    # 同一个理论值的末几位可能因求和次序不同而改变，右尾应包括平局。
    extreme = np.count_nonzero(
        (sample >= ceilings[0]) | np.isclose(sample, ceilings[0], rtol=1e-13, atol=1e-15)
    )
    return Shuffled(
        float(sample.mean()), float(sample.std(ddof=1)), (1 + int(extreme)) / (1 + SHUFFLES)
    )
